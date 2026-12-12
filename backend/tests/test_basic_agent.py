import asyncio
import json
from contextlib import nullcontext
from decimal import Decimal
from uuid import UUID, uuid4

from google.genai.errors import ClientError
from langchain.messages import AIMessage, AIMessageChunk, HumanMessage, ToolCall, ToolMessage
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.outputs import ChatGenerationChunk
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError

from backend.agents.basic import AgentUpdate, _SYSTEM_PROMPT, _gemini_error_message, build_agent, run_turn, stream_turn
from backend.database.search import DocumentMatch, ProductDetails, ProductMatch, VariantOrigin
from backend.schemas.catalog import ProductCard
from backend.tools import ToolContext, VariantAvailability
from backend.tools import catalog, policies


class FakeToolCallingModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class ReadEngine:
    def connect(self):
        return nullcontext()


def _reply(text):
    return json.dumps({"answer": text, "mentioned_product_ids": [], "additional_product_ids": []})


def _run_calls(calls, context):
    model = FakeToolCallingModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=calls),
                AIMessage(content=_reply("Consulta completada.")),
            ]
        )
    )
    result = build_agent(model).invoke(
        {"messages": [HumanMessage(content="Consulta de prueba")]}, context=context
    )
    return {
        message.name: json.loads(message.content)
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    }


def test_agent_can_answer_a_greeting_directly():
    model = FakeToolCallingModel(messages=iter([AIMessage(content=_reply("¡Hola!"))]))
    result = build_agent(model).invoke({"messages": [HumanMessage(content="Hola")]})

    assert not any(isinstance(message, ToolMessage) for message in result["messages"])
    assert result["structured_response"].answer == "¡Hola!"


def test_agent_uses_only_the_current_stores_profile(monkeypatch):
    prompts = []
    generate = FakeToolCallingModel._generate

    def capture_prompt(self, messages, *args, **kwargs):
        prompts.append(messages[0].text)
        return generate(self, messages, *args, **kwargs)

    monkeypatch.setattr(FakeToolCallingModel, "_generate", capture_prompt)
    model = FakeToolCallingModel(messages=iter([_reply("Hola")] * 3))
    agent = build_agent(model)
    for profile in (
        {"store_description": "DulceMartina es una tienda de ropa.", "response_style": " "},
        {},
        {"store_description": "Ferretería", "response_style": "Respondé con frases breves."},
    ):
        context = ToolContext(engine=ReadEngine(), embedder=object(), store_id=uuid4(), agent_config=profile)
        run_turn(agent, "Hola", context)

    assert all(prompt.startswith(_SYSTEM_PROMPT) for prompt in prompts)
    assert "DulceMartina es una tienda de ropa." in prompts[0]
    assert "response_style" not in prompts[0]
    assert prompts[1] == _SYSTEM_PROMPT
    assert "DulceMartina" not in prompts[2]
    assert "Ferretería" in prompts[2]
    assert "Respondé con frases breves." in prompts[2]


def test_agent_stream_separates_tool_calls_from_visible_text(monkeypatch):
    marker_id = UUID(int=1)

    class StreamingModel(FakeToolCallingModel):
        async def _astream(self, messages, *args, **kwargs):
            if any(isinstance(message, ToolMessage) for message in messages):
                yield ChatGenerationChunk(message=AIMessageChunk(content=[
                    {"type": "reasoning", "reasoning": "Texto interno"},
                    {"type": "text", "text": '{"answer":"Encontré una remera.\\n\\n['},
                ]))
                yield ChatGenerationChunk(message=AIMessageChunk(content="[prod"))
                yield ChatGenerationChunk(message=AIMessageChunk(content=f"uct:{marker_id}]"))
                yield ChatGenerationChunk(message=AIMessageChunk(
                    content=']\\n\\n¿Qué talle buscás?","mentioned_product_ids":[],"additional_product_ids":[]}'
                ))
            else:
                yield ChatGenerationChunk(message=AIMessageChunk(content="Voy a buscar."))
                yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[{
                    "name": "search_products", "id": "search", "args": '{"query":"remera"}', "index": 0,
                }]))

    monkeypatch.setattr(catalog, "retrieve_products", lambda *args, **kwargs: [])
    agent = build_agent(StreamingModel(messages=iter(())))
    context = ToolContext(engine=ReadEngine(), embedder=object(), store_id=uuid4())

    async def collect():
        return [event async for event in stream_turn(agent, "¿Tenés remeras?", context)]

    events = asyncio.run(collect())
    assert events[:-1] == [
        AgentUpdate("delta", "Voy a buscar."),
        AgentUpdate("status", "tools"),
        AgentUpdate("delta", "Encontré una remera.\n\n"),
        AgentUpdate("delta", "\n\n¿Qué talle buscás?"),
    ]
    assert isinstance(events[-1][-2], ToolMessage)
    assert json.loads(events[-1][-1].text)["answer"].endswith("¿Qué talle buscás?")


def test_agent_can_search_products_and_policies_in_one_turn(monkeypatch):
    context = ToolContext(engine=ReadEngine(), embedder=object(), store_id=uuid4())
    product = ProductMatch(
        id=uuid4(),
        integration_id=uuid4(),
        external_product_id="p1",
        name="Remera",
        description="Descripción",
        brand=None,
        categories=["remeras"],
        tags=[],
        attributes={},
        product_url=None,
        images=["https://example.com/remera.jpg"],
        distance=0.1,
        currency="ARS",
        variants=[
            {
                "id": uuid4(),
                "external_variant_id": "v1",
                "sku": "V1",
                "attributes": {"talle": "M"},
                "image_url": None,
                "price": "15000",
                "stock": 7,
                "available": True,
            }
        ],
    )
    fragment = DocumentMatch(
        id=uuid4(),
        document_id=uuid4(),
        chunk_index=0,
        content="Con comprobante.",
        title="Cambios",
        source_url="https://example.com/cambios",
        distance=0.1,
    )

    def find_products(engine, embedder, *, store_id, query, filters):
        assert store_id == context.store_id
        assert query == "remera" and filters.size == "M"
        return [product]

    monkeypatch.setattr(catalog, "retrieve_products", find_products)
    monkeypatch.setattr(
        catalog, "find_product_details", lambda *args, **kwargs: product
    )
    monkeypatch.setattr(
        policies, "search_documents", lambda *args, **kwargs: [fragment]
    )
    results = _run_calls(
        [
            ToolCall(
                name="search_products",
                args={"query": "remera", "filters": {"size": "M"}},
                id="catalog",
            ),
            ToolCall(
                name="get_product_details",
                args={"product_id": str(product.id)},
                id="details",
            ),
            ToolCall(name="search_policies", args={"query": "cambios"}, id="policies"),
        ],
        context,
    )

    result = results["search_products"]["products"][0]
    assert result["images"] == ["https://example.com/remera.jpg"]
    assert results["get_product_details"]["product"] == result
    assert result["variants"] == [
        {
            "id": str(product.variants[0].id),
            "sku": "V1",
            "attributes": {"talle": "M"},
            "image_url": None,
        }
    ]
    assert results["search_policies"]["fragments"] == [
        {
            "text": "Con comprobante.",
            "title": "Cambios",
            "source_url": "https://example.com/cambios",
        }
    ]


def test_availability_batches_scoped_variants_and_applies_live_filters(monkeypatch):
    matching, expensive, unknown = uuid4(), uuid4(), uuid4()
    store_id, integration_id = uuid4(), uuid4()
    product = ProductCard(id=uuid4(), name="Remera", description=None, product_url=None, images=[])

    def find_origins(connection, *, store_id, variant_ids):
        assert store_id == context.store_id
        assert variant_ids == [matching, expensive, unknown]
        return {
            matching: VariantOrigin(integration_id, "v1", "ARS", product),
            expensive: VariantOrigin(integration_id, "v2", "ARS", product),
        }

    def lookup(store, integration, external_variant_ids):
        assert (store, integration, external_variant_ids) == (
            store_id,
            integration_id,
            ["v1", "v2"],
        )
        return {
            "v1": VariantAvailability(
                price=Decimal("15000"), currency="ARS", available=True, stock=3
            ),
            "v2": VariantAvailability(
                price=Decimal("30000"), currency="ARS", available=True, stock=3
            ),
        }

    context = ToolContext(
        engine=ReadEngine(),
        embedder=object(),
        store_id=store_id,
        availability_lookup=lookup,
    )
    monkeypatch.setattr(catalog, "find_variant_origins", find_origins)
    result = _run_calls(
        [
            ToolCall(
                name="get_product_availability",
                args={
                    "variant_ids": [
                        str(matching),
                        str(expensive),
                        str(unknown),
                        str(matching),
                    ],
                    "max_price": 20000,
                    "in_stock": True,
                },
                id="availability",
            )
        ],
        context,
    )["get_product_availability"]

    assert [item["status"] for item in result["variants"]] == [
        "verified",
        "verified",
        "not_found",
    ]
    assert [item["matches_filters"] for item in result["variants"][:2]] == [True, False]
    assert [item["product_id"] for item in result["variants"][:2]] == [str(product.id)] * 2


def test_product_availability_resolves_all_variants_for_a_follow_up(monkeypatch):
    store_id, integration_id, product_id = uuid4(), uuid4(), uuid4()
    product = ProductDetails(
        id=product_id, integration_id=integration_id, external_product_id="remera",
        name="Remera de algodón", description=None, brand=None, categories=["Remeras"], tags=[],
        attributes={}, product_url=None, images=[], currency="ARS",
        variants=[{
            "id": uuid4(), "external_variant_id": f"variant-{index}", "sku": None,
            "attributes": {"talle": str(index)}, "image_url": None,
            "price": None, "available": None, "stock": None,
        } for index in range(40)],
    )

    def find_product(connection, *, store_id, product_id):
        assert store_id == context.store_id and product_id == product.id
        return product

    def lookup(store, integration, external_variant_ids):
        assert (store, integration) == (store_id, integration_id)
        assert external_variant_ids == [variant.external_variant_id for variant in product.variants]
        return {
            external_id: VariantAvailability(price=Decimal("1000"), currency="ARS", available=True, stock=2)
            for external_id in external_variant_ids
        }

    monkeypatch.setattr(catalog, "find_product_details", find_product)
    context = ToolContext(engine=ReadEngine(), embedder=object(), store_id=store_id, availability_lookup=lookup)
    result = _run_calls([
        ToolCall(name="get_product_availability", args={"product_id": str(product_id)}, id="full-product"),
    ], context)["get_product_availability"]
    assert result["status"] == "ok"
    assert result["product"] == {"id": str(product_id), "name": product.name}
    assert len(result["variants"]) == 40
    assert all(
        variant["attributes"] == expected.attributes and variant["status"] == "verified"
        and variant["stock"] == 2 and variant["price"] == "1000"
        for variant, expected in zip(result["variants"], product.variants, strict=True)
    )


def test_availability_without_provider_is_unavailable():
    context = ToolContext(engine=object(), embedder=object(), store_id=uuid4())
    results = _run_calls(
        [
            ToolCall(
                name="get_product_availability",
                args={
                    "variant_ids": [str(uuid4())],
                },
                id="availability",
            )
        ],
        context,
    )

    assert results["get_product_availability"] == {
        "status": "unavailable",
        "reason": "provider_not_configured",
        "variants": [],
    }


def test_gemini_diagnostics_distinguish_provider_errors_from_quota():
    private_details = {"error": {"message": "Detalle privado del proveedor"}}
    service_error = GoogleAPIError(
        code=503, response_json=private_details, response=None
    )
    quota_error = GoogleRateLimitError("Detalle privado del proveedor")
    quota_error.__cause__ = ClientError(
        code=429, response_json=private_details, response=None
    )

    assert _gemini_error_message(service_error) == (
        "Gemini respondió HTTP 503. Falló el servicio de Google. Probá de nuevo en unos segundos."
    )
    assert _gemini_error_message(quota_error) == (
        "Gemini respondió HTTP 429. Revisá la cuota del proyecto en Google AI Studio."
    )

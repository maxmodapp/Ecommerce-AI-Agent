import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from backend.agents.basic import AgentUpdate, create_history_token_counter
from backend.api.chat import ChatEventStream
from backend.core.config import Settings
from backend.database.connection import create_database_engine
from backend.database.conversations import purge_expired_chat
from backend.database.models import ChatSession, Conversation, Integration, Message, Store
from backend.integrations import VerifiedCustomer
from backend.main import app
from backend.services.chat import ChatError, ChatService, format_response, model_history, token_hash


def tool_result(name, payload):
    return ToolMessage(name=name, tool_call_id=str(uuid4()), content=json.dumps(payload))


@pytest.mark.parametrize("tool_name", ["search_products", "get_product_details"])
def test_chat_returns_images_and_links_from_catalog(tool_name):
    product = {
        "id": str(uuid4()),
        "name": "Remera",
        "description": "Algodón",
        "product_url": "https://example.com/remera",
        "images": ["https://example.com/remera.jpg"],
    }
    entries = {"products": [product]} if tool_name == "search_products" else {"product": product}
    source = {"title": "Cambios", "source_url": "https://example.com/cambios"}

    catalog = tool_result(tool_name, {"status": "ok", **entries})
    response = format_response([
        catalog,
        catalog,
        tool_result("search_policies", {"status": "ok", "fragments": [source, source]}),
        AIMessage(content="Encontré una remera."),
    ])

    assert response.model_dump(mode="json") == {
        "answer": "Encontré una remera.", "products": [product], "sources": [source]
    }


def test_structured_reply_keeps_inline_cards_and_prioritizes_unmarked_mentions():
    def card(name):
        return {"id": str(uuid4()), "name": name, "description": None, "product_url": None, "images": []}

    extra, second, first, unrelated, stock_card = map(card, ["Calza", "Remera", "Short", "Pijama", "Medias"])
    missing_id = str(uuid4())
    search = tool_result("search_products", {"status": "ok", "products": [extra, second, first, unrelated]})
    availability = tool_result("get_product_availability", {"status": "ok", "variants": []})
    availability.artifact = [stock_card]
    answer = (
        f"**Short.** Es liviano.\n\n[[product:{first['id']}]]\n\n"
        f"También hay medias en stock.\n\n[[product:{stock_card['id']}]]\n\n"
        f"La remera tiene mangas cortas.\n[[product:{missing_id}]]\n"
        f"El short también viene en otro color.\n[[product:{first['id']}]]\n"
        "¿Querés que te confirme el stock en tu talle?"
    )
    reply = format_response([search, availability, AIMessage(content=json.dumps({
        "answer": answer,
        "mentioned_product_ids": [first["id"], missing_id, stock_card["id"], second["id"]],
        "additional_product_ids": [second["id"], missing_id, extra["id"]],
    }))])

    assert [item.name for item in reply.products] == ["Short", "Medias", "Remera", "Calza"]
    assert [block.product_id for block in reply.blocks] == [first["id"], stock_card["id"], None]
    assert reply.blocks[0].text == "**Short.** Es liviano."
    assert reply.blocks[1].text == "También hay medias en stock."
    assert "La remera tiene mangas cortas." in reply.blocks[-1].text
    assert reply.blocks[-1].text.endswith("¿Querés que te confirme el stock en tu talle?")
    assert "[[product:" not in reply.answer


def test_chat_validates_input_and_reports_when_disabled(monkeypatch):
    client = TestClient(app)
    ids = {"conversation_id": str(uuid4()), "client_message_id": str(uuid4())}
    with monkeypatch.context() as patch:
        patch.setattr(app.state, "chat_service", object())
        for body in [{"message": "  "}, {"message": "x" * 1501}, {"message": "Hola", "store_id": "otro"}]:
            assert client.post("/api/v1/chat", json={**ids, **body}).status_code == 422
        assert client.post("/api/v1/conversations", content="{}", headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.post("/api/v1/chat", json={**ids, "message": "Hola"}).status_code == 503


def test_model_limit_drops_complete_turns_and_preserves_card_order():
    first_card, second_card = str(uuid4()), str(uuid4())
    turns = [
        (Message(content="x" * 1500), Message(content="y" * 1000, message_metadata={})),
        (Message(content="Opciones"), Message(content="Hay dos", message_metadata={
            "products": [{"id": first_card}, {"id": second_card}],
        })),
    ]
    history = model_history(turns, lambda messages: sum(len(message.text) for message in messages))
    assert [message.text for message in history][0] == "Opciones"
    assert len(history) == 2
    assert f"1. ID {first_card}\n2. ID {second_card}" in history[-1].text


def test_history_counter_uses_the_configured_gemini_model_only_when_needed():
    count_tokens = Mock(return_value=SimpleNamespace(total_tokens=31))
    model = SimpleNamespace(
        model="models/gemini-3.5-flash-lite", client=SimpleNamespace(models=SimpleNamespace(count_tokens=count_tokens)),
    )
    count = create_history_token_counter(model)
    assert count([]) == 0
    count_tokens.assert_not_called()

    assert count([HumanMessage(content="¿Tienen algodón?"), AIMessage(content="Sí.")]) == 31
    count_tokens.assert_called_once()
    request = count_tokens.call_args.kwargs
    assert request["model"] == model.model
    assert [(content.role, content.parts[0].text) for content in request["contents"]] == [
        ("user", "¿Tienen algodón?"), ("model", "Sí."),
    ]
    assert request["config"].http_options.timeout == 2_000
    assert request["config"].http_options.retry_options.attempts == 1


def test_model_history_uses_local_estimate_for_the_rest_of_the_turn_after_a_timeout():
    count_tokens = Mock(side_effect=TimeoutError)
    model = SimpleNamespace(
        model="models/gemini-3.5-flash-lite", client=SimpleNamespace(models=SimpleNamespace(count_tokens=count_tokens)),
    )
    turns = [
        (Message(content="á" * 1_000), Message(content="Respuesta anterior", message_metadata={})),
        (Message(content="¿Y en azul?"), Message(content="Sí, está disponible.", message_metadata={})),
    ]
    history = model_history(turns, create_history_token_counter(model))
    assert [message.text for message in history] == ["¿Y en azul?", "Sí, está disponible."]
    count_tokens.assert_called_once()


@pytest.fixture
def chat_store(monkeypatch):
    settings = Settings()
    engine = create_database_engine(settings)
    public_id = f"test-chat-{uuid4()}"
    integration_id = uuid4()
    with Session(engine) as db, db.begin():
        store = Store(public_id=public_id, name="Prueba", currency="ARS", language="es", agent_enabled=True,
                      agent_config={"store_description": "Tienda de prueba"},
                      widget_config={"allowed_origins": ["https://store.example"],
                                     "identity_integration_id": str(integration_id)})
        db.add(store)
        db.flush()
        store_id = store.id
        db.add(Integration(id=integration_id, store_id=store_id, platform="test", status="active"))

    calls = []
    product = {"id": str(uuid4()), "name": "Remera", "description": None,
               "product_url": None, "images": ["https://example.com/remera.jpg"]}

    def run(question, store, history):
        assert store.id == store_id
        assert store.agent_config["store_description"] == "Tienda de prueba"
        calls.append(history)
        return [tool_result("search_products", {"status": "ok", "products": [product]}), AIMessage(content="Respuesta.")]

    def verify(integration, proof):
        assert integration.id == integration_id
        if proof == "verified-test-proof":
            return VerifiedCustomer("42", datetime.now(UTC) + timedelta(minutes=5), "Ana")
        return None

    service = ChatService(engine, settings, run, lambda _: 10, {"test": verify})
    monkeypatch.setattr(app.state, "chat_service", service, raising=False)
    try:
        yield public_id, store_id, service, calls, product
    finally:
        with Session(engine) as db, db.begin():
            db.execute(delete(ChatSession).where(ChatSession.store_id == store_id))
            db.execute(delete(Conversation).where(Conversation.store_id == store_id))
            db.execute(delete(Integration).where(Integration.store_id == store_id))
            db.execute(delete(Store).where(Store.id == store_id))
        engine.dispose()


def browser():
    return TestClient(app, base_url="https://widget.example")


@pytest.mark.integration
def test_widget_resumes_and_retries_with_expected_history_sizes(chat_store):
    public_id, store_id, service, calls, product = chat_store
    client = browser()
    resume = client.post("/api/v1/conversations/resume", json={"store_public_id": public_id})
    assert resume.json() == {"conversation_id": None, "messages": [], "has_older": False}
    for attribute in ("HttpOnly", "Secure", "SameSite=none", "Partitioned"):
        assert attribute in resume.headers["set-cookie"]
    token = client.cookies.get("chat_session")
    with Session(service.engine) as db:
        assert db.get(ChatSession, token) is None
        assert db.get(ChatSession, token_hash(token)).store_id == store_id

    conversation = client.post("/api/v1/conversations", json={}).json()
    assert client.post("/api/v1/conversations", json={}).json() == conversation
    for index in range(7):
        request = {**conversation, "message": f"Pregunta {index}", "client_message_id": str(uuid4())}
        reply = client.post("/api/v1/chat", json=request)
        assert reply.status_code == 200, reply.text
        assert reply.json()["products"] == [product]

    assert client.post("/api/v1/chat", json=request).json() == reply.json()
    assert len(calls) == 7
    assert len(calls[-1]) == 10
    assert calls[-1][0].text == "Pregunta 1"
    assert product["id"] in calls[-1][-1].text
    resumed = client.post("/api/v1/conversations/resume", json={"store_public_id": public_id}).json()
    assert resumed["conversation_id"] == conversation["conversation_id"]
    assert [entry["sequence"] for entry in resumed["messages"]] == list(range(3, 15))
    assert resumed["messages"][-1]["products"] == [product]
    older_request = {**conversation, "store_public_id": public_id, "before_sequence": 3}
    assert resumed["has_older"] is True
    older = client.post("/api/v1/conversations/resume", json=older_request).json()
    assert [entry["sequence"] for entry in older["messages"]] == [1, 2]
    assert older["has_older"] is False

    other = browser()
    other.post("/api/v1/conversations/resume", json={"store_public_id": public_id})
    assert other.post("/api/v1/chat", json=request).status_code == 404
    assert other.post("/api/v1/conversations/resume", json=older_request).status_code == 404


@pytest.mark.integration
def test_customer_proof_can_resume_without_a_cookie(chat_store):
    public_id, _, _, _, _ = chat_store
    client = browser()
    resume = {"store_public_id": public_id, "customer_proof": "verified-test-proof"}
    assert client.post("/api/v1/conversations/resume", json=resume).status_code == 200
    conversation = client.post("/api/v1/conversations", json={}).json()
    assert browser().post("/api/v1/conversations/resume", json=resume).json()["conversation_id"] == conversation["conversation_id"]
    without_proof = client.post("/api/v1/conversations/resume", json={"store_public_id": public_id})
    assert without_proof.json()["conversation_id"] is None
    assert client.post("/api/v1/conversations/resume", json={**resume, "customer_proof": "42"}).status_code == 401


@pytest.mark.integration
def test_failed_turn_can_retry_and_expired_history_is_removed(chat_store, monkeypatch):
    public_id, store_id, service, _, _ = chat_store
    client = browser()
    memory = client.post("/api/v1/conversations/resume", json={"store_public_id": public_id, "in_memory": True})
    assert "set-cookie" not in memory.headers
    client.headers["Authorization"] = f"Bearer {memory.headers['X-Chat-Session']}"
    conversation = client.post("/api/v1/conversations", json={}).json()
    request = {**conversation, "message": "Hola", "client_message_id": str(uuid4())}

    def fail(*args):
        raise ChatError(502, "Falló Gemini.")

    with monkeypatch.context() as patch:
        patch.setattr(service, "run_chat", fail)
        assert client.post("/api/v1/chat", json=request).status_code == 502
    assert client.post("/api/v1/chat", json=request).status_code == 200

    with Session(service.engine) as db, db.begin():
        row = db.scalar(select(Conversation).where(Conversation.store_id == store_id))
        assert len(db.scalars(select(Message).where(Message.conversation_id == row.id)).all()) == 2
        row.last_message_at = datetime.now(UTC) - timedelta(days=91)
        db.flush()
        purge_expired_chat(db, store_id=store_id)
        assert db.scalar(select(Conversation).where(Conversation.store_id == store_id)) is None


@pytest.mark.integration
def test_stream_sends_progress_and_persists_the_final_reply_before_replay(chat_store, monkeypatch):
    public_id, _, service, calls, product = chat_store
    client = browser()
    client.post("/api/v1/conversations/resume", json={"store_public_id": public_id})
    conversation = client.post("/api/v1/conversations", json={}).json()
    request = {**conversation, "message": "¿Tenés remeras?", "client_message_id": str(uuid4())}
    headers = {"Accept": "text/event-stream"}

    async def stream(question, store, history):
        calls.append(question)
        yield AgentUpdate("status", "tools")
        yield AgentUpdate("delta", "Encontré ")
        yield AgentUpdate("delta", "una remera.")
        yield [tool_result("search_products", {"status": "ok", "products": [product]}),
               AIMessage(content=json.dumps({
                   "answer": f"Encontré una remera.\n\n[[product:{product['id']}]]",
                   "mentioned_product_ids": [product["id"]],
                   "additional_product_ids": [],
               }))]

    monkeypatch.setattr(service, "stream_chat", stream)
    response = client.post("/api/v1/chat", headers=headers, json=request)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [event.splitlines() for event in response.text.strip().split("\n\n")]
    assert [event[0] for event in events] == ["event: status", "event: status", "event: delta", "event: delta", "event: done"]
    assert json.loads(events[2][1].removeprefix("data: ")) == "Encontré "
    reply = json.loads(events[-1][1].removeprefix("data: "))
    assert reply == {
        "answer": "Encontré una remera.", "products": [product], "sources": [],
        "blocks": [{"type": "product", "text": "Encontré una remera.", "product_id": product["id"]}],
    }

    assert client.post("/api/v1/chat", json=request).json() == reply
    assert client.post("/api/v1/chat", headers=headers, json=request).text == "\n".join(events[-1]) + "\n\n"
    resumed = client.post("/api/v1/conversations/resume", json={"store_public_id": public_id}).json()
    assert resumed["messages"][-1]["blocks"] == reply["blocks"]
    assert calls == [request["message"]]


@pytest.mark.integration
@pytest.mark.parametrize("disconnect", [False, True])
def test_interrupted_stream_releases_turn_for_retry(chat_store, monkeypatch, disconnect):
    public_id, _, service, calls, _ = chat_store
    client = browser()
    client.post("/api/v1/conversations/resume", json={"store_public_id": public_id})
    conversation = client.post("/api/v1/conversations", json={}).json()
    request = {**conversation, "message": "Hola", "client_message_id": str(uuid4())}
    headers = {"Accept": "text/event-stream"}

    async def interrupted(question, store, history):
        yield AgentUpdate("delta", "Parcial")
        if disconnect:
            await asyncio.sleep(10)
        raise ChatError(502, "Falló Gemini.")

    monkeypatch.setattr(service, "stream_chat", interrupted)
    if disconnect:
        turn = service.begin_turn(
            client.cookies.get("chat_session"), UUID(conversation["conversation_id"]),
            UUID(request["client_message_id"]), request["message"],
        )
        active = client.post("/api/v1/chat", headers=headers, json=request)
        assert active.status_code == 409

        async def disconnect_after_delta():
            sent_delta = asyncio.Event()

            async def send(message):
                if message.get("body", b"").startswith(b"event: delta"):
                    sent_delta.set()

            async def receive():
                await sent_delta.wait()
                return {"type": "http.disconnect"}

            await asyncio.wait_for(ChatEventStream(service, turn)(
                {"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send,
            ), timeout=3)

        asyncio.run(disconnect_after_delta())
    else:
        response = client.post("/api/v1/chat", headers=headers, json=request)
        assert response.status_code == 200
        assert "event: delta" in response.text
        assert "event: error" in response.text
        assert "Falló Gemini." in response.text
        assert "event: done" not in response.text

    assert client.post("/api/v1/chat", json=request).status_code == 200
    with Session(service.engine) as db:
        messages = db.scalars(select(Message).where(
            Message.conversation_id == UUID(conversation["conversation_id"]),
        ).order_by(Message.sequence)).all()
        assert [(message.role, message.content) for message in messages] == [
            ("user", "Hola"), ("assistant", "Respuesta."),
        ]
    assert len(calls) == 1

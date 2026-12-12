import argparse
import json
import logging
import re
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Literal

from google.genai import types
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.agents.structured_output import ProviderStrategy
from langchain.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from pydantic import BaseModel
from pydantic_core import from_json
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.database.connection import create_database_engine
from backend.database.integrations import find_active_store
from backend.embeddings import Embedders
from backend.embeddings.base import EmbeddingError
from backend.services.availability import availability_for_store
from backend.tools import ToolContext
from backend.tools.catalog import (
    get_product_availability,
    get_product_details,
    search_products,
)
from backend.tools.policies import search_policies


logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = """Sos un asistente de ecommerce. Respondé en español.
Podés contestar saludos directamente. Para descubrir productos, usá search_products.
Para ampliar la ficha de un producto identificado, usá get_product_details con su ID.
Para precio, stock o talles disponibles de un producto completo, usá get_product_availability con
su product_id. Para opciones específicas, usá los IDs de variante devueltos por el catálogo.
Si el cliente se refiere a una tarjeta anterior, usá los IDs del historial en el orden mostrado.
Si hay requisitos de precio o stock, incluilos en esa llamada
y ofrecé como válidas solo las variantes verificadas que cumplan todos los requisitos.
Para políticas y preguntas frecuentes, usá search_policies y basá la respuesta en sus fuentes.
Si una búsqueda está vacía, decí qué buscaste. Si falló o no pudo verificar un dato, explicalo.
En answer escribí un mensaje conversacional en Markdown, con el detalle que pida el cliente.
Después del párrafo donde presentás cada producto, poné en su propia línea la marca [[product:ID]],
reemplazando ID por el ID de producto devuelto por la herramienta. Esa marca permite que el cliente
vea la ficha justo debajo del texto. Poné una marca por producto y seguí redactando con libertad.
En mentioned_product_ids listá los IDs de los productos mencionados, en el orden en que los nombrás,
aunque ya tengan marca. En additional_product_ids incluí solo alternativas pertinentes de
search_products que no hayas mencionado. Usá listas vacías cuando corresponda.
"""


PRODUCT_MARKER_PREFIX = "[[product:"
PRODUCT_MARKER = re.compile(r"\[\[product:([^\r\n]*?)(?:(\]\])|(?=[\r\n]|\Z))")


class ShoppingReply(BaseModel):
    answer: str
    mentioned_product_ids: list[str]
    additional_product_ids: list[str]


@dynamic_prompt
def store_prompt(request: ModelRequest[ToolContext]) -> str:
    context = request.runtime.context
    if context is None or not isinstance(context.agent_config, Mapping):
        return _SYSTEM_PROMPT

    profile = {}
    for key in ("store_description", "response_style"):
        value = context.agent_config.get(key)
        if isinstance(value, str) and value.strip():
            profile[key] = value.strip()
    if not profile:
        return _SYSTEM_PROMPT

    return (
        f"{_SYSTEM_PROMPT}\n"
        "Usá el perfil del comercio solo para entender qué vende y adaptar el estilo. "
        "Mantené las reglas anteriores.\n"
        f"{json.dumps(profile, ensure_ascii=False)}"
    )


def build_agent(model: BaseChatModel):
    return create_agent(
        model=model,
        tools=[
            search_products,
            get_product_details,
            get_product_availability,
            search_policies,
        ],
        context_schema=ToolContext,
        middleware=[store_prompt],
        response_format=ProviderStrategy(ShoppingReply),
    )


def create_gemini_model(settings: Settings) -> ChatGoogleGenerativeAI:
    if not settings.gemini_api_key or not settings.gemini_model:
        raise ValueError("Definí GEMINI_API_KEY y GEMINI_MODEL en .env.")

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        api_key=settings.gemini_api_key,
        vertexai=False,
        timeout=20,
        max_retries=2,
    )


def run_turn(
    agent, question: str, context: ToolContext, history: Sequence[BaseMessage] = (),
):
    return agent.invoke(
        {"messages": [*history, HumanMessage(content=question)]},
        config={"recursion_limit": 8},
        context=context,
    )


@dataclass(frozen=True)
class AgentUpdate:
    event: Literal["status", "delta"]
    data: str


def _partial_answer(content: str) -> str:
    start = content.lstrip()
    if not start:
        return ""
    answer = content
    if start.startswith("{"):
        try:
            answer = from_json(start, allow_partial="trailing-strings").get("answer")
        except ValueError:
            return ""
        if not isinstance(answer, str):
            return ""
    for length in range(len(PRODUCT_MARKER_PREFIX) - 1, 0, -1):
        if answer.endswith(PRODUCT_MARKER_PREFIX[:length]):
            answer = answer[:-length]
            break
    return PRODUCT_MARKER.sub("", answer)


async def stream_turn(
    agent, question: str, context: ToolContext, history: Sequence[BaseMessage] = (),
) -> AsyncGenerator[AgentUpdate | list[BaseMessage], None]:
    messages: list[BaseMessage] = []
    using_tools = False
    content = shown = ""
    async with aclosing(agent.astream(
        {"messages": [*history, HumanMessage(content=question)]},
        config={"recursion_limit": 8}, context=context, stream_mode=["messages", "values"], version="v2",
    )) as chunks:
        async for chunk in chunks:
            if chunk["type"] == "messages":
                message, metadata = chunk["data"]
                if not isinstance(message, AIMessageChunk) or metadata.get("langgraph_node") != "model":
                    continue
                if not (message.tool_call_chunks or message.tool_calls or message.invalid_tool_calls):
                    if not using_tools and message.text:
                        content += message.text
                        answer = _partial_answer(content)
                        if answer.startswith(shown) and len(answer) > len(shown):
                            yield AgentUpdate("delta", answer[len(shown):])
                            shown = answer
                    continue
            else:
                messages = chunk["data"]["messages"]
                last = messages[-1]
                if isinstance(last, ToolMessage):
                    using_tools = False
                if not isinstance(last, AIMessage) or not last.tool_calls:
                    continue
            if not using_tools:
                using_tools = True
                content = shown = ""
                yield AgentUpdate("status", "tools")
    yield messages


def create_history_token_counter(
    model: ChatGoogleGenerativeAI,
) -> Callable[[Sequence[BaseMessage]], int | None]:
    client = model.client
    if client is None:
        raise ValueError("El cliente de Gemini no está inicializado.")
    config = types.CountTokensConfig(http_options=types.HttpOptions(
        timeout=2_000, retry_options=types.HttpRetryOptions(attempts=1),
    ))

    def count(history: Sequence[BaseMessage]) -> int | None:
        if not history:
            return 0
        contents = [types.Content(
            role="user" if isinstance(message, HumanMessage) else "model",
            parts=[types.Part(text=message.text)],
        ) for message in history]
        try:
            result = client.models.count_tokens(model=model.model, contents=contents, config=config)
        except Exception as error:
            # A provider or transport failure during counting should not fail the chat.
            logger.warning("Gemini no pudo contar los tokens del historial (%s).", type(error).__name__)
            return None
        total = result.total_tokens if result is not None else None
        return total if total is not None and total > 0 else None

    return count


def gemini_http_status(error: Exception) -> int | None:
    code = getattr(error, "code", None)
    if not isinstance(code, int):
        code = getattr(error.__cause__, "code", None)
    return code if isinstance(code, int) else None


def _gemini_error_message(error: Exception) -> str:
    code = gemini_http_status(error)
    if code is None:
        return f"Gemini no pudo responder ({type(error).__name__}). Revisá el modelo y el acceso."

    if code == 429:
        return "Gemini respondió HTTP 429. Revisá la cuota del proyecto en Google AI Studio."
    if 500 <= code < 600:
        return f"Gemini respondió HTTP {code}. Falló el servicio de Google. Probá de nuevo en unos segundos."
    return f"Gemini respondió HTTP {code}. Revisá el modelo y el acceso del proyecto."


def main() -> None:
    parser = argparse.ArgumentParser(description="Probá el agente con una pregunta.")
    parser.add_argument(
        "pregunta", help="Pregunta para el asistente de la tienda ficticia"
    )
    parser.add_argument(
        "--store",
        default="tienda-demo",
        help="Identificador público del comercio local",
    )
    args = parser.parse_args()
    pregunta = args.pregunta.strip()
    if not pregunta:
        parser.error("Ingresá una pregunta con texto.")

    settings = Settings()
    try:
        model = create_gemini_model(settings)
    except ValueError as error:
        parser.error(str(error))
    engine = create_database_engine(settings)
    try:
        with Session(engine) as session:
            store = find_active_store(session, args.store)
        if store is None:
            parser.error("El comercio indicado no existe o está inactivo.")

        with Embedders(settings) as embedders:
            result = run_turn(
                build_agent(model),
                pregunta,
                ToolContext(
                    engine=engine, embedder=embedders.get(store.embedding_profile), store_id=store.id,
                    availability_lookup=availability_for_store(engine, store.id), agent_config=store.agent_config,
                ),
            )
    except EmbeddingError as error:
        parser.exit(1, f"{error}\n")
    except (ModelError, ChatGoogleGenerativeAIError) as error:
        parser.exit(1, f"{_gemini_error_message(error)}\n")
    finally:
        engine.dispose()

    for message in result["messages"]:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                print(f"Herramienta {call['name']} {call['args']}")
        elif isinstance(message, ToolMessage):
            print(f"Resultado de la herramienta {message.content}")

    print(PRODUCT_MARKER.sub("", result["structured_response"].answer).strip())


if __name__ == "__main__":
    main()

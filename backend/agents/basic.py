import argparse
import json
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.database.connection import create_database_engine
from backend.database.integrations import find_active_store
from backend.embeddings.e5 import E5Embedder
from backend.services.availability import availability_for_store
from backend.tools import ToolContext
from backend.tools.catalog import (
    get_product_availability,
    get_product_details,
    search_products,
)
from backend.tools.policies import search_policies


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
"""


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


async def stream_turn(
    agent, question: str, context: ToolContext, history: Sequence[BaseMessage] = (),
) -> AsyncGenerator[AgentUpdate | list[BaseMessage], None]:
    messages: list[BaseMessage] = []
    using_tools = False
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
                        yield AgentUpdate("delta", message.text)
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
                yield AgentUpdate("status", "tools")
    yield messages


def create_history_token_counter(model_name: str):
    model_name = model_name.removeprefix("models/")
    if model_name in {"gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-3.1-pro-preview"}:
        from transformers import AutoTokenizer

        # Use the same text tokenizer as the SDK's Gemma 4 processor.
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-E4B-it")

        def count_gemma_history(history: Sequence[BaseMessage]) -> int:
            contents = [{
                "role": "user" if isinstance(message, HumanMessage) else "assistant",
                "content": message.text,
            } for message in history]
            tokens = tokenizer.apply_chat_template(contents, tokenize=True, return_dict=True)
            return len(tokens["input_ids"])

        return count_gemma_history

    from google.genai import local_tokenizer, types

    tokenizer = local_tokenizer.LocalTokenizer(model_name=model_name)

    def count(history: Sequence[BaseMessage]) -> int:
        contents = [types.Content(
            role="user" if isinstance(message, HumanMessage) else "model",
            parts=[types.Part(text=message.text)],
        ) for message in history]
        result = tokenizer.count_tokens(contents)
        if result.total_tokens is None:
            raise RuntimeError("El tokenizador local no devolvió un recuento.")
        return result.total_tokens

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

        embedder = E5Embedder(settings.embedding_spec)
        result = run_turn(
            build_agent(model),
            pregunta,
            ToolContext(
                engine=engine, embedder=embedder, store_id=store.id,
                availability_lookup=availability_for_store(engine, store.id), agent_config=store.agent_config,
            ),
        )
    except ModuleNotFoundError as error:
        if error.name != "sentence_transformers":
            raise
        parser.error("Ejecutá el agente con uv run --locked --extra embeddings.")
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

    print(result["messages"][-1].text)


if __name__ == "__main__":
    main()

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager, suppress
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.agents.basic import build_agent, create_gemini_model, create_history_token_counter, run_turn, stream_turn
from backend.api.chat import StorePublicId, chat_service, router as chat_router
from backend.api.health import router as health_router
from backend.core.config import Settings
from backend.database.connection import create_database_engine
from backend.database.conversations import purge_expired_chat
from backend.embeddings import Embedders
from backend.services.availability import availability_for_store
from backend.services.chat import ChatError, ChatService
from backend.tools import ToolContext


logger = logging.getLogger(__name__)
widget_dist = Path(__file__).resolve().parents[1] / "widget" / "dist"


async def maintain_chat_history(engine: Engine) -> None:
    def purge() -> None:
        with Session(engine) as db, db.begin():
            purge_expired_chat(db)

    while True:
        try:
            await asyncio.to_thread(purge)
        except SQLAlchemyError:
            logger.warning("No se pudo limpiar el historial de chat vencido.")
        await asyncio.sleep(3_600)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    settings = Settings()
    database_engine = create_database_engine(settings)
    application.state.database_engine = database_engine
    application.state.chat_service = None
    maintenance = None
    embedders = Embedders(settings)
    try:
        if settings.chat_enabled:
            model = create_gemini_model(settings)
            agent = build_agent(model)

            def chat_context(store):
                return ToolContext(
                    engine=database_engine, embedder=embedders.get(store.embedding_profile), store_id=store.id,
                    availability_lookup=availability_for_store(database_engine, store.id),
                    agent_config=store.agent_config,
                )

            def run_chat(question, store, history):
                return run_turn(agent, question, chat_context(store), history)["messages"]

            async def stream_chat(question, store, history):
                context = await asyncio.to_thread(chat_context, store)
                async with aclosing(stream_turn(agent, question, context, history)) as updates:
                    async for update in updates:
                        yield update

            application.state.chat_service = ChatService(
                database_engine, settings, run_chat, create_history_token_counter(model.model),
                identity_verifiers={}, stream_chat=stream_chat,
            )
            maintenance = asyncio.create_task(maintain_chat_history(database_engine))
        yield
    finally:
        if maintenance:
            maintenance.cancel()
            with suppress(asyncio.CancelledError):
                await maintenance
        embedders.close()
        database_engine.dispose()


app = FastAPI(title="AI Shopping & Customer Support Agent", lifespan=lifespan)
app.state.chat_service = None
app.include_router(health_router)
app.include_router(chat_router)


@app.exception_handler(ChatError)
def chat_error(request: Request, error: ChatError) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=error.status, headers={"Cache-Control": "no-store"})


if widget_dist.is_dir():
    app.mount("/widget", StaticFiles(directory=widget_dist), name="widget")

    @app.get("/embed/{store_public_id}", include_in_schema=False)
    def embed(store_public_id: StorePublicId, service: ChatService = Depends(chat_service)) -> FileResponse:
        origins = " ".join(service.embed_origins(store_public_id))
        return FileResponse(widget_dist / "chat.html", media_type="text/html", headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": f"frame-ancestors {origins}",
            "Referrer-Policy": "no-referrer",
        })

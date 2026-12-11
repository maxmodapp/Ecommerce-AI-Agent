import json
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Annotated
from uuid import UUID

from anyio import CancelScope, to_thread
from fastapi import APIRouter, Depends, Request, Response
from fastapi.sse import EventSourceResponse, format_sse_event
from langchain_core.exceptions import ModelError
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints, model_validator
from sqlalchemy.exc import SQLAlchemyError
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send

from backend.agents.basic import gemini_http_status
from backend.services.chat import ChatError, ChatResponse, ChatService, PendingTurn, ResumedConversation


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["chat"])
CHAT_COOKIE = "chat_session"
CHAT_FAILURE = "El asistente no pudo responder. Probá de nuevo."
MODEL_ERRORS = (ModelError, ChatGoogleGenerativeAIError, GraphRecursionError)
StorePublicId = Annotated[
    str, StringConstraints(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_-]+$")
]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]


class EmptyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResumeRequest(EmptyRequest):
    store_public_id: StorePublicId
    customer_proof: SecretStr | None = None
    in_memory: bool = False
    conversation_id: UUID | None = None
    before_sequence: int | None = Field(default=None, ge=1, le=2**63 - 1)

    @model_validator(mode="after")
    def validate_cursor(self):
        if (self.before_sequence is None) != (self.conversation_id is None):
            raise ValueError("Para cargar mensajes anteriores, enviá conversation_id y before_sequence.")
        if self.before_sequence is not None and (self.customer_proof is not None or self.in_memory):
            raise ValueError("Usá la sesión vigente para cargar mensajes anteriores.")
        return self


class ChatRequest(EmptyRequest):
    conversation_id: UUID
    client_message_id: UUID
    message: Question


class CreatedConversation(BaseModel):
    conversation_id: UUID


def chat_service(request: Request) -> ChatService:
    service = getattr(request.app.state, "chat_service", None)
    if service is None:
        raise ChatError(503, "El chat está deshabilitado en este entorno.")
    return service


def require_json(request: Request) -> None:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json":
        raise ChatError(415, "Enviá el pedido como application/json.")


def session_token(request: Request) -> str | None:
    authorization = request.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() == "bearer" and token:
        return token
    return request.cookies.get(CHAT_COOKIE)


def log_model_failure(error: Exception) -> None:
    logger.warning("Falló un turno del chat. Tipo: %s. Estado de Gemini: %s.",
                   type(error).__name__, gemini_http_status(error))


Service = Annotated[ChatService, Depends(chat_service)]
JsonRequest = [Depends(require_json)]


@router.post("/conversations/resume", dependencies=JsonRequest)
def resume(body: ResumeRequest, request: Request, response: Response, service: Service) -> ResumedConversation:
    response.headers["Cache-Control"] = "no-store"
    if body.before_sequence is not None and body.conversation_id is not None:
        return service.older_messages(
            session_token(request), body.store_public_id, body.conversation_id, body.before_sequence,
        )
    proof = body.customer_proof.get_secret_value() if body.customer_proof is not None else None
    if proof is not None and not 1 <= len(proof) <= 8192:
        raise ChatError(422, "La prueba de identidad no tiene un formato válido.")
    result, token, expires_at = service.resume(
        body.store_public_id, request.cookies.get(CHAT_COOKIE), proof, in_memory=body.in_memory,
    )
    if token is not None:
        if body.in_memory:
            response.headers["X-Chat-Session"] = token
        else:
            response.set_cookie(CHAT_COOKIE, token, expires=expires_at, secure=True, httponly=True, samesite="none")
            # Starlette's Partitioned option requires Python 3.14. This repo runs on 3.12.
            response.headers["Set-Cookie"] += "; Partitioned"
    return result


@router.post("/conversations", dependencies=JsonRequest)
def create_conversation(
    body: EmptyRequest, request: Request, response: Response, service: Service,
) -> CreatedConversation:
    response.headers["Cache-Control"] = "no-store"
    return CreatedConversation(conversation_id=service.create_conversation(session_token(request)))


class ChatEventStream(EventSourceResponse):
    def __init__(self, service: ChatService, result: PendingTurn | ChatResponse):
        self.service = service
        self.pending = result if isinstance(result, PendingTurn) else None
        self.events = self._events(result)
        super().__init__(self.events, headers={
            "Cache-Control": "no-store", "Vary": "Accept", "X-Accel-Buffering": "no",
        })

    async def _abandon(self) -> None:
        if self.pending is not None:
            with CancelScope(shield=True):
                try:
                    await to_thread.run_sync(self.service.finish_turn, self.pending, None)
                except SQLAlchemyError:
                    logger.exception("No se pudo liberar el turno interrumpido del chat.")
                finally:
                    self.pending = None

    async def _events(self, result: PendingTurn | ChatResponse) -> AsyncGenerator[bytes, None]:
        if isinstance(result, ChatResponse):
            yield format_sse_event(event="done", data_str=result.model_dump_json())
            return

        yield format_sse_event(event="status", data_str=json.dumps("preparing"))
        try:
            async with aclosing(self.service.stream_reply(result)) as events:
                async for update in events:
                    if isinstance(update, ChatResponse):
                        self.pending = None
                        yield format_sse_event(event="done", data_str=update.model_dump_json())
                    else:
                        yield format_sse_event(event=update.event, data_str=json.dumps(update.data, ensure_ascii=False))
            return
        except ChatError as error:
            detail = {"status": error.status, "detail": str(error)}
        except MODEL_ERRORS as error:
            log_model_failure(error)
            detail = {"status": 502, "detail": CHAT_FAILURE}
        except Exception:
            logger.exception("Falló el envío incremental del chat.")
            detail = {"status": 500, "detail": CHAT_FAILURE}
        await self._abandon()
        yield format_sse_event(event="error", data_str=json.dumps(detail, ensure_ascii=False))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        except ClientDisconnect:
            pass
        finally:
            with CancelScope(shield=True):
                try:
                    await self.events.aclose()
                finally:
                    await self._abandon()


@router.post(
    "/chat", dependencies=JsonRequest, response_model=ChatResponse,
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
def chat(body: ChatRequest, request: Request, response: Response, service: Service) -> ChatResponse | Response:
    token = session_token(request)
    if request.headers.get("accept", "").strip().lower() == "text/event-stream":
        return ChatEventStream(service, service.begin_turn(token, body.conversation_id, body.client_message_id, body.message))

    response.headers["Cache-Control"] = "no-store"
    response.headers["Vary"] = "Accept"
    try:
        return service.send(token, body.conversation_id, body.client_message_id, body.message)
    except MODEL_ERRORS as error:
        log_model_failure(error)
        raise ChatError(502, CHAT_FAILURE) from error

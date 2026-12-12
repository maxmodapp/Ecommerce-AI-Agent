import json
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from secrets import token_urlsafe
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from anyio import to_thread
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from backend.agents.basic import AgentUpdate, PRODUCT_MARKER, ShoppingReply
from backend.core.config import Settings
from backend.database.conversations import (
    completed_turns, create_widget_conversation, current_conversation, find_chat_session, find_client_message,
    find_reply, find_scoped_conversation, latest_message, latest_sequence, lock_customer_conversation,
    lock_turn, recent_messages, save_chat_session, save_pending_question, save_turn_result,
)
from backend.database.integrations import find_active_store, find_integration, find_store_by_id
from backend.database.models import ChatSession, Message, Store
from backend.integrations import CustomerIdentityVerifier, VerifiedCustomer
from backend.schemas.catalog import ProductCard


HISTORY_TOKEN_LIMIT = 2_000
MAX_REPLY_PRODUCTS = 5
TURN_LEASE = timedelta(minutes=5)


class ChatError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status


class PolicySource(BaseModel):
    title: str
    source_url: str | None


class ReplyBlock(BaseModel):
    type: Literal["text", "product"]
    text: str
    product_id: str | None


class ChatResponse(BaseModel):
    answer: str
    products: list[ProductCard]
    sources: list[PolicySource]
    blocks: list[ReplyBlock] | None = Field(default=None, exclude_if=lambda value: value is None)


class HistoryMessage(BaseModel):
    id: UUID
    sequence: int
    role: str
    content: str
    products: list[ProductCard]
    sources: list[PolicySource]
    blocks: list[ReplyBlock] | None = Field(default=None, exclude_if=lambda value: value is None)


class ResumedConversation(BaseModel):
    conversation_id: UUID | None
    messages: list[HistoryMessage]
    has_older: bool = False


def history_page(db: Session, conversation_id: UUID, before: int | None = None) -> ResumedConversation:
    rows, has_older = recent_messages(db, conversation_id, before)
    messages = [HistoryMessage(
        id=row.id, sequence=row.sequence, role=row.role, content=row.content,
        products=row.message_metadata.get("products", []), sources=row.message_metadata.get("sources", []),
        blocks=row.message_metadata.get("blocks"),
    ) for row in rows]
    return ResumedConversation(conversation_id=conversation_id, messages=messages, has_older=has_older)


def format_response(messages: Sequence[BaseMessage]) -> ChatResponse:
    if not messages or not isinstance(messages[-1], AIMessage) or not messages[-1].text.strip():
        raise ChatError(502, "El asistente no generó una respuesta.")

    products: dict[str, ProductCard] = {}
    search_ids: set[str] = set()
    sources: dict[tuple[str, str | None], PolicySource] = {}
    for message in messages:
        if not isinstance(message, ToolMessage) or message.status == "error":
            continue
        if message.name == "get_product_availability":
            for entry in message.artifact or []:
                product = ProductCard.model_validate(entry)
                products[str(product.id)] = product
            continue
        if message.name not in {"search_products", "get_product_details", "search_policies"}:
            continue

        data = json.loads(message.content)
        if data.get("status") != "ok":
            continue
        if message.name == "search_policies":
            for fragment in data["fragments"]:
                source = PolicySource.model_validate(fragment)
                sources[source.title, source.source_url] = source
        else:
            entries = data["products"] if message.name == "search_products" else [data["product"]]
            for entry in entries:
                product = ProductCard.model_validate(entry)
                product_id = str(product.id)
                products[product_id] = product
                if message.name == "search_products":
                    search_ids.add(product_id)

    answer = messages[-1].text
    if not answer.lstrip().startswith("{"):
        return ChatResponse(answer=answer, products=list(products.values()), sources=list(sources.values()))

    structured = ShoppingReply.model_validate_json(answer)
    clean_answer = PRODUCT_MARKER.sub("", structured.answer).strip("\r\n")
    if not clean_answer.strip():
        raise ChatError(502, "El asistente no generó una respuesta.")

    shown: dict[str, ProductCard] = {}
    blocks: list[ReplyBlock] = []
    fragments: list[str] = []
    cursor = 0
    for marker in PRODUCT_MARKER.finditer(structured.answer):
        fragments.append(structured.answer[cursor:marker.start()])
        cursor = marker.end()
        product_id = marker[1].strip()
        if marker[2] and product_id in products and product_id not in shown and len(shown) < MAX_REPLY_PRODUCTS:
            shown[product_id] = products[product_id]
            blocks.append(ReplyBlock(type="product", text="".join(fragments).strip("\r\n"), product_id=product_id))
            fragments.clear()
    tail = "".join(fragments) + structured.answer[cursor:]
    if tail.strip():
        blocks.append(ReplyBlock(type="text", text=tail.strip("\r\n"), product_id=None))

    fallback_ids = [
        *structured.mentioned_product_ids,
        *(product_id for product_id in structured.additional_product_ids if product_id in search_ids),
    ]
    for product_id in fallback_ids:
        if len(shown) == MAX_REPLY_PRODUCTS:
            break
        if product_id in products:
            shown.setdefault(product_id, products[product_id])
    return ChatResponse(
        answer=clean_answer, products=list(shown.values()), sources=list(sources.values()), blocks=blocks,
    )


def model_history(
    turns: Sequence[tuple[Message, Message]], count_tokens: Callable[[Sequence[BaseMessage]], int | None],
) -> list[BaseMessage]:
    history: list[BaseMessage] = []
    for user, reply in turns:
        history.append(HumanMessage(content=user.content))
        products = reply.message_metadata.get("products", [])
        references = "\n".join(
            f"{position}. ID {product['id']}"
            for position, product in enumerate(products, start=1)
        )
        content = reply.content
        if references:
            content += f"\n\nTarjetas de productos mostradas, en orden:\n{references}"
        history.append(AIMessage(content=content))

    while history:
        total = count_tokens(history)
        if total is None:
            count_tokens = _estimate_history_tokens
            total = _estimate_history_tokens(history)
        if total <= HISTORY_TOKEN_LIMIT:
            break
        history = history[2:]
    return history


def _estimate_history_tokens(history: Sequence[BaseMessage]) -> int:
    # Allow one token per UTF-8 byte plus room for the message role and delimiters.
    return sum(len(message.text.encode("utf-8")) + 8 for message in history)


def token_hash(token: str) -> str:
    return sha256(token.encode()).hexdigest()


def valid_origin(value: str) -> bool:
    try:
        url = urlsplit(value)
        return (
            url.scheme in {"http", "https"} and bool(url.hostname) and not url.username
            and not url.password and value == f"{url.scheme}://{url.netloc}"
            and url.netloc.isascii() and all(c.isalnum() or c in ".-:[]" for c in url.netloc)
            and (url.port is None or url.port > 0)
        )
    except ValueError:
        return False


@dataclass(frozen=True)
class PendingTurn:
    conversation_id: UUID
    message_id: UUID
    claim: str
    store: Store
    question: str
    history: Sequence[tuple[Message, Message]]


class ChatService:
    def __init__(
        self,
        engine: Engine,
        settings: Settings,
        run_chat: Callable[[str, Store, Sequence[BaseMessage]], Sequence[BaseMessage]],
        count_tokens: Callable[[Sequence[BaseMessage]], int | None],
        identity_verifiers: Mapping[str, CustomerIdentityVerifier],
        *,
        stream_chat: Callable[
            [str, Store, Sequence[BaseMessage]], AsyncGenerator[AgentUpdate | list[BaseMessage], None]
        ] | None = None,
    ):
        self.engine = engine
        self.settings = settings
        self.run_chat = run_chat
        self.count_tokens = count_tokens
        self.identity_verifiers = identity_verifiers
        self.stream_chat = stream_chat

    def embed_origins(self, store_public_id: str) -> tuple[str, ...]:
        with Session(self.engine) as db:
            return self._origins(self._store(db, store_public_id))

    def _origins(self, store: Store) -> tuple[str, ...]:
        configured = store.widget_config.get("allowed_origins")
        if store.agent_enabled and isinstance(configured, list):
            return tuple(origin for origin in configured if isinstance(origin, str) and valid_origin(origin))
        if store.public_id == self.settings.chat_store_public_id:
            origin = self.settings.chat_widget_origin
            if valid_origin(origin) and urlsplit(origin).hostname in {"localhost", "127.0.0.1", "::1"}:
                return (origin,)
        return ()

    def _store(self, db: Session, public_id: str) -> Store:
        store = find_active_store(db, public_id)
        if store is None or not self._origins(store):
            raise ChatError(404, "El comercio no tiene un widget habilitado.")
        return store

    def _verified_customer(
        self, db: Session, store: Store, proof: str | None,
    ) -> tuple[UUID | None, VerifiedCustomer | None]:
        if proof is None:
            return None, None
        try:
            integration_id = UUID(str(store.widget_config.get("identity_integration_id")))
        except ValueError:
            raise ChatError(422, "Este comercio todavía no tiene verificación de clientes.") from None
        integration = find_integration(db, integration_id)
        if (integration is None or integration.store_id != store.id
                or integration.status != "active" or integration.platform not in self.identity_verifiers):
            raise ChatError(422, "Este comercio todavía no tiene verificación de clientes.")
        customer = self.identity_verifiers[integration.platform](integration, proof)
        if (customer is None or not customer.external_id or customer.expires_at.tzinfo is None
                or customer.expires_at <= datetime.now(UTC)):
            raise ChatError(401, "La identidad del cliente no pudo verificarse.")
        return integration_id, customer

    def resume(
        self, store_public_id: str, token: str | None, proof: str | None, *, in_memory: bool = False,
    ) -> tuple[ResumedConversation, str | None, datetime]:
        with Session(self.engine) as db, db.begin():
            store = self._store(db, store_public_id)
            integration_id, customer = self._verified_customer(db, store, proof)
            now = datetime.now(UTC)
            current = find_chat_session(db, token_hash(token), lock=True) if token and not in_memory else None
            if current and (current.store_id != store.id or current.expires_at <= now):
                current = None

            external_id = customer.external_id if customer else None
            expires_at = now + timedelta(days=self.settings.chat_session_days)
            if in_memory:
                expires_at = min(expires_at, now + timedelta(hours=2))
            if customer:
                expires_at = min(expires_at, customer.expires_at)
            new_token = None
            if (current is None or (current.integration_id, current.external_customer_id)
                    != (integration_id, external_id)):
                new_token = token_urlsafe(32)
                session = ChatSession(
                    token_hash=token_hash(new_token), store_id=store.id,
                    visitor_id=current.visitor_id if current else uuid4(),
                    integration_id=integration_id, external_customer_id=external_id,
                    customer_name=customer.name if customer else None,
                )
                save_chat_session(db, session, expires_at, replaced=current)
            else:
                session = current
                if customer and expires_at > session.expires_at:
                    save_chat_session(db, session, expires_at)
                    # Refresh the browser expiry with the same credential after a new proof.
                    new_token = token

            conversation = current_conversation(db, session, store)
            transcript = (history_page(db, conversation.id) if conversation is not None
                          else ResumedConversation(conversation_id=None, messages=[]))
            return transcript, new_token, session.expires_at

    def older_messages(
        self, token: str | None, store_public_id: str, conversation_id: UUID, before: int,
    ) -> ResumedConversation:
        with Session(self.engine) as db:
            session, store = self._session(db, token)
            if (store.public_id != store_public_id
                    or find_scoped_conversation(db, session, store, conversation_id) is None):
                raise ChatError(404, "La conversación no está disponible.")
            return history_page(db, conversation_id, before)

    def _session(self, db: Session, token: str | None, *, lock: bool = False) -> tuple[ChatSession, Store]:
        session = find_chat_session(db, token_hash(token), lock=lock) if token else None
        if session is None or session.expires_at <= datetime.now(UTC):
            raise ChatError(401, "La sesión del chat venció. Volvé a abrir el asistente.")
        store = find_store_by_id(db, session.store_id)
        if store is None or not store.active or not self._origins(store):
            raise ChatError(401, "La sesión del chat ya no está disponible.")
        return session, store

    def create_conversation(self, token: str | None) -> UUID:
        with Session(self.engine) as db, db.begin():
            session, store = self._session(db, token, lock=True)
            if session.external_customer_id is not None:
                key = json.dumps([str(store.id), str(session.integration_id), session.external_customer_id])
                lock_customer_conversation(db, key)
            conversation = current_conversation(db, session, store)
            if conversation is None:
                conversation = create_widget_conversation(db, session, store)
            return conversation.id

    def begin_turn(
        self, token: str | None, conversation_id: UUID, client_id: UUID, question: str,
    ) -> PendingTurn | ChatResponse:
        claim = str(uuid4())
        # The loaded history is used after the transaction ends, during inference.
        with Session(self.engine, expire_on_commit=False) as db, db.begin():
            session, store = self._session(db, token)
            conversation = find_scoped_conversation(db, session, store, conversation_id, lock=True)
            if conversation is None:
                raise ChatError(404, "La conversación no está disponible.")
            existing = find_client_message(db, conversation_id, client_id)
            if existing is not None:
                if existing.content != question:
                    raise ChatError(409, "Ese identificador ya corresponde a otro mensaje.")
                saved_reply = find_reply(db, conversation_id, existing.sequence)
                if saved_reply is not None:
                    return ChatResponse(answer=saved_reply.content, **saved_reply.message_metadata)

            if conversation.status != "open":
                raise ChatError(409, "La conversación está cerrada.")

            latest = latest_message(db, conversation_id)
            now = datetime.now(UTC)
            if latest and latest.role == "user":
                until = latest.message_metadata.get("processing_until")
                if until and datetime.fromisoformat(until) > now:
                    raise ChatError(409, "El asistente está procesando una pregunta. Probá de nuevo.")
            if existing is not None and existing is not latest:
                raise ChatError(409, "Esa pregunta quedó pendiente. Enviá un mensaje nuevo.")

            question_row = existing or Message(
                conversation_id=conversation_id, client_message_id=client_id, role="user",
                content=question, sequence=latest.sequence + 1 if latest else 1,
            )
            save_pending_question(
                db, conversation, question_row, claim=claim, started_at=now, processing_until=now + TURN_LEASE,
            )
            message_id, sequence = question_row.id, question_row.sequence
            history = completed_turns(db, conversation_id, before=sequence)

        return PendingTurn(conversation_id, message_id, claim, store, question, history)

    def send(self, token: str | None, conversation_id: UUID, client_id: UUID, question: str) -> ChatResponse:
        turn = self.begin_turn(token, conversation_id, client_id, question)
        if isinstance(turn, ChatResponse):
            return turn

        try:
            history = model_history(turn.history, self.count_tokens)
            reply = format_response(self.run_chat(turn.question, turn.store, history))
        except Exception:
            self.finish_turn(turn, None)
            raise
        self.finish_turn(turn, reply)
        return reply

    async def stream_reply(self, turn: PendingTurn) -> AsyncGenerator[AgentUpdate | ChatResponse, None]:
        history = await to_thread.run_sync(model_history, turn.history, self.count_tokens)
        if self.stream_chat is None:
            messages = await to_thread.run_sync(self.run_chat, turn.question, turn.store, history)
        else:
            messages = []
            async with aclosing(self.stream_chat(turn.question, turn.store, history)) as updates:
                async for update in updates:
                    if isinstance(update, AgentUpdate):
                        yield update
                    else:
                        messages = update
        reply = format_response(messages)
        await to_thread.run_sync(self.finish_turn, turn, reply)
        yield reply

    def finish_turn(self, turn: PendingTurn, reply: ChatResponse | None) -> None:
        with Session(self.engine) as db, db.begin():
            conversation, question = lock_turn(db, turn.conversation_id, turn.message_id)
            if conversation is None or question is None or question.message_metadata.get("claim") != turn.claim:
                if reply:
                    raise ChatError(409, "La solicitud venció. Volvé a consultar la conversación.")
                return

            if reply is not None and latest_sequence(db, turn.conversation_id) != question.sequence:
                raise ChatError(409, "La solicitud venció. Volvé a consultar la conversación.")

            save_turn_result(
                db, conversation, question, answer=reply.answer if reply is not None else None,
                metadata=reply.model_dump(mode="json", exclude={"answer"}) if reply is not None else {},
            )

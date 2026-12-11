from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, aliased

from backend.database.models import ChatSession, Conversation, Message, Store


WIDGET_CHANNEL = "web_widget"
WIDGET_HISTORY_LIMIT = 12
MODEL_TURN_LIMIT = 5


def find_chat_session(db: Session, token_digest: str, *, lock: bool = False) -> ChatSession | None:
    return db.get(ChatSession, token_digest, with_for_update=lock)


def save_chat_session(
    db: Session, session: ChatSession, expires_at: datetime, *, replaced: ChatSession | None = None,
) -> None:
    if replaced is not None:
        db.delete(replaced)
    session.expires_at = expires_at
    db.add(session)


def history_cutoff(store: Store) -> datetime:
    days = store.widget_config.get("history_retention_days", 90)
    if type(days) is not int or not 1 <= days <= 365:
        days = 90
    return datetime.now(UTC) - timedelta(days=days)


def conversation_scope(session: ChatSession, store: Store):
    scope = (
        Conversation.store_id == store.id,
        Conversation.channel == WIDGET_CHANNEL,
        func.coalesce(Conversation.last_message_at, Conversation.created_at) >= history_cutoff(store),
    )
    if session.external_customer_id is None:
        return (*scope, Conversation.visitor_id == session.visitor_id,
                Conversation.external_customer_id.is_(None))
    return (*scope, Conversation.integration_id == session.integration_id,
            Conversation.external_customer_id == session.external_customer_id)


def current_conversation(db: Session, session: ChatSession, store: Store) -> Conversation | None:
    return db.scalar(
        select(Conversation)
        .where(*conversation_scope(session, store), Conversation.status == "open")
        .order_by(func.coalesce(Conversation.last_message_at, Conversation.created_at).desc(),
                  Conversation.id.desc())
        .limit(1)
    )


def find_scoped_conversation(
    db: Session, session: ChatSession, store: Store, conversation_id: UUID, *, lock: bool = False,
) -> Conversation | None:
    query = select(Conversation).where(Conversation.id == conversation_id, *conversation_scope(session, store))
    if lock:
        query = query.with_for_update()
    return db.scalar(query)


def lock_customer_conversation(db: Session, key: str) -> None:
    db.execute(select(func.pg_advisory_xact_lock(func.hashtextextended(key, 0))))


def create_widget_conversation(db: Session, session: ChatSession, store: Store) -> Conversation:
    conversation = Conversation(
        store_id=store.id, integration_id=session.integration_id,
        visitor_id=session.visitor_id, channel=WIDGET_CHANNEL,
        external_customer_id=session.external_customer_id, customer_name=session.customer_name,
    )
    db.add(conversation)
    db.flush()
    return conversation


def find_client_message(db: Session, conversation_id: UUID, client_message_id: UUID) -> Message | None:
    return db.scalar(select(Message).where(Message.conversation_id == conversation_id,
                                           Message.client_message_id == client_message_id))


def find_reply(db: Session, conversation_id: UUID, question_sequence: int) -> Message | None:
    return db.scalar(select(Message).where(
        Message.conversation_id == conversation_id, Message.sequence == question_sequence + 1,
        Message.role == "assistant",
    ))


def latest_message(db: Session, conversation_id: UUID) -> Message | None:
    return db.scalar(select(Message).where(Message.conversation_id == conversation_id)
                     .order_by(Message.sequence.desc()).limit(1))


def save_pending_question(
    db: Session, conversation: Conversation, question: Message, *, claim: str,
    started_at: datetime, processing_until: datetime,
) -> None:
    question.message_metadata = {"claim": claim, "processing_until": processing_until.isoformat()}
    conversation.last_message_at = started_at
    db.add(question)
    db.flush()


def lock_turn(
    db: Session, conversation_id: UUID, message_id: UUID,
) -> tuple[Conversation | None, Message | None]:
    return db.get(Conversation, conversation_id, with_for_update=True), db.get(Message, message_id)


def latest_sequence(db: Session, conversation_id: UUID) -> int | None:
    return db.scalar(select(func.max(Message.sequence)).where(Message.conversation_id == conversation_id))


def save_turn_result(
    db: Session, conversation: Conversation, question: Message, *, answer: str | None,
    metadata: dict[str, Any],
) -> None:
    question.message_metadata = {}
    if answer is None:
        return
    db.add(Message(
        conversation_id=conversation.id, sequence=question.sequence + 1, role="assistant",
        content=answer, message_metadata=metadata,
    ))
    conversation.last_message_at = datetime.now(UTC)


def recent_messages(db: Session, conversation_id: UUID, before: int | None = None) -> tuple[list[Message], bool]:
    query = select(Message).where(Message.conversation_id == conversation_id)
    if before is not None:
        query = query.where(Message.sequence < before)
    messages = db.scalars(query.order_by(Message.sequence.desc()).limit(WIDGET_HISTORY_LIMIT + 1)).all()
    return list(reversed(messages[:WIDGET_HISTORY_LIMIT])), len(messages) > WIDGET_HISTORY_LIMIT


def completed_turns(db: Session, conversation_id: UUID, before: int) -> list[tuple[Message, Message]]:
    user = aliased(Message)
    rows = db.execute(
        select(user, Message)
        .join(user, (user.conversation_id == Message.conversation_id)
                    & (user.sequence == Message.sequence - 1))
        .where(Message.conversation_id == conversation_id, Message.sequence < before,
               Message.role == "assistant", user.role == "user")
        .order_by(Message.sequence.desc())
        .limit(MODEL_TURN_LIMIT)
    ).all()
    return [(user_message, reply) for user_message, reply in reversed(rows)]


def purge_expired_chat(db: Session, *, store_id: UUID | None = None) -> None:
    expired_sessions = select(ChatSession.token_hash).where(ChatSession.expires_at <= func.now())
    stores = select(Store)
    if store_id is not None:
        expired_sessions = expired_sessions.where(ChatSession.store_id == store_id)
        stores = stores.where(Store.id == store_id)
    db.execute(delete(ChatSession).where(ChatSession.token_hash.in_(expired_sessions.limit(500))))
    for store in db.scalars(stores):
        expired_conversations = select(Conversation.id).where(
            Conversation.store_id == store.id,
            Conversation.channel == WIDGET_CHANNEL,
            func.coalesce(Conversation.last_message_at, Conversation.created_at) < history_cutoff(store),
        ).limit(500)
        db.execute(delete(Conversation).where(Conversation.id.in_(expired_conversations)))

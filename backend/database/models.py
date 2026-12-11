from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    MetaData,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    false,
    func,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.core.config import DEFAULT_EMBEDDING_PROFILE


class Base(DeclarativeBase):
    metadata = MetaData(
        naming_convention={
            "pk": "pk_%(table_name)s",
            "fk": "fk_%(table_name)s_%(column_0_N_name)s_%(referred_table_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
        },
    )


class Timestamped:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Store(Timestamped, Base):
    __tablename__ = "stores"

    id: Mapped[UUID] = mapped_column(
        primary_key=True, server_default=func.gen_random_uuid()
    )
    public_id: Mapped[str] = mapped_column(Text, unique=True)
    name: Mapped[str] = mapped_column(Text)
    email: Mapped[str | None] = mapped_column(Text)
    website_url: Mapped[str | None] = mapped_column(Text)
    currency: Mapped[str] = mapped_column(String(3))
    language: Mapped[str] = mapped_column(Text)
    agent_name: Mapped[str | None] = mapped_column(Text)
    custom_instructions: Mapped[str | None] = mapped_column(Text)
    welcome_message: Mapped[str | None] = mapped_column(Text)
    widget_config: Mapped[dict[str, Any]] = mapped_column(
        JSONB, server_default=text("'{}'")
    )
    agent_config: Mapped[dict[str, Any]] = mapped_column(
        JSONB, server_default=text("'{}'")
    )
    embedding_profile: Mapped[str] = mapped_column(Text, server_default=DEFAULT_EMBEDDING_PROFILE)
    active: Mapped[bool] = mapped_column(server_default=true())
    agent_enabled: Mapped[bool] = mapped_column(server_default=false())


class Integration(Timestamped, Base):
    __tablename__ = "integrations"
    __table_args__ = (
        UniqueConstraint("store_id", "id"),
        UniqueConstraint("store_id", "platform", "external_store_id"),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True, server_default=func.gen_random_uuid()
    )
    store_id: Mapped[UUID] = mapped_column(ForeignKey("stores.id"))
    platform: Mapped[str] = mapped_column(Text)
    external_store_id: Mapped[str | None] = mapped_column(Text)
    credential_ref: Mapped[str | None] = mapped_column(Text)
    config: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'"))
    status: Mapped[str] = mapped_column(Text, server_default="pending")
    last_sync_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Product(Timestamped, Base):
    __tablename__ = "products"
    __table_args__ = (
        ForeignKeyConstraint(
            ["store_id", "integration_id"], ["integrations.store_id", "integrations.id"]
        ),
        UniqueConstraint("integration_id", "external_product_id"),
        Index(None, "store_id", "integration_id"),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True, server_default=func.gen_random_uuid()
    )
    store_id: Mapped[UUID] = mapped_column(ForeignKey("stores.id"))
    integration_id: Mapped[UUID] = mapped_column()
    external_product_id: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    brand: Mapped[str | None] = mapped_column(Text)
    categories: Mapped[list[str]] = mapped_column(
        ARRAY(Text), server_default=text("'{}'")
    )
    tags: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    attributes: Mapped[dict[str, Any]] = mapped_column(
        JSONB, server_default=text("'{}'")
    )
    images: Mapped[list[str]] = mapped_column(JSONB, server_default=text("'[]'"))
    product_url: Mapped[str | None] = mapped_column(Text)
    active: Mapped[bool] = mapped_column(server_default=true())
    external_updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )


class ProductEmbedding(Base):
    __tablename__ = "product_embeddings"

    product_id: Mapped[UUID] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"), primary_key=True)
    embedding_model: Mapped[str] = mapped_column(Text, primary_key=True)
    embedding_model_revision: Mapped[str] = mapped_column(Text, primary_key=True)
    indexed_text: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(Text)
    embedding: Mapped[Any] = mapped_column(Vector())


class ProductVariant(Timestamped, Base):
    __tablename__ = "product_variants"
    __table_args__ = (
        UniqueConstraint("product_id", "external_variant_id"),
        CheckConstraint("price >= 0", name="price_nonnegative"),
        CheckConstraint("stock >= 0", name="stock_nonnegative"),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True, server_default=func.gen_random_uuid()
    )
    product_id: Mapped[UUID] = mapped_column(
        ForeignKey("products.id", ondelete="CASCADE")
    )
    external_variant_id: Mapped[str] = mapped_column(Text)
    sku: Mapped[str | None] = mapped_column(Text)
    attributes: Mapped[dict[str, Any]] = mapped_column(
        JSONB, server_default=text("'{}'")
    )
    price: Mapped[Decimal | None] = mapped_column(Numeric)
    stock: Mapped[int | None]
    stock_managed: Mapped[bool | None]
    available: Mapped[bool | None]
    image_url: Mapped[str | None] = mapped_column(Text)
    offer_checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Document(Timestamped, Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("version > 0", name="positive_version"),
        CheckConstraint("(integration_id IS NULL) = (external_document_id IS NULL)", name="complete_source"),
        ForeignKeyConstraint(
            ["store_id", "integration_id"], ["integrations.store_id", "integrations.id"]
        ),
        UniqueConstraint("integration_id", "external_document_id"),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True, server_default=func.gen_random_uuid()
    )
    store_id: Mapped[UUID] = mapped_column(ForeignKey("stores.id"), index=True)
    integration_id: Mapped[UUID | None]
    external_document_id: Mapped[str | None] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    source_type: Mapped[str] = mapped_column(Text)
    source_url: Mapped[str | None] = mapped_column(Text)
    version: Mapped[int] = mapped_column(server_default=text("1"))
    active: Mapped[bool] = mapped_column(server_default=true())


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "embedding_model", "embedding_model_revision", "chunk_index",
                         name="uq_document_chunks_model_position"),
        CheckConstraint("chunk_index >= 0", name="chunk_index_nonnegative"),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True, server_default=func.gen_random_uuid()
    )
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE")
    )
    content: Mapped[str] = mapped_column(Text)
    chunk_index: Mapped[int]
    embedding: Mapped[Any] = mapped_column(Vector())
    embedding_model: Mapped[str] = mapped_column(Text)
    embedding_model_revision: Mapped[str] = mapped_column(Text)
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, server_default=text("'{}'")
    )


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (
        ForeignKeyConstraint(
            ["store_id", "integration_id"], ["integrations.store_id", "integrations.id"]
        ),
        Index(None, "store_id", "last_message_at"),
        Index(None, "store_id", "integration_id"),
        Index(None, "store_id", "visitor_id", "last_message_at"),
        CheckConstraint(
            "status IN ('open', 'closed', 'handed_off')", name="valid_status"
        ),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True, server_default=func.gen_random_uuid()
    )
    store_id: Mapped[UUID] = mapped_column(ForeignKey("stores.id"))
    integration_id: Mapped[UUID | None] = mapped_column()
    visitor_id: Mapped[UUID | None]
    channel: Mapped[str] = mapped_column(Text)
    external_customer_id: Mapped[str | None] = mapped_column(Text)
    customer_name: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, server_default="open")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    last_message_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        UniqueConstraint("conversation_id", "sequence"),
        UniqueConstraint("conversation_id", "external_message_id"),
        UniqueConstraint("conversation_id", "client_message_id"),
        Index(None, "conversation_id", "created_at"),
        CheckConstraint("sequence > 0", name="positive_sequence"),
        CheckConstraint("role IN ('user', 'assistant', 'operator')", name="valid_role"),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True, server_default=func.gen_random_uuid()
    )
    conversation_id: Mapped[UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE")
    )
    sequence: Mapped[int] = mapped_column(BigInteger)
    external_message_id: Mapped[str | None] = mapped_column(Text)
    client_message_id: Mapped[UUID | None]
    role: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    message_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, server_default=text("'{}'")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class ChatSession(Base):
    __tablename__ = "chat_sessions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["store_id", "integration_id"], ["integrations.store_id", "integrations.id"]
        ),
        CheckConstraint(
            "(integration_id IS NULL) = (external_customer_id IS NULL)",
            name="complete_customer_identity",
        ),
    )

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    store_id: Mapped[UUID] = mapped_column(ForeignKey("stores.id"), index=True)
    visitor_id: Mapped[UUID]
    integration_id: Mapped[UUID | None]
    external_customer_id: Mapped[str | None] = mapped_column(Text)
    customer_name: Mapped[str | None] = mapped_column(Text)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class SyncJob(Base):
    __tablename__ = "sync_jobs"
    __table_args__ = (
        CheckConstraint("sync_type IN ('full', 'incremental')", name="valid_sync_type"),
        CheckConstraint(
            "status IN ('pending', 'running', 'succeeded', 'failed')",
            name="valid_status",
        ),
        CheckConstraint(
            "products_created >= 0 AND products_updated >= 0 AND products_deleted >= 0",
            name="product_counts_nonnegative",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True, server_default=func.gen_random_uuid()
    )
    integration_id: Mapped[UUID] = mapped_column(
        ForeignKey("integrations.id"), index=True
    )
    sync_type: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, server_default="pending")
    products_created: Mapped[int] = mapped_column(server_default=text("0"))
    products_updated: Mapped[int] = mapped_column(server_default=text("0"))
    products_deleted: Mapped[int] = mapped_column(server_default=text("0"))
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ToolExecution(Base):
    __tablename__ = "tool_executions"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'succeeded', 'failed')", name="valid_status"
        ),
        CheckConstraint("duration_ms >= 0", name="duration_nonnegative"),
    )

    id: Mapped[UUID] = mapped_column(
        primary_key=True, server_default=func.gen_random_uuid()
    )
    message_id: Mapped[UUID] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), index=True
    )
    tool_name: Mapped[str] = mapped_column(Text)
    arguments: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    status: Mapped[str] = mapped_column(Text)
    duration_ms: Mapped[int | None]
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

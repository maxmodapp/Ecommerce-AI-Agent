"""Queries for reading and persisting the search index in PostgreSQL."""

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    Connection,
    Text,
    cast,
    delete,
    extract,
    insert,
    select,
    update,
)
from sqlalchemy.engine import RowMapping

from backend.core.config import EmbeddingSpec
from backend.database.models import Document, DocumentChunk, Product

PRODUCT_TEXT_FIELDS = (
    "name",
    "description",
    "brand",
    "categories",
    "tags",
    "attributes",
)


def document_source_timestamp():
    return cast(extract("epoch", Document.updated_at) * 1_000_000, BigInteger)


def current_document_chunk(spec: EmbeddingSpec):
    metadata = DocumentChunk.chunk_metadata
    return (
        DocumentChunk.embedding_model == spec.model,
        DocumentChunk.embedding_model_revision == spec.revision,
        metadata["source_version"].as_string() == cast(Document.version, Text),
        metadata["source_updated_at_us"].as_string()
        == cast(document_source_timestamp(), Text),
    )


def has_current_document_chunks(spec: EmbeddingSpec):
    return select(DocumentChunk.id).where(
        DocumentChunk.document_id == Document.id, *current_document_chunk(spec),
    ).exists()


def reusable_document_embeddings(
    connection: Connection, *, store_id: UUID, document_id: UUID, spec: EmbeddingSpec,
) -> dict[str, list[float]]:
    rows = connection.execute(
        select(DocumentChunk.content, DocumentChunk.embedding)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            Document.id == document_id, Document.store_id == store_id,
            DocumentChunk.embedding_model == spec.model, DocumentChunk.embedding_model_revision == spec.revision,
        )
    )
    return {content: list(embedding) for content, embedding in rows}


def products_for_indexing(
    connection: Connection, store_id: UUID, after: UUID | None, limit: int,
    *, integration_id: UUID | None = None,
) -> list[RowMapping]:
    table = Product.__table__
    statement = select(
        Product.id,
        *(table.c[field] for field in PRODUCT_TEXT_FIELDS),
        Product.content_hash,
        Product.embedding_model,
        Product.embedding_model_revision,
        Product.embedding.is_not(None).label("has_embedding"),
    ).where(Product.store_id == store_id, Product.active.is_(True))
    if integration_id is not None:
        statement = statement.where(Product.integration_id == integration_id)
    if after is not None:
        statement = statement.where(Product.id > after)
    return list(
        connection.execute(statement.order_by(Product.id).limit(limit)).mappings()
    )


def save_product_embedding(
    connection: Connection,
    store_id: UUID,
    product: RowMapping,
    spec: EmbeddingSpec,
    indexed_text: str,
    content_hash: str,
    embedding: list[float],
) -> bool:
    table = Product.__table__
    updated_id = connection.scalar(
        update(Product)
        .where(
            Product.id == product["id"],
            Product.store_id == store_id,
            Product.active.is_(True),
            *(
                table.c[field].is_not_distinct_from(product[field])
                for field in PRODUCT_TEXT_FIELDS
            ),
        )
        .values(
            indexed_text=indexed_text,
            content_hash=content_hash,
            embedding_model=spec.model,
            embedding_model_revision=spec.revision,
            embedding=embedding,
        )
        .returning(Product.id)
    )
    return updated_id is not None


def documents_for_indexing(
    connection: Connection,
    store_id: UUID,
    spec: EmbeddingSpec,
    after: UUID | None,
    limit: int,
) -> list[RowMapping]:
    statement = select(
        Document.id,
        Document.content,
        Document.version,
        Document.updated_at,
        document_source_timestamp().label("source_updated_at_us"),
        has_current_document_chunks(spec).label("has_current_chunks"),
    ).where(Document.store_id == store_id, Document.active.is_(True))
    if after is not None:
        statement = statement.where(Document.id > after)
    return list(
        connection.execute(statement.order_by(Document.id).limit(limit)).mappings()
    )


def replace_document_chunks(
    connection: Connection,
    store_id: UUID,
    document: RowMapping,
    spec: EmbeddingSpec,
    chunks: Sequence[str],
    embeddings: Sequence[list[float]],
) -> bool:
    document_id = connection.scalar(
        select(Document.id)
        .where(
            Document.id == document["id"],
            Document.store_id == store_id,
            Document.active.is_(True),
            Document.version == document["version"],
            Document.updated_at == document["updated_at"],
            Document.content == document["content"],
        )
        .with_for_update()
    )
    if document_id is None:
        return False

    # Publicamos todos los fragmentos de la misma versión en una transacción.
    table = DocumentChunk.__table__
    connection.execute(delete(table).where(table.c.document_id == document_id))
    if chunks:
        metadata = {
            "source_version": document["version"],
            "source_updated_at_us": document["source_updated_at_us"],
        }
        connection.execute(
            insert(table),
            [
                {
                    "document_id": document_id,
                    "chunk_index": index,
                    "content": chunk,
                    "embedding": embedding,
                    "embedding_model": spec.model,
                    "embedding_model_revision": spec.revision,
                    "metadata": metadata,
                }
                for index, (chunk, embedding) in enumerate(
                    zip(chunks, embeddings, strict=True)
                )
            ],
        )
    return True

"""Queries for reading and persisting the search index in PostgreSQL."""

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    Connection,
    Text,
    and_,
    cast,
    delete,
    extract,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.engine import RowMapping
from sqlalchemy.dialects.postgresql import insert as pg_insert

from backend.core.config import EmbeddingSpec
from backend.database.models import Document, DocumentChunk, Product, ProductEmbedding, Store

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
        func.vector_dims(DocumentChunk.embedding) == spec.dimensions,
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
            func.vector_dims(DocumentChunk.embedding) == spec.dimensions,
        )
    )
    return {content: list(embedding) for content, embedding in rows}


def current_product_embedding(spec: EmbeddingSpec):
    return (
        ProductEmbedding.product_id == Product.id,
        ProductEmbedding.embedding_model == spec.model,
        ProductEmbedding.embedding_model_revision == spec.revision,
        func.vector_dims(ProductEmbedding.embedding) == spec.dimensions,
    )


def products_for_indexing(
    connection: Connection, store_id: UUID, spec: EmbeddingSpec, after: UUID | None, limit: int,
    *, integration_id: UUID | None = None,
) -> list[RowMapping]:
    table = Product.__table__
    statement = select(
        Product.id,
        *(table.c[field] for field in PRODUCT_TEXT_FIELDS),
        ProductEmbedding.content_hash,
    ).select_from(Product).outerjoin(
        ProductEmbedding, and_(*current_product_embedding(spec)),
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
    product_id = connection.scalar(
        select(Product.id)
        .where(
            Product.id == product["id"],
            Product.store_id == store_id,
            Product.active.is_(True),
            *(
                table.c[field].is_not_distinct_from(product[field])
                for field in PRODUCT_TEXT_FIELDS
            ),
        )
        .with_for_update()
    )
    if product_id is None:
        return False
    statement = pg_insert(ProductEmbedding).values(
        product_id=product_id, embedding_model=spec.model, embedding_model_revision=spec.revision,
        indexed_text=indexed_text, content_hash=content_hash, embedding=embedding,
    )
    connection.execute(statement.on_conflict_do_update(
        index_elements=ProductEmbedding.__table__.primary_key.columns,
        set_={"indexed_text": indexed_text, "content_hash": content_hash, "embedding": embedding},
    ))
    return True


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
    connection.execute(delete(table).where(
        table.c.document_id == document_id,
        table.c.embedding_model == spec.model,
        table.c.embedding_model_revision == spec.revision,
    ))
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


def lock_embedding_profile(connection: Connection, store_id: UUID) -> str | None:
    return connection.scalar(
        select(Store.embedding_profile).where(Store.id == store_id, Store.active.is_(True)).with_for_update()
    )


def missing_embeddings(connection: Connection, store_id: UUID, spec: EmbeddingSpec) -> tuple[int, int]:
    has_product_embedding = select(ProductEmbedding.product_id).where(*current_product_embedding(spec)).exists()
    products = connection.scalar(select(func.count()).select_from(Product).where(
        Product.store_id == store_id, Product.active.is_(True), ~has_product_embedding,
    ))
    documents = connection.scalar(select(func.count()).select_from(Document).where(
        Document.store_id == store_id, Document.active.is_(True), ~has_current_document_chunks(spec),
    ))
    return products, documents


def set_embedding_profile(connection: Connection, store_id: UUID, profile: str) -> None:
    connection.execute(update(Store).where(Store.id == store_id).values(embedding_profile=profile))

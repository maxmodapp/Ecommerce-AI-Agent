from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any
from uuid import UUID

from backend.database.index_repository import (
    documents_for_indexing,
    lock_embedding_profile,
    missing_embeddings,
    products_for_indexing,
    replace_document_chunks,
    reusable_document_embeddings,
    save_product_embedding,
    set_embedding_profile,
)
from backend.embeddings.base import Embedder, EmbeddingError
from sqlalchemy import Engine
from sqlalchemy.engine import RowMapping

INDEX_BATCH_SIZE = 32
DOCUMENT_CHUNK_SIZE = 320
DOCUMENT_CHUNK_OVERLAP = 40
API_DOCUMENT_CHUNK_SIZE = 1200
API_DOCUMENT_CHUNK_OVERLAP = 160


@dataclass
class IndexStats:
    indexed: int = 0
    unchanged: int = 0
    skipped: int = 0


@dataclass(frozen=True)
class PreparedDocumentIndex:
    chunks: list[str]
    vectors: list[list[float]]
    generated: int
    reused: int


def _attribute_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, bool):
        return ["sí" if value else "no"]
    if isinstance(value, list):
        return [entry for item in value for entry in _attribute_values(item)]
    if isinstance(value, dict):
        return [
            f"{key}: {', '.join(values)}"
            for key, item in sorted(value.items())
            if (values := _attribute_values(item))
        ]
    text = " ".join(str(value).split())
    return [text] if text else []


def _render_values(value: Any) -> str:
    values: dict[str, str] = {}
    for entry in _attribute_values(value):
        values.setdefault(entry.casefold(), entry)
    return ", ".join(values.values())


def product_search_text(product: Mapping[str, Any]) -> str:
    parts = [
        _render_values(product[field])
        for field in ("name", "description", "brand", "categories", "tags")
    ]
    parts.extend(
        f"{key}: {text}"
        for key, value in sorted(product["attributes"].items())
        if (text := _render_values(value))
    )
    return ". ".join(part.rstrip(".") for part in parts if part)


def document_chunks(content: str, embedder: Embedder) -> list[str]:
    if embedder.token_offsets is not None and embedder.passage_token_limit is not None:
        size = min(DOCUMENT_CHUNK_SIZE, embedder.passage_token_limit)
        overlap = min(DOCUMENT_CHUNK_OVERLAP, size // 4)
        return _split_document(content, embedder.token_offsets(content), size, overlap)
    return _split_document(
        content, [(index, index + 1) for index in range(len(content))],
        API_DOCUMENT_CHUNK_SIZE, API_DOCUMENT_CHUNK_OVERLAP,
    )


def _split_document(
    content: str, offsets: list[tuple[int, int]], size: int, overlap: int,
) -> list[str]:
    starts = [start for start, _ in offsets]
    chunks = []
    start = 0
    while start < len(offsets):
        end = min(start + size, len(offsets))
        if end < len(offsets):
            paragraph_end = content.rfind(
                "\n\n", offsets[start + size // 2][0], offsets[end - 1][1]
            )
            if paragraph_end >= 0:
                end = bisect_left(starts, paragraph_end, start + size // 2, end)
        chunk = content[offsets[start][0] : offsets[end - 1][1]].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(offsets):
            break
        start = max(start + 1, end - overlap)
    return chunks


def prepare_document_index(
    content: str, embedder: Embedder, previous: Mapping[str, list[float]],
) -> PreparedDocumentIndex:
    chunks = document_chunks(content, embedder)
    missing = list(dict.fromkeys(chunk for chunk in chunks if chunk not in previous))
    vectors = dict(previous)
    for start in range(0, len(missing), INDEX_BATCH_SIZE):
        batch = missing[start : start + INDEX_BATCH_SIZE]
        vectors.update(zip(batch, embedder.embed_passages(batch), strict=True))
    return PreparedDocumentIndex(
        chunks, [vectors[chunk] for chunk in chunks],
        generated=len(missing), reused=sum(chunk in previous for chunk in chunks),
    )


def index_products(
    engine: Engine, embedder: Embedder, *, store_id: UUID, integration_id: UUID | None = None,
) -> IndexStats:
    stats = IndexStats()
    after = None
    while True:
        with engine.connect() as connection:
            products = products_for_indexing(
                connection, store_id, embedder.spec, after, INDEX_BATCH_SIZE, integration_id=integration_id,
            )
        if not products:
            return stats

        pending: list[tuple[RowMapping, str, str, str]] = []
        for product in products:
            text = product_search_text(product)
            if not text:
                stats.skipped += 1
                continue

            indexed_text = embedder.spec.passage_prefix + text
            digest = sha256(indexed_text.encode("utf-8")).hexdigest()
            if digest == product["content_hash"]:
                stats.unchanged += 1
            else:
                pending.append((product, text, indexed_text, digest))

        if pending:
            vectors = embedder.embed_passages([text for _, text, _, _ in pending])
            with engine.begin() as connection:
                for (product, _, indexed_text, digest), vector in zip(
                    pending, vectors, strict=True
                ):
                    if save_product_embedding(
                        connection,
                        store_id,
                        product,
                        embedder.spec,
                        indexed_text,
                        digest,
                        vector,
                    ):
                        stats.indexed += 1
                    else:
                        stats.skipped += 1
        after = products[-1]["id"]


def index_documents(
    engine: Engine, embedder: Embedder, *, store_id: UUID
) -> IndexStats:
    stats = IndexStats()
    after = None
    while True:
        with engine.connect() as connection:
            documents = documents_for_indexing(
                connection, store_id, embedder.spec, after, INDEX_BATCH_SIZE
            )
        if not documents:
            return stats

        for document in documents:
            if document["has_current_chunks"]:
                stats.unchanged += 1
                continue

            with engine.connect() as connection:
                previous = reusable_document_embeddings(
                    connection, store_id=store_id, document_id=document["id"], spec=embedder.spec,
                )
            index = prepare_document_index(document["content"], embedder, previous)
            with engine.begin() as connection:
                published = replace_document_chunks(
                    connection, store_id, document, embedder.spec, index.chunks, index.vectors,
                )
            if published and index.chunks:
                stats.indexed += 1
            else:
                stats.skipped += 1
        after = documents[-1]["id"]


def activate_embedding_profile(
    engine: Engine, embedder: Embedder, *, store_id: UUID, profile: str,
) -> None:
    with engine.begin() as connection:
        if lock_embedding_profile(connection, store_id) is None:
            raise EmbeddingError("La tienda no existe o está inactiva.")
        products, documents = missing_embeddings(connection, store_id, embedder.spec)
        if products or documents:
            raise EmbeddingError(
                f"Reindexá la tienda antes de activar el perfil. Pendientes: {products} productos y {documents} documentos."
            )
        set_embedding_profile(connection, store_id, profile)

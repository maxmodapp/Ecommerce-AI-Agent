from uuid import UUID

from sqlalchemy import Engine

from backend.database.search import (
    DocumentMatch,
    ProductFilters,
    ProductMatch,
    find_documents,
    find_products,
)
from backend.embeddings.base import Embedder


def _query_vector(
    embedder: Embedder, query: str, limit: int, max_distance: float | None
) -> list[float]:
    query = query.strip()
    if not query:
        raise ValueError("Ingresá un texto para la búsqueda.")
    if limit < 1:
        raise ValueError("El límite de resultados debe ser positivo.")
    if max_distance is not None and not 0 <= max_distance <= 2:
        raise ValueError("La distancia coseno máxima debe estar entre 0 y 2.")
    return embedder.embed_query(query)


def search_products(
    engine: Engine,
    embedder: Embedder,
    *,
    store_id: UUID,
    query: str,
    filters: ProductFilters | None = None,
    limit: int = 5,
    max_distance: float | None = None,
) -> list[ProductMatch]:
    vector = _query_vector(embedder, query, limit, max_distance)
    with engine.connect() as connection:
        return find_products(
            connection,
            store_id=store_id,
            vector=vector,
            spec=embedder.spec,
            filters=filters or ProductFilters(),
            limit=limit,
            max_distance=max_distance,
        )


def search_documents(
    engine: Engine,
    embedder: Embedder,
    *,
    store_id: UUID,
    query: str,
    limit: int = 5,
    max_distance: float | None = None,
) -> list[DocumentMatch]:
    vector = _query_vector(embedder, query, limit, max_distance)
    with engine.connect() as connection:
        return find_documents(
            connection,
            store_id=store_id,
            vector=vector,
            spec=embedder.spec,
            limit=limit,
            max_distance=max_distance,
        )

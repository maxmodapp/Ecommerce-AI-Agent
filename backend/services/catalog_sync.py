from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

import httpx
from sqlalchemy import Engine

from backend.database.index_repository import lock_embedding_profile
from backend.database.integrations import (
    find_active_integration_source, finish_catalog_sync, record_catalog_changes, start_catalog_sync,
    try_lock_sync, unlock_sync,
)
from backend.database.products import CatalogChanges, save_catalog_snapshot
from backend.embeddings.base import Embedder
from backend.integrations.base import CatalogError
from backend.integrations.registry import catalog_adapter
from backend.schemas.catalog import CatalogProduct
from backend.services.indexing import IndexStats, index_products


@dataclass(frozen=True)
class CatalogSyncResult:
    job_id: UUID
    changes: CatalogChanges
    index: IndexStats


def _validate_snapshot(products: list[CatalogProduct]) -> None:
    product_ids = set()
    variant_ids = set()
    for product in products:
        if product.external_product_id in product_ids:
            raise CatalogError("El catálogo contiene un ID de producto duplicado.")
        product_ids.add(product.external_product_id)
        for variant in product.variants:
            if variant.external_variant_id in variant_ids:
                raise CatalogError("El catálogo contiene un ID de variante duplicado.")
            variant_ids.add(variant.external_variant_id)


def sync_catalog(
    engine: Engine, get_embedder: Callable[[str], Embedder], http: httpx.Client, *, integration_id: UUID,
) -> CatalogSyncResult:
    # Hold the session lock across the HTTP reads, but keep DB transactions short.
    with engine.connect() as connection:
        locked = try_lock_sync(connection, str(integration_id))
        connection.commit()
        if not locked:
            raise CatalogError("Ya hay una sincronización en curso para esta integración.")

        try:
            with connection.begin():
                source = find_active_integration_source(connection, integration_id)
                if source is None:
                    raise CatalogError("La integración no existe o está inactiva.")
                job_id = start_catalog_sync(connection, integration_id)

            try:
                embedder = get_embedder(source["embedding_profile"])
                adapter = catalog_adapter(source["platform"], source["config"], http)
                products = adapter.fetch_catalog()
                _validate_snapshot(products)
                with connection.begin():
                    if lock_embedding_profile(connection, source["store_id"]) != source["embedding_profile"]:
                        raise CatalogError("El perfil de embeddings cambió. Volvé a sincronizar el catálogo.")
                    changes = save_catalog_snapshot(
                        connection, store_id=source["store_id"], integration_id=integration_id, catalog=products,
                    )
                    record_catalog_changes(connection, job_id, changes)
                stats = index_products(engine, embedder, store_id=source["store_id"], integration_id=integration_id)
                with connection.begin():
                    finish_catalog_sync(connection, job_id, integration_id, error=None)
            except (Exception, KeyboardInterrupt) as error:
                detail = str(error) if isinstance(error, CatalogError) else type(error).__name__
                with connection.begin():
                    finish_catalog_sync(connection, job_id, integration_id, error=detail)
                raise
            return CatalogSyncResult(job_id, changes, stats)
        finally:
            # Unlock before returning the connection to the pool.
            unlock_sync(connection, str(integration_id))
            connection.commit()

from uuid import UUID

import httpx
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from backend.database.integrations import find_active_store_integration, has_active_integration
from backend.database.products import find_offer_references
from backend.integrations.base import AvailabilityAdapter, CatalogError
from backend.integrations.registry import CATALOG_ADAPTERS, catalog_adapter
from backend.schemas.catalog import AvailabilityLookup, AvailabilityUnavailable


def availability_for_store(engine: Engine, store_id: UUID) -> AvailabilityLookup | None:
    with engine.connect() as connection:
        enabled = has_active_integration(connection, store_id, tuple(CATALOG_ADAPTERS))
    if not enabled:
        return None

    def lookup(requested_store_id: UUID, integration_id: UUID, external_ids: list[str]):
        if requested_store_id != store_id:
            raise AvailabilityUnavailable("La consulta pertenece a otro comercio.")
        try:
            with engine.connect() as connection:
                source = find_active_store_integration(connection, store_id, integration_id)
                if source is None:
                    return {}
                offers = find_offer_references(
                    connection, store_id=store_id, integration_id=integration_id, external_ids=external_ids,
                )
            with httpx.Client(timeout=httpx.Timeout(6.0, connect=2.0)) as http:
                adapter = catalog_adapter(source["platform"], source["config"], http)
                return adapter.fetch_availability(offers) if isinstance(adapter, AvailabilityAdapter) else {}
        except (CatalogError, SQLAlchemyError) as error:
            raise AvailabilityUnavailable("No se pudo verificar la disponibilidad en la tienda.") from error

    return lookup

from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import Connection, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import RowMapping
from sqlalchemy.orm import Session

from backend.core.config import DEFAULT_EMBEDDING_PROFILE
from backend.database.models import Integration, Store, SyncJob
from backend.database.products import CatalogChanges


def find_active_store(db: Session, public_id: str) -> Store | None:
    return db.scalar(select(Store).where(Store.public_id == public_id, Store.active.is_(True)))


def find_store_by_id(db: Session, store_id: UUID) -> Store | None:
    return db.get(Store, store_id)


def find_integration(db: Session, integration_id: UUID) -> Integration | None:
    return db.get(Integration, integration_id)


def has_active_integration(connection: Connection, store_id: UUID, platforms: Sequence[str]) -> bool:
    return connection.scalar(select(Integration.id).where(
        Integration.store_id == store_id, Integration.status == "active",
        Integration.platform.in_(platforms),
    ).limit(1)) is not None


def find_active_store_integration(
    connection: Connection, store_id: UUID, integration_id: UUID,
) -> RowMapping | None:
    return connection.execute(select(Integration.platform, Integration.config).where(
        Integration.store_id == store_id, Integration.id == integration_id, Integration.status == "active",
    )).mappings().one_or_none()


def find_active_integration_source(connection: Connection, integration_id: UUID) -> RowMapping | None:
    return connection.execute(select(Integration.__table__, Store.embedding_profile).join(Store).where(
        Integration.id == integration_id, Integration.status == "active", Store.active.is_(True),
    )).mappings().one_or_none()


def active_integration_ids(
    connection: Connection, *, store_public_id: str, platform: str,
) -> Sequence[UUID]:
    return connection.scalars(select(Integration.id).join(Store).where(
        Store.public_id == store_public_id, Store.active.is_(True),
        Integration.platform == platform, Integration.status == "active",
    )).all()


def try_lock_sync(connection: Connection, key: str) -> bool:
    return bool(connection.scalar(text("SELECT pg_try_advisory_lock(hashtextextended(:source, 0))"),
                                  {"source": key}))


def unlock_sync(connection: Connection, key: str) -> None:
    connection.execute(text("SELECT pg_advisory_unlock(hashtextextended(:source, 0))"),
                       {"source": key})


def configure_catalog_source(
    connection: Connection, *, store_public_id: str, name: str, platform: str,
    base_url: str, public_url: str, currency: str, default_agent_config: dict[str, str] | None = None,
    default_embedding_profile: str = DEFAULT_EMBEDDING_PROFILE,
) -> UUID:
    connection.execute(pg_insert(Store).values(
        public_id=store_public_id, name=name, currency=currency, language="es", website_url=public_url,
        agent_enabled=True, widget_config={"allowed_origins": [public_url]},
        agent_config=default_agent_config or {},
        embedding_profile=default_embedding_profile,
    ).on_conflict_do_nothing(index_elements=[Store.public_id]))
    store = connection.execute(select(Store.__table__).where(Store.public_id == store_public_id)
                               .with_for_update()).mappings().one()
    if not store["active"] or store["currency"] != currency:
        raise ValueError("El comercio está inactivo o usa una moneda distinta de la integración.")
    widget_config = store["widget_config"]
    origins = widget_config.get("allowed_origins", [])
    if not isinstance(origins, list):
        raise ValueError("La configuración de orígenes del widget debe ser una lista.")
    changes = {}
    if default_agent_config:
        agent_config = {**default_agent_config, **store["agent_config"]}
        if agent_config != store["agent_config"]:
            changes["agent_config"] = agent_config
    if public_url not in origins or not store["agent_enabled"]:
        if public_url not in origins:
            origins = [*origins, public_url]
        changes.update(agent_enabled=True, widget_config={**widget_config, "allowed_origins": origins})
    if changes:
        connection.execute(update(Store).where(Store.id == store["id"]).values(**changes))

    integrations = Integration.__table__
    existing = connection.execute(select(integrations).where(
        Integration.store_id == store["id"], Integration.platform == platform,
    )).mappings().all()
    if len(existing) > 1:
        raise ValueError("El comercio ya tiene varias instalaciones para esta plataforma.")
    source_config = {"base_url": base_url, "public_url": public_url}
    if not existing:
        return connection.execute(insert(Integration).values(
            store_id=store["id"], platform=platform, config=source_config, status="active",
        ).returning(Integration.id)).scalar_one()

    source = existing[0]
    if source["status"] != "active" or any(source["config"].get(key) != value for key, value in source_config.items()):
        raise ValueError("La integración ya existe con otro origen o está inactiva.")
    return source["id"]


def start_catalog_sync(connection: Connection, integration_id: UUID) -> UUID:
    now = datetime.now(UTC)
    # The integration lock is held here, so an earlier running row came from an interrupted process.
    connection.execute(update(SyncJob).where(
        SyncJob.integration_id == integration_id, SyncJob.sync_type == "full", SyncJob.status == "running",
    ).values(status="failed", finished_at=now, error_message="La sincronización anterior se interrumpió."))
    return connection.execute(insert(SyncJob).values(
        integration_id=integration_id, sync_type="full", status="running", started_at=now,
    ).returning(SyncJob.id)).scalar_one()


def record_catalog_changes(connection: Connection, job_id: UUID, changes: CatalogChanges) -> None:
    connection.execute(update(SyncJob).where(SyncJob.id == job_id).values(
        products_created=changes.created, products_updated=changes.updated, products_deleted=changes.deactivated,
    ))


def finish_catalog_sync(connection: Connection, job_id: UUID, integration_id: UUID, error: str | None) -> None:
    finished = datetime.now(UTC)
    connection.execute(update(SyncJob).where(SyncJob.id == job_id).values(
        finished_at=finished, status="failed" if error is not None else "succeeded", error_message=error,
    ))
    if error is None:
        connection.execute(update(Integration).where(Integration.id == integration_id).values(last_sync_at=finished))

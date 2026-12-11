from uuid import UUID

from sqlalchemy import Connection, insert, select, update
from sqlalchemy.engine import RowMapping

from backend.core.config import EmbeddingSpec
from backend.database.index_repository import document_source_timestamp, has_current_document_chunks
from backend.database.models import Document
from backend.schemas.policies import PolicyDocument


def find_policy_document(
    connection: Connection, *, store_id: UUID, integration_id: UUID,
    external_document_id: str, spec: EmbeddingSpec,
) -> RowMapping | None:
    return connection.execute(
        select(Document.__table__, has_current_document_chunks(spec).label("has_current_chunks")).where(
            Document.store_id == store_id, Document.integration_id == integration_id,
            Document.external_document_id == external_document_id,
        )
    ).mappings().one_or_none()


def save_policy_document(
    connection: Connection, *, store_id: UUID, integration_id: UUID,
    policy: PolicyDocument, previous: RowMapping | None,
) -> RowMapping | None:
    values = {
        "title": policy.title, "content": policy.content, "source_type": "policy",
        "source_url": policy.source_url, "active": True,
    }
    if previous is None:
        statement = insert(Document).values(
            store_id=store_id, integration_id=integration_id,
            external_document_id=policy.external_document_id, **values,
        )
    else:
        version = previous["version"] + int(previous["content"] != policy.content)
        statement = update(Document).where(
            Document.id == previous["id"], Document.store_id == store_id,
            Document.integration_id == integration_id, Document.external_document_id == policy.external_document_id,
            Document.version == previous["version"], Document.updated_at == previous["updated_at"],
        ).values(version=version, **values)
    return connection.execute(statement.returning(
        Document.id, Document.content, Document.version, Document.updated_at,
        document_source_timestamp().label("source_updated_at_us"),
    )).mappings().one_or_none()

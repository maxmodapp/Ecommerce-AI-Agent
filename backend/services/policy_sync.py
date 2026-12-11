from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

import httpx
from sqlalchemy import Engine

from backend.database.index_repository import (
    lock_embedding_profile, replace_document_chunks, reusable_document_embeddings,
)
from backend.database.integrations import find_active_integration_source, try_lock_sync, unlock_sync
from backend.database.policies import find_policy_document, save_policy_document
from backend.embeddings.base import Embedder
from backend.integrations.base import PolicySourceError
from backend.integrations.registry import policy_adapter
from backend.services.indexing import prepare_document_index


@dataclass
class PolicySyncResult:
    indexed: int = 0
    unchanged: int = 0
    generated: int = 0
    reused: int = 0


def sync_policies(
    engine: Engine, get_embedder: Callable[[str], Embedder], http: httpx.Client, *, integration_id: UUID,
) -> PolicySyncResult:
    result = PolicySyncResult()
    lock_key = f"policies:{integration_id}"
    with engine.connect() as connection:
        locked = try_lock_sync(connection, lock_key)
        connection.commit()
        if not locked:
            raise PolicySourceError("Ya hay una sincronización de políticas en curso para esta integración.")
        try:
            with connection.begin():
                source = find_active_integration_source(connection, integration_id)
                if source is None:
                    raise PolicySourceError("La integración no existe o está inactiva.")
            store_id = source["store_id"]
            embedder = get_embedder(source["embedding_profile"])
            spec = embedder.spec
            documents = policy_adapter(source["platform"], source["config"], http).fetch_policies()
            if len({document.external_document_id for document in documents}) != len(documents):
                raise PolicySourceError("La fuente contiene un ID de documento duplicado.")

            for policy in documents:
                with connection.begin():
                    previous = find_policy_document(
                        connection, store_id=store_id, integration_id=integration_id,
                        external_document_id=policy.external_document_id, spec=spec,
                    )
                    if (previous and previous["active"] and previous["has_current_chunks"]
                            and all(previous[field] == getattr(policy, field) for field in ("title", "content", "source_url"))):
                        result.unchanged += 1
                        continue
                    vectors = reusable_document_embeddings(
                        connection, store_id=store_id, document_id=previous["id"], spec=spec,
                    ) if previous else {}

                index = prepare_document_index(policy.content, embedder, vectors)
                if not index.chunks:
                    raise PolicySourceError("El documento de políticas no contiene fragmentos indexables.")
                with connection.begin():
                    if lock_embedding_profile(connection, store_id) != source["embedding_profile"]:
                        raise PolicySourceError("El perfil de embeddings cambió. Volvé a sincronizar las políticas.")
                    if find_active_integration_source(connection, integration_id) is None:
                        raise PolicySourceError("La integración quedó inactiva durante la sincronización.")
                    document = save_policy_document(
                        connection, store_id=store_id, integration_id=integration_id, policy=policy, previous=previous,
                    )
                    if document is None or not replace_document_chunks(
                        connection, store_id, document, spec, index.chunks, index.vectors,
                    ):
                        raise PolicySourceError("El documento cambió durante la sincronización. Volvé a intentarlo.")
                result.indexed += 1
                result.generated += index.generated
                result.reused += index.reused
        finally:
            unlock_sync(connection, lock_key)
            connection.commit()
    return result

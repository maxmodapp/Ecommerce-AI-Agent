from collections.abc import Mapping
from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy import Engine

from backend.embeddings.base import Embedder
from backend.schemas.catalog import AvailabilityLookup as AvailabilityLookup
from backend.schemas.catalog import AvailabilityUnavailable as AvailabilityUnavailable
from backend.schemas.catalog import VariantAvailability as VariantAvailability


@dataclass(frozen=True)
class ToolContext:
    engine: Engine
    embedder: Embedder
    store_id: UUID
    availability_lookup: AvailabilityLookup | None = None
    agent_config: Mapping[str, object] = field(default_factory=dict)

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from backend.database.models import Integration


@dataclass(frozen=True)
class VerifiedCustomer:
    external_id: str
    expires_at: datetime
    name: str | None = None


class CustomerIdentityVerifier(Protocol):
    def __call__(self, integration: Integration, proof: str) -> VerifiedCustomer | None:
        """Verify the proof for this installation and return the authenticated account."""

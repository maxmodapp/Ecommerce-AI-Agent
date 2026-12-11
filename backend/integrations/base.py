from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from backend.schemas.catalog import CatalogProduct, OfferReference, VariantAvailability
from backend.schemas.policies import PolicyDocument


class CatalogError(Exception):
    """The source does not provide a complete or valid catalog response."""


class PolicySourceError(Exception):
    """The policy source could not be read or synchronized."""


class PolicyAdapter(Protocol):
    def fetch_policies(self) -> list[PolicyDocument]:
        """Return the source's current policy documents."""


class CatalogAdapter(Protocol):
    def fetch_catalog(self) -> list[CatalogProduct]:
        """Return a complete snapshot of public products or raise CatalogError."""


@runtime_checkable
class AvailabilityAdapter(Protocol):
    def fetch_availability(
        self, offers: Sequence[OfferReference],
    ) -> Mapping[str, VariantAvailability]:
        """Return only offers verified against the source."""

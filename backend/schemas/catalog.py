from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue


class ProductCard(BaseModel):
    id: UUID
    name: str
    description: str | None
    product_url: str | None
    images: list[str]


class CatalogVariant(BaseModel):
    model_config = ConfigDict(extra="forbid")

    external_variant_id: str = Field(min_length=1)
    sku: str | None = None
    attributes: dict[str, JsonValue] = Field(default_factory=dict)
    image_url: str | None = None
    price: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False)
    stock: int | None = Field(default=None, ge=0)
    stock_managed: bool | None = None
    available: bool | None = None


class CatalogProduct(BaseModel):
    model_config = ConfigDict(extra="forbid")

    external_product_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str | None = None
    brand: str | None = None
    categories: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    attributes: dict[str, JsonValue] = Field(default_factory=dict)
    images: list[str] = Field(default_factory=list)
    product_url: str | None = None
    external_updated_at: AwareDatetime | None = None
    variants: list[CatalogVariant] = Field(default_factory=list)


@dataclass(frozen=True)
class VariantAvailability:
    price: Decimal | None
    currency: str | None
    available: bool | None
    stock: int | None = None


class AvailabilityUnavailable(Exception):
    """La integración no pudo verificar las variantes solicitadas."""


AvailabilityLookup = Callable[[UUID, UUID, list[str]], Mapping[str, VariantAvailability]]


@dataclass(frozen=True)
class OfferReference:
    external_product_id: str
    external_variant_id: str
    product_url: str | None

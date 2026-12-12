from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Any, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from sqlalchemy import Connection, and_, case, func, select
from sqlalchemy.engine import RowMapping

from backend.core.config import EmbeddingSpec
from backend.database.index_repository import current_document_chunk, current_product_embedding
from backend.database.models import (
    Document,
    DocumentChunk,
    Product,
    ProductEmbedding,
    ProductVariant,
    Store,
)
from backend.schemas.catalog import ProductCard


FilterText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Price = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]


class ProductFilters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    category: FilterText | None = None
    brand: FilterText | None = None
    size: FilterText | None = None
    color: FilterText | None = None
    min_price: Price | None = None
    max_price: Price | None = None
    in_stock: bool = False

    @model_validator(mode="after")
    def check_price_range(self) -> Self:
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError("El precio mínimo debe ser menor o igual al máximo.")
        return self


class VariantMatch(BaseModel):
    id: UUID
    external_variant_id: str
    sku: str | None
    attributes: dict[str, Any]
    image_url: str | None
    price: Decimal | None
    stock: int | None
    available: bool | None


class ProductDetails(BaseModel):
    id: UUID
    integration_id: UUID
    external_product_id: str
    name: str
    description: str | None
    brand: str | None
    categories: list[str]
    tags: list[str]
    attributes: dict[str, Any]
    product_url: str | None
    images: list[str]
    currency: str
    variants: list[VariantMatch] = Field(default_factory=list)


class ProductMatch(ProductDetails):
    distance: float


@dataclass(frozen=True)
class VariantOrigin:
    integration_id: UUID
    external_variant_id: str
    currency: str
    product: ProductCard


class DocumentMatch(BaseModel):
    id: UUID
    document_id: UUID
    chunk_index: int
    content: str
    title: str
    source_url: str | None
    distance: float


_PRODUCT_COLUMNS = (
    Product.id,
    Product.integration_id,
    Product.external_product_id,
    Product.name,
    Product.description,
    Product.brand,
    Product.categories,
    Product.tags,
    Product.attributes,
    Product.product_url,
    Product.images,
    Store.currency,
    ProductVariant.id.label("variant_id"),
    ProductVariant.external_variant_id,
    ProductVariant.sku,
    ProductVariant.attributes.label("variant_attributes"),
    ProductVariant.image_url,
    ProductVariant.price,
    ProductVariant.stock,
    ProductVariant.available,
)


def _products_with_variants(rows: Iterable[RowMapping]) -> list[dict[str, Any]]:
    products: dict[UUID, dict[str, Any]] = {}
    for row in rows:
        product_id = row["id"]
        if product_id not in products:
            products[product_id] = {**row, "variants": []}
        if row["variant_id"] is not None:
            products[product_id]["variants"].append(
                VariantMatch(
                    id=row["variant_id"],
                    external_variant_id=row["external_variant_id"],
                    sku=row["sku"],
                    attributes=row["variant_attributes"],
                    image_url=row["image_url"],
                    price=row["price"],
                    stock=row["stock"],
                    available=row["available"],
                )
            )
    return list(products.values())


def find_product_details(
    connection: Connection, *, store_id: UUID, product_id: UUID
) -> ProductDetails | None:
    statement = (
        select(*_PRODUCT_COLUMNS)
        .select_from(Product)
        .join(Store, Store.id == Product.store_id)
        .outerjoin(ProductVariant, ProductVariant.product_id == Product.id)
        .where(
            Product.id == product_id,
            Product.store_id == store_id,
            Product.active.is_(True),
            Store.active.is_(True),
        )
        .order_by(ProductVariant.sku, ProductVariant.id)
    )
    products = _products_with_variants(connection.execute(statement).mappings())
    return ProductDetails.model_validate(products[0]) if products else None


def find_variant_origins(
    connection: Connection, *, store_id: UUID, variant_ids: Sequence[UUID]
) -> dict[UUID, VariantOrigin]:
    statement = (
        select(
            ProductVariant.id.label("variant_id"),
            Product.integration_id,
            ProductVariant.external_variant_id,
            Store.currency,
            Product.id,
            Product.name,
            Product.description,
            Product.product_url,
            Product.images,
        )
        .join(Product, Product.id == ProductVariant.product_id)
        .join(Store, Store.id == Product.store_id)
        .where(
            ProductVariant.id.in_(variant_ids),
            Product.store_id == store_id,
            Product.active.is_(True),
            Store.active.is_(True),
        )
    )
    return {
        row["variant_id"]: VariantOrigin(
            row["integration_id"], row["external_variant_id"], row["currency"], ProductCard.model_validate(row)
        )
        for row in connection.execute(statement).mappings()
    }


def _variant_filters(filters: ProductFilters):
    conditions = []
    if filters.size is not None:
        conditions.append(
            func.lower(ProductVariant.attributes["talle"].as_string())
            == func.lower(filters.size)
        )
    if filters.color is not None:
        conditions.append(
            func.lower(ProductVariant.attributes["color"].as_string())
            == func.lower(filters.color)
        )
    if filters.min_price is not None:
        conditions.append(ProductVariant.price >= filters.min_price)
    if filters.max_price is not None:
        conditions.append(ProductVariant.price <= filters.max_price)
    if filters.in_stock:
        conditions.extend(
            (ProductVariant.stock > 0, ProductVariant.available.is_not(False))
        )
    return conditions


def find_products(
    connection: Connection,
    *,
    store_id: UUID,
    vector: list[float],
    spec: EmbeddingSpec,
    filters: ProductFilters,
    limit: int,
    max_distance: float | None,
) -> list[ProductMatch]:
    matching_embedding = and_(*current_product_embedding(spec))
    # Protect the distance expression even if a filter is evaluated before the join.
    distance = case((matching_embedding, ProductEmbedding.embedding.cosine_distance(vector))).label("distance")
    variant_filters = _variant_filters(filters)
    variant_join = and_(ProductVariant.product_id == Product.id, *variant_filters)
    candidates = (
        select(Product.id, distance)
        .select_from(Product)
        .join(ProductEmbedding, matching_embedding)
        .join(Store, Store.id == Product.store_id)
        .where(
            Product.store_id == store_id,
            Store.active.is_(True),
            Product.active.is_(True),
        )
    )
    if filters.brand is not None:
        candidates = candidates.where(
            func.lower(Product.brand) == func.lower(filters.brand)
        )
    if filters.category is not None:
        category = func.unnest(Product.categories).column_valued("category")
        candidates = candidates.where(
            select(1)
            .where(func.lower(category) == func.lower(filters.category))
            .exists()
        )
    if variant_filters:
        candidates = candidates.where(
            select(ProductVariant.id).where(variant_join).exists()
        )
    if max_distance is not None:
        candidates = candidates.where(distance <= max_distance)

    # El límite se aplica a productos antes de agregar las variantes a la respuesta.
    ranked = candidates.order_by(distance, Product.id).limit(limit).subquery()
    statement = (
        select(*_PRODUCT_COLUMNS, ranked.c.distance)
        .select_from(ranked)
        .join(Product, Product.id == ranked.c.id)
        .join(Store, Store.id == Product.store_id)
        .outerjoin(ProductVariant, variant_join)
        .order_by(ranked.c.distance, Product.id, ProductVariant.sku, ProductVariant.id)
    )
    products = _products_with_variants(connection.execute(statement).mappings())
    return [ProductMatch.model_validate(product) for product in products]


def find_documents(
    connection: Connection,
    *,
    store_id: UUID,
    vector: list[float],
    spec: EmbeddingSpec,
    limit: int,
    max_distance: float | None,
) -> list[DocumentMatch]:
    matching_chunk = current_document_chunk(spec)
    distance = case((and_(*matching_chunk), DocumentChunk.embedding.cosine_distance(vector))).label("distance")
    statement = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            Document.title,
            Document.source_url,
            distance,
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .join(Store, Store.id == Document.store_id)
        .where(
            Document.store_id == store_id,
            Store.active.is_(True),
            Document.active.is_(True),
            *matching_chunk,
        )
    )
    if max_distance is not None:
        statement = statement.where(distance <= max_distance)
    rows = connection.execute(
        statement.order_by(distance, DocumentChunk.id).limit(limit)
    ).mappings()
    return [DocumentMatch.model_validate(row) for row in rows]

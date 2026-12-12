from collections import defaultdict
from typing import Annotated, Any
from uuid import UUID

from langchain.tools import ToolRuntime, tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.exc import SQLAlchemyError

from backend.database.search import (
    FilterText,
    Price,
    ProductDetails,
    ProductFilters,
    VariantOrigin,
    find_product_details,
    find_variant_origins,
)
from backend.rag.search import search_products as retrieve_products
from backend.schemas.catalog import ProductCard
from backend.embeddings.base import EmbeddingError
from backend.tools import AvailabilityUnavailable, ToolContext, VariantAvailability


class CatalogFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: FilterText | None = None
    brand: FilterText | None = None
    size: FilterText | None = None
    color: FilterText | None = None


def _product_data(product: ProductDetails) -> dict[str, Any]:
    return product.model_dump(
        mode="json",
        exclude={
            "integration_id": True,
            "distance": True,
            "variants": {
                "__all__": {"external_variant_id", "price", "stock", "available"}
            },
        },
    )


@tool
def search_products(
    query: FilterText,
    runtime: ToolRuntime[Any],
    filters: CatalogFilters | None = None,
) -> dict[str, Any]:
    """Encuentra productos por nombre, descripción, características o usos.

    Pasá en query qué busca el cliente. Usá filters para requisitos exactos de categoría,
    marca, talle o color. Devuelve fichas con imágenes e IDs de variantes.
    Para confirmar precio y stock actuales, consultá las variantes con get_product_availability.
    """
    context: ToolContext = runtime.context
    try:
        products = retrieve_products(
            context.engine,
            context.embedder,
            store_id=context.store_id,
            query=query,
            filters=ProductFilters(**filters.model_dump()) if filters else None,
        )
    except (EmbeddingError, SQLAlchemyError):
        return {"status": "error", "products": []}

    return {
        "status": "ok",
        "products": [_product_data(product) for product in products],
    }


@tool
def get_product_details(product_id: UUID, runtime: ToolRuntime[Any]) -> dict[str, Any]:
    """Devuelve la ficha, la galería de imágenes y las variantes de un producto identificado.

    Usá el campo id de un producto devuelto por search_products. Para consultar precio
    o stock actual, usá los IDs de variantes con get_product_availability.
    """
    context: ToolContext = runtime.context
    try:
        with context.engine.connect() as connection:
            product = find_product_details(
                connection, store_id=context.store_id, product_id=product_id
            )
    except SQLAlchemyError:
        return {"status": "error", "product": None}

    if product is None:
        return {"status": "not_found", "product": None}
    return {"status": "ok", "product": _product_data(product)}


def _matches_filters(
    quote: VariantAvailability, currency: str, filters: ProductFilters
) -> bool | None:
    checks: list[bool | None] = []
    if filters.min_price is not None or filters.max_price is not None:
        if quote.price is None or quote.currency != currency:
            checks.append(None)
        else:
            if filters.min_price is not None:
                checks.append(quote.price >= filters.min_price)
            if filters.max_price is not None:
                checks.append(quote.price <= filters.max_price)
    if filters.in_stock:
        if quote.stock is None:
            checks.append(quote.available)
        else:
            checks.append(quote.stock > 0 and quote.available is not False)

    if False in checks:
        return False
    return None if None in checks else True


@tool(response_format="content_and_artifact")
def get_product_availability(
    runtime: ToolRuntime[Any],
    variant_ids: Annotated[list[UUID] | None, Field(min_length=1, max_length=25)] = None,
    product_id: UUID | None = None,
    min_price: Price | None = None,
    max_price: Price | None = None,
    in_stock: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verifica precio y disponibilidad actuales en la API de la tienda.

    Para consultar todos los talles, colores o variantes de un mismo producto, pasá
    su product_id. Para consultar opciones específicas, pasá variant_ids (hasta 25).
    Elegí uno de esos campos. Usá IDs internos del catálogo o de las tarjetas del historial.
    Incluí los requisitos de precio o stock del cliente para comprobarlos con datos vigentes.
    Solo presentá como opción válida una variante verificada que cumpla los requisitos.
    """
    context: ToolContext = runtime.context
    if (product_id is None) == (variant_ids is None):
        return {"status": "invalid_target", "variants": []}, []
    lookup = context.availability_lookup
    if lookup is None:
        return {
            "status": "unavailable",
            "reason": "provider_not_configured",
            "variants": [],
        }, []

    try:
        filters = ProductFilters(
            min_price=min_price, max_price=max_price, in_stock=in_stock
        )
    except ValidationError:
        return {"status": "invalid_filters", "variants": []}, []

    product = None
    attributes = {}
    try:
        with context.engine.connect() as connection:
            if product_id is not None:
                product = find_product_details(connection, store_id=context.store_id, product_id=product_id)
                if product is None:
                    return {"status": "not_found", "variants": []}, []
                card = ProductCard.model_validate(product, from_attributes=True)
                attributes = {variant.id: variant.attributes for variant in product.variants}
                requested_ids = list(attributes)
                origins = {
                    variant.id: VariantOrigin(product.integration_id, variant.external_variant_id, product.currency, card)
                    for variant in product.variants
                }
            else:
                requested_ids = list(dict.fromkeys(variant_ids or []))
                origins = find_variant_origins(
                    connection, store_id=context.store_id, variant_ids=requested_ids
                )
    except SQLAlchemyError:
        return {"status": "error", "variants": []}, []

    by_integration: dict[UUID, list[str]] = defaultdict(list)
    for origin in origins.values():
        by_integration[origin.integration_id].append(origin.external_variant_id)

    quotes = {}
    for integration_id, external_ids in by_integration.items():
        try:
            quotes[integration_id] = lookup(
                context.store_id, integration_id, external_ids
            )
        except (AvailabilityUnavailable, TimeoutError, ConnectionError):
            quotes[integration_id] = {}

    variants = []
    for variant_id in requested_ids:
        result: dict[str, Any] = {"variant_id": str(variant_id), "status": "not_found"}
        if variant_id in attributes:
            result["attributes"] = attributes[variant_id]
        if variant_id in origins:
            origin = origins[variant_id]
            if product is None:
                result["product_id"] = str(origin.product.id)
            quote = quotes[origin.integration_id].get(origin.external_variant_id)
            if quote is None:
                result["status"] = "unverified"
            else:
                result.update(
                    status="verified",
                    price=str(quote.price) if quote.price is not None else None,
                    currency=quote.currency,
                    available=quote.available,
                    stock=quote.stock,
                    matches_filters=_matches_filters(quote, origin.currency, filters),
                )
        variants.append(result)

    verified = any(variant["status"] == "verified" for variant in variants)
    response: dict[str, Any] = {
        "status": "unavailable" if origins and not verified else "ok",
        "variants": variants,
    }
    if product is not None:
        response["product"] = {"id": str(product.id), "name": product.name}
    cards = {origin.product.id: origin.product for origin in origins.values()}
    if product is not None:
        cards[card.id] = card
    return response, [card.model_dump(mode="json") for card in cards.values()]

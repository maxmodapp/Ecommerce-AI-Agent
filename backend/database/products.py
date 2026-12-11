from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import Connection, delete, insert, select, update
from sqlalchemy.engine import RowMapping

from backend.database.index_repository import PRODUCT_TEXT_FIELDS
from backend.database.models import Product, ProductVariant
from backend.schemas.catalog import CatalogProduct, CatalogVariant, OfferReference


@dataclass(frozen=True)
class CatalogChanges:
    created: int
    updated: int
    deactivated: int


def _sync_variants(
    connection: Connection, product_id: UUID, variants: Sequence[CatalogVariant], existing: dict[str, RowMapping],
) -> bool:
    changed = False
    remaining = dict(existing)
    for variant in variants:
        values = variant.model_dump()
        old = remaining.pop(variant.external_variant_id, None)
        if old is None:
            connection.execute(insert(ProductVariant).values(product_id=product_id, **values))
            changed = True
        elif any(old[key] != value for key, value in values.items()):
            connection.execute(update(ProductVariant).where(ProductVariant.id == old["id"]).values(**values))
            changed = True
    if remaining:
        connection.execute(delete(ProductVariant).where(
            ProductVariant.product_id == product_id,
            ProductVariant.external_variant_id.in_(tuple(remaining)),
        ))
    return changed or bool(remaining)


def save_catalog_snapshot(
    connection: Connection, *, store_id: UUID, integration_id: UUID, catalog: Sequence[CatalogProduct],
) -> CatalogChanges:
    scope = (Product.store_id == store_id, Product.integration_id == integration_id)
    table = Product.__table__
    variant_table = ProductVariant.__table__
    columns = (table.c.id, table.c.active, *(column for column in table.c if column.name in CatalogProduct.model_fields))
    old_products = {
        row["external_product_id"]: row
        for row in connection.execute(select(*columns).where(*scope)).mappings()
    }
    old_variants: dict[UUID, dict[str, RowMapping]] = defaultdict(dict)
    for row in connection.execute(
        select(variant_table).join(table, Product.id == ProductVariant.product_id).where(*scope)
    ).mappings():
        old_variants[row["product_id"]][row["external_variant_id"]] = row

    created = updated = 0
    for product in catalog:
        values = product.model_dump(exclude={"variants"})
        values["active"] = True
        old = old_products.pop(product.external_product_id, None)
        changed = False
        if old is None:
            product_id = connection.execute(insert(Product).values(
                store_id=store_id, integration_id=integration_id, **values,
            ).returning(Product.id)).scalar_one()
            created += 1
        else:
            product_id = old["id"]
            changed = any(old[key] != value for key, value in values.items())
            if changed:
                if any(old[field] != values[field] for field in PRODUCT_TEXT_FIELDS):
                    values.update(embedding=None, indexed_text=None, content_hash=None,
                                  embedding_model=None, embedding_model_revision=None)
                connection.execute(update(Product).where(Product.id == product_id).values(**values))

        variants_changed = _sync_variants(connection, product_id, product.variants, old_variants[product_id])
        if old is not None and (changed or variants_changed):
            updated += 1

    missing = [row["id"] for row in old_products.values() if row["active"]]
    if missing:
        connection.execute(update(Product).where(*scope, Product.id.in_(missing)).values(active=False))
    return CatalogChanges(created, updated, len(missing))


def find_offer_references(
    connection: Connection, *, store_id: UUID, integration_id: UUID, external_ids: Sequence[str],
) -> list[OfferReference]:
    rows = connection.execute(
        select(Product.external_product_id, ProductVariant.external_variant_id, Product.product_url)
        .join(Product, Product.id == ProductVariant.product_id)
        .where(Product.store_id == store_id, Product.integration_id == integration_id, Product.active.is_(True),
               ProductVariant.external_variant_id.in_(external_ids))
    )
    return [OfferReference(*row) for row in rows]

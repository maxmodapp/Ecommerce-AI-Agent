from copy import deepcopy
from decimal import Decimal
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete, select, update

from backend.core.config import Settings
from backend.database.connection import create_database_engine
from backend.database.integrations import configure_catalog_source
from backend.database.models import Integration, Product, ProductEmbedding, ProductVariant, Store, SyncJob
from backend.integrations.base import CatalogError
from backend.integrations.dulcemartina.__main__ import DEFAULT_AGENT_CONFIG
from backend.integrations.registry import catalog_adapter
from backend.schemas.catalog import OfferReference
from backend.services.catalog_sync import sync_catalog
from backend.tests.test_rag import FakeEmbedder


CONFIG = {"base_url": "http://internal.example", "public_url": "https://store.example"}


@pytest.fixture
def catalog_source():
    summary = [{"id": "10", "slug": "remera", "update_at": "2026-11-30T09:00:00Z"}]
    detail = {
        "id": "10", "nombre": "Remera", "slug": "remera", "descripcion": "Algodón", "precio": 1500,
        "genero": "AMBOS", "categoria": {"nombre": "Ropa"}, "subcategoria": {"nombre": "Remeras"},
        "variantes": [{
            "nombre_color": "Negro", "imagenes": [{"url": "/public/remera.jpg"}],
            "talles": [{"id": "200", "talle": "M", "stock": 3}, {"id": "201", "talle": "L", "stock": 0}],
        }],
    }
    requested = []

    def handle(request):
        assert request.method == "GET"
        assert request.url.host == "internal.example"
        requested.append(request.url.path)
        if request.url.path == "/api/products":
            return httpx.Response(200, json={"productos": summary})
        if request.url.path == "/api/products/remera":
            return httpx.Response(200, json={"producto": detail})
        return httpx.Response(404, json={"error": "Producto no encontrado"})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        yield http, summary, detail, requested


def test_dulcemartina_uses_the_published_details_and_rechecks_stock(catalog_source):
    http, _, detail, requested = catalog_source
    adapter = catalog_adapter("dulcemartina", CONFIG, http)
    product, = adapter.fetch_catalog()
    assert requested == ["/api/products", "/api/products/remera"]
    assert product.external_product_id == "10"
    assert product.product_url == "https://store.example/producto/remera"
    assert product.images == ["https://store.example/public/remera.jpg"]
    assert product.categories == ["Ropa", "Remeras"]
    assert [(v.external_variant_id, v.attributes, v.available) for v in product.variants] == [
        ("200", {"color": "Negro", "talle": "M"}, True), ("201", {"color": "Negro", "talle": "L"}, False),
    ]

    detail["precio"] = 2000
    detail["variantes"][0]["talles"][0]["stock"] = 0
    quotes = adapter.fetch_availability([OfferReference("10", "200", product.product_url)])
    assert requested[-1] == "/api/products/remera"
    assert quotes["200"].price == Decimal(2000)
    assert quotes["200"].stock == 0 and quotes["200"].available is False


@pytest.fixture
def installed_source():
    engine = create_database_engine(Settings())
    with engine.begin() as connection:
        integration_id = configure_catalog_source(
            connection, store_public_id=f"test-catalog-{uuid4()}", name="Prueba", platform="dulcemartina",
            currency="ARS", **CONFIG,
        )
        store_id = connection.scalar(select(Integration.store_id).where(Integration.id == integration_id))
    try:
        yield engine, integration_id
    finally:
        with engine.begin() as connection:
            connection.execute(delete(SyncJob).where(SyncJob.integration_id == integration_id))
            connection.execute(delete(Product).where(Product.integration_id == integration_id))
            connection.execute(delete(Integration).where(Integration.id == integration_id))
            connection.execute(delete(Store).where(Store.id == store_id))
        engine.dispose()


@pytest.mark.integration
def test_installation_fills_missing_profile_and_preserves_store_preferences(installed_source):
    engine, integration_id = installed_source
    with engine.begin() as connection:
        store_id = connection.scalar(select(Integration.store_id).where(Integration.id == integration_id))
        public_id = connection.scalar(select(Store.public_id).where(Store.id == store_id))
        connection.execute(update(Store).where(Store.id == store_id).values(agent_config={"response_style": "Breve"}))
        args = {
            "store_public_id": public_id, "name": "Prueba", "platform": "dulcemartina",
            "currency": "ARS", "default_agent_config": DEFAULT_AGENT_CONFIG, **CONFIG,
        }

        assert configure_catalog_source(connection, **args, default_embedding_profile="cloudflare-bge-m3") == integration_id
        assert connection.scalar(select(Store.embedding_profile).where(Store.id == store_id)) == "e5-local"
        profile = connection.scalar(select(Store.agent_config).where(Store.id == store_id))
        assert profile == {**DEFAULT_AGENT_CONFIG, "response_style": "Breve"}

        profile["store_description"] = ""
        connection.execute(update(Store).where(Store.id == store_id).values(agent_config=profile))
        assert configure_catalog_source(connection, **args) == integration_id
        assert connection.scalar(select(Store.agent_config).where(Store.id == store_id)) == profile


@pytest.mark.integration
def test_sync_preserves_ids_reindexes_text_and_reconciles_only_a_complete_snapshot(installed_source, catalog_source):
    engine, integration_id = installed_source
    http, summary, detail, _ = catalog_source
    embedder = FakeEmbedder()

    def run():
        return sync_catalog(engine, lambda _profile: embedder, http, integration_id=integration_id)

    def stored_ids():
        with engine.connect() as connection:
            product = connection.execute(
                select(Product.id, Product.active, ProductEmbedding.content_hash)
                .outerjoin(ProductEmbedding, ProductEmbedding.product_id == Product.id)
                .where(Product.integration_id == integration_id)
            ).one()
            variants = connection.execute(select(ProductVariant.id, ProductVariant.stock).where(
                ProductVariant.product_id == product.id,
            ).order_by(ProductVariant.external_variant_id)).all()
        return product, variants

    first = run()
    assert first.changes.created == first.index.indexed == 1
    original_product, original_variants = stored_ids()
    second = run()
    assert second.changes.updated == second.index.indexed == 0
    assert stored_ids() == (original_product, original_variants)

    detail["variantes"][0]["talles"][0]["stock"] = 7
    stock_change = run()
    saved_product, saved_variants = stored_ids()
    assert stock_change.changes.updated == 1 and stock_change.index.indexed == 0
    assert saved_product.content_hash == original_product.content_hash
    assert saved_variants[0].id == original_variants[0].id and saved_variants[0].stock == 7

    detail["descripcion"] = "Dry fit"
    text_change = run()
    assert text_change.index.indexed == 1
    assert stored_ids()[0].content_hash != original_product.content_hash

    summary[:] = [{**deepcopy(summary[0]), "slug": "faltante"}]
    with pytest.raises(CatalogError, match="HTTP 404"):
        run()
    assert stored_ids()[0].active
    with engine.connect() as connection:
        assert connection.scalar(select(SyncJob.status).where(
            SyncJob.integration_id == integration_id,
        ).order_by(SyncJob.created_at.desc()).limit(1)) == "failed"

    summary.clear()
    assert run().changes.deactivated == 1
    assert not stored_ids()[0].active

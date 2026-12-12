import re
from contextlib import contextmanager
from uuid import uuid4

import pytest
from backend.services.indexing import (
    activate_embedding_profile,
    document_chunks,
    index_documents,
    index_products,
    product_search_text,
)
from backend.rag.search import search_documents, search_products
from backend.database.search import (
    ProductFilters,
    find_product_details,
    find_variant_origins,
)
from sqlalchemy import Connection, insert, select, update

from backend.core.config import EMBEDDING_DIMENSION, EmbeddingSpec, Settings
from backend.embeddings.base import EmbeddingError
from backend.embeddings.cloudflare import BGE_M3_SPEC
from backend.database.connection import create_database_engine
from backend.database.models import (
    Document,
    DocumentChunk,
    Integration,
    Product,
    ProductEmbedding,
    ProductVariant,
    Store,
)


class FakeEmbedder:
    spec = EmbeddingSpec("test-model", "test-revision")
    passage_token_limit = 12

    def embed_query(self, text):
        vector = [0.0] * EMBEDDING_DIMENSION
        vector[1 if "algodón" in text.lower() else 0] = 1.0
        return vector

    def embed_passages(self, texts):
        return [self.embed_query(text) for text in texts]

    def token_offsets(self, text):
        return [match.span() for match in re.finditer(r"\S+", text)]


class TestConnections:
    __test__ = False

    def __init__(self, connection: Connection):
        self.connection = connection

    @contextmanager
    def connect(self):
        yield self.connection

    @contextmanager
    def begin(self):
        with self.connection.begin_nested():
            yield self.connection


@pytest.fixture
def connection():
    engine = create_database_engine(Settings())
    try:
        with engine.connect() as connection:
            transaction = connection.begin()
            try:
                yield connection
            finally:
                transaction.rollback()
    finally:
        engine.dispose()


def _store(connection, name):
    return connection.scalar(
        insert(Store)
        .values(public_id=str(uuid4()), name=name, currency="ARS", language="es")
        .returning(Store.id)
    )


def _integration(connection, store_id):
    return connection.scalar(
        insert(Integration)
        .values(store_id=store_id, platform="demo")
        .returning(Integration.id)
    )


def _product(connection, store_id, integration_id, name, category="abrigos"):
    return connection.scalar(
        insert(Product)
        .values(
            store_id=store_id,
            integration_id=integration_id,
            external_product_id=name,
            name=name,
            brand="Orilla",
            categories=[category],
        )
        .returning(Product.id)
    )


def _variant(connection, product_id, size, color, stock):
    sku = f"{size}-{color}"
    connection.execute(
        insert(ProductVariant).values(
            product_id=product_id,
            external_variant_id=sku,
            sku=sku,
            attributes={"talle": size, "color": color},
            price=18000,
            stock=stock,
            available=stock > 0,
        )
    )


def test_product_search_text_keeps_meaningful_fields_and_skips_empty_values():
    text = product_search_text(
        {
            "name": " Piloto   plegable ",
            "brand": "Orilla",
            "categories": ["abrigos"],
            "tags": ["lluvia", "LLUVIA", "viaje"],
            "description": " ",
            "attributes": {
                "capucha": True,
                "forro": None,
                "material": "poliamida",
                "otros": [],
            },
        }
    )

    assert (
        text
        == "Piloto plegable. Orilla. abrigos. lluvia, viaje. capucha: sí. material: poliamida"
    )


def test_document_chunking_covers_text_and_respects_model_budget():
    embedder = FakeEmbedder()
    content = " ".join(f"palabra{i}" for i in range(35))
    chunks = document_chunks(content, embedder)

    assert len(chunks) > 1
    assert all(len(chunk.split()) <= embedder.passage_token_limit for chunk in chunks)
    assert {word for chunk in chunks for word in chunk.split()} == set(content.split())
    assert chunks[0].split()[-3:] == chunks[1].split()[:3]


@pytest.mark.integration
def test_product_rag_indexes_incrementally_and_filters_one_variant(connection):
    engine = TestConnections(connection)
    embedder = FakeEmbedder()
    store_a = _store(connection, "Tienda A")
    store_b = _store(connection, "Tienda B")
    integration_a = _integration(connection, store_a)
    integration_b = _integration(connection, store_b)
    rain = _product(connection, store_a, integration_a, "Piloto para lluvia")
    cotton = _product(
        connection, store_a, integration_a, "Remera de algodón", "remeras"
    )
    remote = _product(connection, store_b, integration_b, "Otro piloto para lluvia")
    connection.execute(
        update(Product)
        .where(Product.id == rain)
        .values(images=["https://example.com/piloto.jpg"])
    )
    _variant(connection, rain, "S", "Azul", 8)
    _variant(connection, rain, "M", "Azul", 0)
    _variant(connection, rain, "M", "Amarillo", 4)
    _variant(connection, cotton, "M", "Azul", 6)
    _variant(connection, remote, "M", "Azul", 8)

    connection.execute(
        update(ProductVariant)
        .where(ProductVariant.product_id == rain)
        .values(
            image_url="https://example.com/variante.jpg",
        )
    )
    detail = find_product_details(connection, store_id=store_a, product_id=rain)
    assert detail is not None and detail.images == ["https://example.com/piloto.jpg"]
    assert all(
        variant.image_url == "https://example.com/variante.jpg"
        for variant in detail.variants
    )
    assert find_product_details(connection, store_id=store_b, product_id=rain) is None
    variant = detail.variants[0]
    remote_variant = connection.scalar(
        select(ProductVariant.id).where(ProductVariant.product_id == remote)
    )
    origins = find_variant_origins(
        connection, store_id=store_a, variant_ids=[variant.id, remote_variant]
    )
    assert list(origins) == [variant.id]
    origin = origins[variant.id]
    assert (origin.integration_id, origin.external_variant_id, origin.currency) == (
        integration_a, variant.external_variant_id, "ARS",
    )
    assert origin.product.id == rain

    assert index_products(engine, embedder, store_id=store_a).indexed == 2
    assert index_products(engine, embedder, store_id=store_a).unchanged == 2
    assert index_products(engine, embedder, store_id=store_b).indexed == 1
    assert connection.scalar(
        select(ProductEmbedding.indexed_text).where(ProductEmbedding.product_id == rain)
    ).startswith("passage: ")

    initial = search_products(
        engine, embedder, store_id=store_a, query="lluvia", limit=1
    )
    assert [result.id for result in initial] == [rain]
    assert initial[0].images == detail.images
    assert len(initial[0].variants) == 3

    matching_variant = ProductFilters(
        size="m", color="azul", max_price=18000, in_stock=True
    )
    filtered = search_products(
        engine,
        embedder,
        store_id=store_a,
        query="lluvia",
        limit=1,
        filters=matching_variant,
    )
    assert [result.id for result in filtered] == [cotton]
    assert [variant.sku for variant in filtered[0].variants] == ["M-Azul"]
    assert (
        search_products(
            engine,
            embedder,
            store_id=store_a,
            query="lluvia",
            filters=matching_variant,
            max_distance=0.1,
        )
        == []
    )
    assert [
        result.id
        for result in search_products(
            engine,
            embedder,
            store_id=store_a,
            query="lluvia",
            filters=ProductFilters(category="REMERAS", brand="orilla"),
        )
    ] == [cotton]

    connection.execute(
        update(Product)
        .where(Product.id == rain)
        .values(description="Descripción actualizada")
    )
    stats = index_products(engine, embedder, store_id=store_a)
    assert (stats.indexed, stats.unchanged) == (1, 1)

    embedder.spec = EmbeddingSpec("test-model", "nueva-revision")
    assert search_products(engine, embedder, store_id=store_a, query="lluvia") == []


@pytest.mark.integration
def test_document_rag_uses_only_current_chunks_from_the_requested_store(connection):
    engine = TestConnections(connection)
    embedder = FakeEmbedder()
    store_a = _store(connection, "Tienda A")
    store_b = _store(connection, "Tienda B")
    original = connection.scalar(
        insert(Document)
        .values(
            store_id=store_a,
            title="Cambios",
            content="Los cambios se solicitan en quince días.",
            source_type="manual",
            source_url="https://example.com/cambios",
        )
        .returning(Document.id)
    )
    connection.execute(
        insert(Document).values(
            store_id=store_b,
            title="Otra tienda",
            content="Los cambios se solicitan en diez días.",
            source_type="manual",
        )
    )

    assert index_documents(engine, embedder, store_id=store_a).indexed == 1
    assert index_documents(engine, embedder, store_id=store_b).indexed == 1
    assert index_documents(engine, embedder, store_id=store_a).unchanged == 1
    matches = search_documents(
        engine, embedder, store_id=store_a, query="¿Cómo hago un cambio?"
    )
    assert [
        (match.document_id, match.title, match.chunk_index) for match in matches
    ] == [(original, "Cambios", 0)]
    assert matches[0].source_url == "https://example.com/cambios"
    assert "quince" in matches[0].content

    connection.execute(
        update(Document)
        .where(Document.id == original)
        .values(
            content="Los cambios se solicitan en veinte días.",
            version=2,
        )
    )
    assert search_documents(engine, embedder, store_id=store_a, query="cambios") == []
    assert index_documents(engine, embedder, store_id=store_a).indexed == 1
    matches = search_documents(engine, embedder, store_id=store_a, query="cambios")
    assert len(matches) == 1 and "veinte" in matches[0].content
    assert (
        len(
            list(
                connection.scalars(
                    select(DocumentChunk.id).where(
                        DocumentChunk.document_id == original
                    )
                )
            )
        )
        == 1
    )

    connection.execute(
        update(Document).where(Document.id == original).values(active=False)
    )
    assert search_documents(engine, embedder, store_id=store_a, query="cambios") == []


@pytest.mark.integration
def test_can_prepare_retry_and_activate_a_second_embedding_profile(connection):
    class AlternateEmbedder(FakeEmbedder):
        spec = BGE_M3_SPEC
        passage_token_limit = None
        token_offsets = None
        fail = True

        def embed_query(self, text):
            return [1.0] + [0.0] * (self.spec.dimensions - 1)

        def embed_passages(self, texts):
            if self.fail and any("plazo" in text for text in texts):
                raise EmbeddingError("Proveedor no disponible.")
            return super().embed_passages(texts)

    engine = TestConnections(connection)
    local = FakeEmbedder()
    local.spec = Settings().embedding_spec
    remote = AlternateEmbedder()
    store = _store(connection, "Tienda A")
    other = _store(connection, "Tienda B")
    product = _product(connection, store, _integration(connection, store), "Remera")
    _product(connection, other, _integration(connection, other), "Otra remera")
    document = connection.scalar(insert(Document).values(
        store_id=store, title="Cambios", content="El plazo de cambio es de quince días.", source_type="manual",
    ).returning(Document.id))
    index_products(engine, local, store_id=store)
    index_products(engine, local, store_id=other)
    index_documents(engine, local, store_id=store)

    assert index_products(engine, remote, store_id=store).indexed == 1
    with pytest.raises(EmbeddingError, match="Proveedor no disponible"):
        index_documents(engine, remote, store_id=store)
    with pytest.raises(EmbeddingError, match="0 productos y 1 documentos"):
        activate_embedding_profile(engine, remote, store_id=store, profile="cloudflare-bge-m3")
    assert connection.scalar(select(Store.embedding_profile).where(Store.id == store)) == "e5-local"
    assert [x.id for x in search_products(engine, local, store_id=store, query="remera", max_distance=1)] == [product]
    assert [x.document_id for x in search_documents(engine, local, store_id=store, query="cambio")] == [document]

    remote.fail = False
    assert index_products(engine, remote, store_id=store).unchanged == 1
    assert index_documents(engine, remote, store_id=store).indexed == 1
    activate_embedding_profile(engine, remote, store_id=store, profile="cloudflare-bge-m3")
    assert dict(connection.execute(select(Store.id, Store.embedding_profile).where(
        Store.id.in_((store, other)),
    )).all()) == {store: "cloudflare-bge-m3", other: "e5-local"}
    assert [x.id for x in search_products(engine, remote, store_id=store, query="remera", max_distance=1)] == [product]
    assert [x.document_id for x in search_documents(
        engine, remote, store_id=store, query="cambio", max_distance=1,
    )] == [document]
    assert search_products(engine, remote, store_id=other, query="remera") == []
    activate_embedding_profile(engine, local, store_id=store, profile="e5-local")
    assert [x.document_id for x in search_documents(
        engine, local, store_id=store, query="cambio", max_distance=1,
    )] == [document]

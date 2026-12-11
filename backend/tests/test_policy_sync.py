from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete, insert, select

from backend.core.config import Settings
from backend.database.connection import create_database_engine
from backend.database.models import Document, DocumentChunk, Integration, Store
from backend.integrations.base import PolicySourceError
from backend.integrations.dulcemartina import policies as dulcemartina_policies
from backend.integrations.registry import POLICY_ADAPTERS, policy_adapter
from backend.rag.search import search_documents
from backend.schemas.policies import PolicyDocument
from backend.services.indexing import document_chunks
from backend.services.policy_sync import sync_policies
from backend.tests.test_rag import FakeEmbedder


def test_dulcemartina_policy_adapter_reads_one_markdown_document(monkeypatch, tmp_path):
    content = "# Políticas de prueba\n\nContenido temporal para verificar la importación.\n"
    source = tmp_path / "politicas.md"
    source.write_text(content, encoding="utf-8")
    monkeypatch.setattr(dulcemartina_policies, "_POLICY_PATH", source)

    def unexpected_request(request):
        pytest.fail(f"El adaptador de archivo hizo un pedido HTTP a {request.url.path}")

    with httpx.Client(transport=httpx.MockTransport(unexpected_request)) as http:
        document, = policy_adapter("dulcemartina", {}, http).fetch_policies()
    assert document.external_document_id == "politicas-generales"
    assert document.title == "Políticas de DulceMartina"
    assert document.source_url is None
    assert document.content == content


def test_dulcemartina_policy_adapter_requires_local_policies(monkeypatch, tmp_path):
    monkeypatch.setattr(dulcemartina_policies, "_POLICY_PATH", tmp_path / "politicas.md")
    with httpx.Client() as http, pytest.raises(PolicySourceError, match="Falta politicas.md"):
        policy_adapter("dulcemartina", {}, http).fetch_policies()


@pytest.mark.integration
def test_policy_sync_reuses_chunks_and_keeps_published_content_if_generation_fails(monkeypatch):
    class Policies:
        content = " ".join(f"palabra{i}" for i in range(35))

        def fetch_policies(self):
            return [PolicyDocument(external_document_id="rules", title="Cambios", content=self.content)]

    class TrackingEmbedder(FakeEmbedder):
        def __init__(self):
            self.sent = []
            self.fail = False

        def embed_passages(self, texts):
            self.sent.extend(texts)
            if self.fail:
                raise RuntimeError("Embedding unavailable")
            return super().embed_passages(texts)

    adapter = Policies()
    embedder = TrackingEmbedder()
    monkeypatch.setitem(POLICY_ADAPTERS, "test-policy", lambda http, config: adapter)
    engine = create_database_engine(Settings())
    with engine.begin() as connection:
        store_id = connection.scalar(insert(Store).values(
            public_id=str(uuid4()), name="Policy import", currency="ARS", language="es",
        ).returning(Store.id))
        integration_id = connection.scalar(insert(Integration).values(
            store_id=store_id, platform="test-policy", status="active",
        ).returning(Integration.id))
        unrelated_id = connection.scalar(insert(Document).values(
            store_id=store_id, title="Envíos", content="Retiro gratuito", source_type="manual",
        ).returning(Document.id))

    def run():
        with httpx.Client() as http:
            return sync_policies(engine, lambda _profile: embedder, http, integration_id=integration_id)

    def stored():
        with engine.connect() as connection:
            document = connection.execute(select(
                Document.id, Document.version, Document.content,
            ).where(Document.integration_id == integration_id)).one()
            chunks = connection.scalars(select(DocumentChunk.content).where(
                DocumentChunk.document_id == document.id,
            ).order_by(DocumentChunk.chunk_index)).all()
        return document, chunks

    try:
        first = run()
        original, original_chunks = stored()
        assert first.indexed == 1 and first.generated == len(original_chunks) > 1
        assert first.reused == 0
        embedder.sent.clear()
        assert run().unchanged == 1 and embedder.sent == []

        adapter.content = adapter.content.replace("palabra0 ", "algodón ", 1)
        embedder.fail = True
        with pytest.raises(RuntimeError, match="Embedding unavailable"):
            run()
        assert stored() == (original, original_chunks)

        embedder.fail = False
        embedder.sent.clear()
        refreshed = run()
        document, chunks = stored()
        assert (refreshed.indexed, refreshed.generated, refreshed.reused) == (1, 1, len(original_chunks) - 1)
        assert document.id == original.id and document.version == 2
        assert chunks == document_chunks(adapter.content, embedder)
        assert embedder.sent == chunks[:1]
        assert chunks[1:] == original_chunks[1:]
        assert search_documents(engine, embedder, store_id=store_id, query="algodón")[0].content == chunks[0]
        with engine.connect() as connection:
            assert connection.scalars(select(DocumentChunk.id).where(
                DocumentChunk.document_id == unrelated_id,
            )).all() == []
    finally:
        with engine.begin() as connection:
            connection.execute(delete(Document).where(Document.store_id == store_id))
            connection.execute(delete(Integration).where(Integration.id == integration_id))
            connection.execute(delete(Store).where(Store.id == store_id))
        engine.dispose()

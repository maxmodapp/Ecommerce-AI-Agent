import json

import httpx
import pytest

from backend.embeddings.base import EmbeddingError
from backend.embeddings.cloudflare import BGE_M3_SPEC, CloudflareEmbedder


def test_cloudflare_embeds_a_batch_in_order_and_queries_through_the_same_model():
    inputs = []

    def respond(request):
        assert request.url.path.endswith("/ai/run/@cf/baai/bge-m3")
        assert request.headers["Authorization"] == "Bearer test"
        texts = json.loads(request.content)["text"]
        inputs.append(texts)
        vectors = [[float(index + 1)] * BGE_M3_SPEC.dimensions for index, _ in enumerate(texts)]
        return httpx.Response(200, json={"success": True, "result": {"data": vectors}})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        embedder = CloudflareEmbedder("a" * 32, "test", http)
        assert [vector[0] for vector in embedder.embed_passages(["Remera", "Devoluciones"])] == [1, 2]
        assert len(embedder.embed_query("¿Cómo hago un cambio?")) == 1024
    assert inputs == [["Remera", "Devoluciones"], ["¿Cómo hago un cambio?"]]


@pytest.mark.parametrize(("status", "payload", "message"), [
    (429, {}, "HTTP 429"),
    (200, {"success": True, "result": {"data": [[1.0, 2.0]]}}, "dimensiones"),
])
def test_cloudflare_rejects_rate_limits_and_incompatible_vectors(status, payload, message):
    transport = httpx.MockTransport(lambda _request: httpx.Response(status, json=payload))
    with httpx.Client(transport=transport) as http, pytest.raises(EmbeddingError, match=message):
        CloudflareEmbedder("a" * 32, "test", http).embed_query("Remera")

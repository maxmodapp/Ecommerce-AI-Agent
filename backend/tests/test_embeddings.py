from math import isfinite

import pytest
from backend.embeddings.e5 import E5Embedder
from backend.services.indexing import document_chunks

from backend.core.config import EMBEDDING_DIMENSION, Settings


@pytest.mark.embeddings
def test_e5_encodes_a_query_and_passage_on_cpu():
    embedder = E5Embedder(Settings().embedding_spec)
    query = embedder.embed_query("busco un vestido de algodón")
    passages = embedder.embed_passages(["vestido de algodón con bolsillos"])

    assert len(passages) == 1
    assert all(len(vector) == EMBEDDING_DIMENSION for vector in [query, *passages])
    assert all(isfinite(value) for vector in [query, *passages] for value in vector)


@pytest.mark.embeddings
def test_document_chunks_fit_the_e5_token_limit():
    embedder = E5Embedder(Settings().embedding_spec)
    content = "Las prendas pueden cambiarse en el local con el comprobante.\n\n" * 70
    chunks = document_chunks(content, embedder)

    assert len(chunks) > 1
    assert all(
        len(embedder.token_offsets(chunk)) <= embedder.passage_token_limit
        for chunk in chunks
    )

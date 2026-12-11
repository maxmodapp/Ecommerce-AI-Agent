from collections.abc import Sequence
from math import isfinite
from typing import Protocol

from backend.core.config import EMBEDDING_DIMENSION, EmbeddingSpec


class Embedder(Protocol):
    spec: EmbeddingSpec
    passage_token_limit: int

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def token_offsets(self, text: str) -> list[tuple[int, int]]: ...


def passage_input(text: str) -> str:
    return f"passage: {text}"


class E5Embedder:
    def __init__(self, spec: EmbeddingSpec):
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self._model = SentenceTransformer(
            spec.model, revision=spec.revision, device="cpu"
        )
        dimension = self._model.get_embedding_dimension()
        if dimension != EMBEDDING_DIMENSION:
            raise ValueError(
                f"El modelo genera {dimension} dimensiones. PostgreSQL espera {EMBEDDING_DIMENSION}."
            )

        self._tokenizer = self._model.tokenizer
        prefix_tokens = len(
            self._tokenizer(passage_input(""), add_special_tokens=True)["input_ids"]
        )
        max_tokens = self._model.max_seq_length
        if max_tokens is None or max_tokens <= prefix_tokens:
            raise ValueError("No se pudo determinar el límite de tokens del modelo.")
        self.passage_token_limit = max_tokens - prefix_tokens

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([passage_input(text) for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([f"query: {text}"])[0]

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        offsets = self._tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False,
        )["offset_mapping"]
        return [(start, end) for start, end in offsets if end > start]

    def _encode(self, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []

        vectors = self._model.encode(
            inputs, normalize_embeddings=True, show_progress_bar=False
        )
        if vectors.shape != (len(inputs), EMBEDDING_DIMENSION):
            raise ValueError(
                "El modelo devolvió una cantidad de vectores o dimensiones inesperada."
            )

        embeddings = vectors.tolist()
        if not all(all(map(isfinite, vector)) and any(vector) for vector in embeddings):
            raise ValueError(
                "El modelo devolvió un vector inválido para comparar por coseno."
            )
        return embeddings

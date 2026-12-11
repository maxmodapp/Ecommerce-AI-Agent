from collections.abc import Callable, Sequence
from math import isfinite
from typing import Protocol

from backend.core.config import EmbeddingSpec


class EmbeddingError(ValueError):
    pass


class Embedder(Protocol):
    spec: EmbeddingSpec
    passage_token_limit: int | None
    token_offsets: Callable[[str], list[tuple[int, int]]] | None

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def validate_vectors(vectors: list[list[float]], *, count: int, dimensions: int) -> None:
    if len(vectors) != count or any(len(vector) != dimensions for vector in vectors):
        raise EmbeddingError("El modelo devolvió una cantidad de vectores o dimensiones inesperada.")
    if not all(all(map(isfinite, vector)) and any(vector) for vector in vectors):
        raise EmbeddingError("El modelo devolvió un vector inválido para comparar por coseno.")

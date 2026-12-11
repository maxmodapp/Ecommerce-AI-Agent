from collections.abc import Sequence

from backend.core.config import EmbeddingSpec
from backend.embeddings.base import EmbeddingError, validate_vectors


class E5Embedder:
    def __init__(self, spec: EmbeddingSpec):
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self._model = SentenceTransformer(spec.model, revision=spec.revision, device="cpu")
        dimension = self._model.get_embedding_dimension()
        if dimension != spec.dimensions:
            raise EmbeddingError(
                f"El modelo genera {dimension} dimensiones. Se esperaban {spec.dimensions}."
            )

        self._tokenizer = self._model.tokenizer
        prefix_tokens = len(
            self._tokenizer(spec.passage_prefix, add_special_tokens=True)["input_ids"]
        )
        max_tokens = self._model.max_seq_length
        if max_tokens is None or max_tokens <= prefix_tokens:
            raise EmbeddingError("No se pudo determinar el límite de tokens del modelo.")
        self.passage_token_limit = max_tokens - prefix_tokens

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([self.spec.passage_prefix + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([f"query: {text}"])[0]

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        offsets = self._tokenizer(
            text, add_special_tokens=False, truncation=False,
            return_offsets_mapping=True, verbose=False,
        )["offset_mapping"]
        return [(start, end) for start, end in offsets if end > start]

    def _encode(self, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []
        vectors = self._model.encode(inputs, normalize_embeddings=True, show_progress_bar=False).tolist()
        validate_vectors(vectors, count=len(inputs), dimensions=self.spec.dimensions)
        return vectors

from collections.abc import Sequence

import httpx

from backend.core.config import EmbeddingSpec
from backend.embeddings.base import EmbeddingError, validate_vectors


# Workers AI does not expose a model revision in the inference response.
# Bump this revision when changing the hosted model or the input format.
BGE_M3_SPEC = EmbeddingSpec("@cf/baai/bge-m3", "workers-ai-v1", 1024, passage_prefix="")


class CloudflareEmbedder:
    spec = BGE_M3_SPEC
    passage_token_limit = None
    token_offsets = None

    def __init__(self, account_id: str, api_token: str, http: httpx.Client):
        if len(account_id) != 32 or any(char not in "0123456789abcdefABCDEF" for char in account_id):
            raise EmbeddingError("CLOUDFLARE_ACCOUNT_ID debe tener 32 caracteres hexadecimales.")
        self._url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{self.spec.model}"
        self._authorization = f"Bearer {api_token}"
        self._http = http

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = self._http.post(
                self._url, headers={"Authorization": self._authorization},
                json={"text": list(texts)},
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            raise EmbeddingError(f"Workers AI rechazó la solicitud de embeddings (HTTP {status}).") from None
        except httpx.RequestError:
            raise EmbeddingError("No se pudo conectar a Workers AI para generar embeddings.") from None

        try:
            payload = response.json()
            if payload["success"] is not True:
                raise EmbeddingError("Workers AI no pudo generar los embeddings.")
            vectors = [[float(value) for value in row] for row in payload["result"]["data"]]
        except EmbeddingError:
            raise
        except (KeyError, TypeError, ValueError, OverflowError):
            raise EmbeddingError("Workers AI devolvió una respuesta de embeddings inválida.") from None
        validate_vectors(vectors, count=len(texts), dimensions=self.spec.dimensions)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_passages([text])[0]

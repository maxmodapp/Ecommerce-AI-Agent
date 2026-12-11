from threading import Lock

import httpx

from backend.core.config import DEFAULT_EMBEDDING_PROFILE, Settings
from backend.embeddings.base import Embedder, EmbeddingError
from backend.embeddings.cloudflare import CloudflareEmbedder
from backend.embeddings.e5 import E5Embedder


EMBEDDING_PROFILES = (DEFAULT_EMBEDDING_PROFILE, "cloudflare-bge-m3")


class Embedders:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._http = httpx.Client(timeout=httpx.Timeout(30.0, connect=5.0))
        self._instances: dict[str, Embedder] = {}
        self._lock = Lock()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def close(self) -> None:
        self._http.close()

    def get(self, profile: str) -> Embedder:
        # Concurrent requests can be the first to use the local model.
        with self._lock:
            if profile not in self._instances:
                self._instances[profile] = self._create(profile)
            return self._instances[profile]

    def _create(self, profile: str) -> Embedder:
        settings = self._settings
        if profile == DEFAULT_EMBEDDING_PROFILE:
            if not settings.local_embeddings_enabled:
                raise EmbeddingError("El perfil e5-local requiere habilitar LOCAL_EMBEDDINGS_ENABLED y reconstruir la API.")
            try:
                return E5Embedder(settings.embedding_spec)
            except ModuleNotFoundError as error:
                if error.name != "sentence_transformers":
                    raise
                raise EmbeddingError("El perfil e5-local requiere instalar el extra embeddings.") from None
        if profile == "cloudflare-bge-m3":
            if not settings.cloudflare_account_id or not settings.cloudflare_api_token:
                raise EmbeddingError("Configurá CLOUDFLARE_ACCOUNT_ID y CLOUDFLARE_API_TOKEN.")
            return CloudflareEmbedder(
                settings.cloudflare_account_id, settings.cloudflare_api_token.get_secret_value(), self._http,
            )
        raise EmbeddingError("El perfil de embeddings configurado para la tienda es desconocido.")

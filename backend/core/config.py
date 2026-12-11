from dataclasses import dataclass

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


EMBEDDING_DIMENSION = 384
DEFAULT_EMBEDDING_PROFILE = "e5-local"


@dataclass(frozen=True)
class EmbeddingSpec:
    model: str
    revision: str
    dimensions: int = EMBEDDING_DIMENSION
    passage_prefix: str = "passage: "


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_ignore_empty=True, hide_input_in_errors=True)

    postgres_host: str = "db"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str
    postgres_user: str
    postgres_password: SecretStr

    gemini_api_key: SecretStr | None = None
    gemini_model: str | None = None

    chat_enabled: bool = False
    chat_store_public_id: str = "tienda-demo"
    chat_widget_origin: str = "http://localhost:3000"
    chat_session_days: int = Field(default=7, ge=1, le=90)

    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_model_revision: str = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
    local_embeddings_enabled: bool = True
    cloudflare_account_id: str | None = None
    cloudflare_api_token: SecretStr | None = None

    @property
    def embedding_spec(self) -> EmbeddingSpec:
        return EmbeddingSpec(self.embedding_model, self.embedding_model_revision)

    @property
    def database_url(self) -> URL:
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


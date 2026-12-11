from typing import TypeVar
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ValidationError

from backend.integrations.base import CatalogError


Payload = TypeVar("Payload", bound=BaseModel)


def origin(value: str) -> str:
    try:
        url = urlsplit(value)
        valid = (
            url.scheme in {"http", "https"} and bool(url.hostname)
            and not url.username and not url.password
            and url.path in {"", "/"} and not url.query and not url.fragment
            and (url.port is None or url.port > 0)
            and all(char.isascii() and not char.isspace() for char in url.netloc)
        )
    except ValueError:
        valid = False
    if not valid:
        raise CatalogError("La URL de DulceMartina debe ser un origen HTTP o HTTPS sin ruta ni credenciales.")
    return f"{url.scheme}://{url.netloc}"


class DulceMartinaClient:
    def __init__(self, http: httpx.Client, base_url: str):
        self.http = http
        self.base_url = origin(base_url)

    def get(self, path: str, schema: type[Payload]) -> Payload:
        try:
            response = self.http.get(f"{self.base_url}{path}")
            response.raise_for_status()
            return schema.model_validate_json(response.content)
        except httpx.HTTPStatusError as error:
            raise CatalogError(f"DulceMartina devolvió HTTP {error.response.status_code} en {path}.") from error
        except httpx.RequestError as error:
            raise CatalogError(f"No se pudo consultar DulceMartina en {path}.") from error
        except ValidationError as error:
            raise CatalogError(f"La respuesta de DulceMartina en {path} no cumple el contrato esperado.") from error

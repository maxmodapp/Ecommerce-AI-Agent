from collections.abc import Callable, Mapping

import httpx

from backend.integrations.base import CatalogAdapter, CatalogError, PolicyAdapter, PolicySourceError
from backend.integrations.dulcemartina.catalog import DulceMartinaAdapter
from backend.integrations.dulcemartina.client import DulceMartinaClient
from backend.integrations.dulcemartina.policies import DulceMartinaPolicyAdapter


def _dulcemartina(http: httpx.Client, config: Mapping[str, object]) -> DulceMartinaAdapter:
    base_url = config.get("base_url")
    public_url = config.get("public_url")
    if not isinstance(base_url, str) or not isinstance(public_url, str):
        raise CatalogError("Configurá base_url y public_url para la integración DulceMartina.")
    return DulceMartinaAdapter(DulceMartinaClient(http, base_url), public_url)


CATALOG_ADAPTERS: dict[str, Callable[[httpx.Client, Mapping[str, object]], CatalogAdapter]] = {
    "dulcemartina": _dulcemartina,
}
POLICY_ADAPTERS: dict[str, Callable[[httpx.Client, Mapping[str, object]], PolicyAdapter]] = {
    "dulcemartina": lambda _http, _config: DulceMartinaPolicyAdapter(),
}


def catalog_adapter(platform: str, config: Mapping[str, object], http: httpx.Client) -> CatalogAdapter:
    factory = CATALOG_ADAPTERS.get(platform)
    if factory is None:
        raise CatalogError(f"La plataforma {platform} todavía no tiene adaptador de catálogo.")
    return factory(http, config)


def policy_adapter(platform: str, config: Mapping[str, object], http: httpx.Client) -> PolicyAdapter:
    factory = POLICY_ADAPTERS.get(platform)
    if factory is None:
        raise PolicySourceError(f"La plataforma {platform} todavía no tiene adaptador de políticas.")
    return factory(http, config)

import argparse

import httpx
from sqlalchemy.exc import SQLAlchemyError

from backend.core.config import DEFAULT_EMBEDDING_PROFILE, Settings
from backend.database.connection import create_database_engine
from backend.database.integrations import active_integration_ids, configure_catalog_source
from backend.embeddings import EMBEDDING_PROFILES, Embedders
from backend.integrations.base import CatalogError, PolicySourceError
from backend.integrations.dulcemartina.client import origin
from backend.services.catalog_sync import sync_catalog
from backend.services.policy_sync import sync_policies


DEFAULT_AGENT_CONFIG = {"store_description": "DulceMartina es una tienda de ropa."}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sincronizá el catálogo o las políticas de DulceMartina en PostgreSQL.")
    parser.add_argument("--store", default="dulcemartina", help="ID público del comercio en el agente")
    parser.add_argument("--policies", action="store_true", help="Importá las políticas de una instalación existente")
    parser.add_argument("--base-url", help="Origen de DulceMartina accesible desde el agente")
    parser.add_argument("--public-url", help="Origen que el comprador usa para abrir la tienda")
    parser.add_argument("--new-store-profile", choices=EMBEDDING_PROFILES, help="Perfil inicial al crear una tienda.")
    args = parser.parse_args()
    if args.policies and any(
        value is not None for value in (args.base_url, args.public_url, args.new_store_profile)
    ):
        parser.error("--policies usa una instalación existente. Indicá el comercio con --store.")
    if not args.policies and args.base_url is None:
        parser.error("Indicá --base-url para sincronizar el catálogo.")

    settings = Settings()
    engine = create_database_engine(settings)
    embedders = Embedders(settings)
    try:
        if args.policies:
            with engine.connect() as connection:
                installations = active_integration_ids(
                    connection, store_public_id=args.store, platform="dulcemartina",
                )
            if len(installations) != 1:
                raise PolicySourceError("El comercio debe tener una instalación activa de DulceMartina.")
            with httpx.Client(timeout=httpx.Timeout(10.0, connect=3.0)) as http:
                policies = sync_policies(engine, embedders.get, http, integration_id=installations[0])
            print(f"Políticas de {args.store}: {policies.indexed} indexadas, {policies.unchanged} sin cambios.")
            print(f"Embeddings generados: {policies.generated}, reutilizados: {policies.reused}.")
            return

        base_url = origin(args.base_url)
        public_url = origin(args.public_url or args.base_url)
        with engine.begin() as connection:
            integration_id = configure_catalog_source(
                connection, store_public_id=args.store, name="DulceMartina", platform="dulcemartina",
                base_url=base_url, public_url=public_url, currency="ARS", default_agent_config=DEFAULT_AGENT_CONFIG,
                default_embedding_profile=args.new_store_profile or DEFAULT_EMBEDDING_PROFILE,
            )
        with httpx.Client(timeout=httpx.Timeout(10.0, connect=3.0)) as http:
            result = sync_catalog(engine, embedders.get, http, integration_id=integration_id)
    except (CatalogError, PolicySourceError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    except SQLAlchemyError as error:
        parser.exit(1, f"Falló PostgreSQL durante la sincronización ({type(error).__name__}).\n")
    finally:
        embedders.close()
        engine.dispose()

    print(f"Sincronización {result.job_id} para {args.store}")
    print(f"Productos creados: {result.changes.created}, actualizados: {result.changes.updated}, "
          f"desactivados: {result.changes.deactivated}")
    print(f"Embeddings generados: {result.index.indexed}, sin cambios: {result.index.unchanged}")


if __name__ == "__main__":
    main()

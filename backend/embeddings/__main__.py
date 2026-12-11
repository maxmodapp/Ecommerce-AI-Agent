import argparse

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.database.connection import create_database_engine
from backend.database.integrations import find_active_store
from backend.embeddings import EMBEDDING_PROFILES, Embedders
from backend.embeddings.base import EmbeddingError
from backend.services.indexing import activate_embedding_profile, index_documents, index_products


def main() -> None:
    parser = argparse.ArgumentParser(description="Gestioná el índice semántico por tienda.")
    parser.add_argument("action", choices=("reindex", "activate"))
    parser.add_argument("--store", required=True, help="ID público de la tienda.")
    parser.add_argument("--profile", required=True, choices=EMBEDDING_PROFILES)
    args = parser.parse_args()

    settings = Settings()
    engine = create_database_engine(settings)
    try:
        with Session(engine) as session:
            store = find_active_store(session, args.store)
            if store is None:
                raise EmbeddingError("La tienda no existe o está inactiva.")
            store_id = store.id

        with Embedders(settings) as embedders:
            embedder = embedders.get(args.profile)
            if args.action == "activate":
                activate_embedding_profile(engine, embedder, store_id=store_id, profile=args.profile)
                print(f"Perfil activo de {args.store}: {args.profile}.")
                return

            products = index_products(engine, embedder, store_id=store_id)
            documents = index_documents(engine, embedder, store_id=store_id)
            for label, stats in (("Productos", products), ("Documentos", documents)):
                print(f"{label}: {stats.indexed} indexados, {stats.unchanged} vigentes y {stats.skipped} omitidos.")
    except EmbeddingError as error:
        parser.exit(1, f"{error}\n")
    except SQLAlchemyError as error:
        parser.exit(1, f"Falló PostgreSQL ({type(error).__name__}). Verificá la conexión y las migraciones.\n")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()

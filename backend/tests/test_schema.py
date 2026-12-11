from uuid import uuid4

import pytest
from sqlalchemy import inspect, insert
from sqlalchemy.exc import IntegrityError

from backend.core.config import Settings
from backend.database.connection import create_database_engine
from backend.database.models import (
    Base,
    Conversation,
    Document,
    Integration,
    Product,
    Store,
)


pytestmark = pytest.mark.integration


@pytest.fixture
def connection():
    engine = create_database_engine(Settings())
    try:
        with engine.connect() as connection:
            transaction = connection.begin()
            try:
                yield connection
            finally:
                transaction.rollback()
    finally:
        engine.dispose()


def test_postgres_has_the_agent_schema(connection):
    tables = set(inspect(connection).get_table_names(schema="public"))

    assert set(Base.metadata.tables) | {"alembic_version"} <= tables


@pytest.mark.parametrize("table", [Product.__table__, Conversation.__table__, Document.__table__])
def test_database_rejects_an_integration_from_another_store(connection, table):
    stores = [
        {"public_id": str(uuid4()), "name": name, "currency": "ARS", "language": "es"}
        for name in ("Tienda A", "Tienda B")
    ]
    store_a, store_b = connection.execute(
        insert(Store).values(stores).returning(Store.id)
    ).scalars()
    integration = connection.execute(
        insert(Integration)
        .values(store_id=store_b, platform="demo")
        .returning(Integration.id)
    ).scalar_one()
    record = {
        "products": {"external_product_id": "test", "name": "Producto"},
        "conversations": {"channel": "web"},
        "documents": {"external_document_id": "test", "title": "Política", "content": "Texto", "source_type": "policy"},
    }[table.name]

    with pytest.raises(IntegrityError) as error, connection.begin_nested():
        connection.execute(
            insert(table).values(store_id=store_a, integration_id=integration, **record)
        )

    assert error.value.orig.sqlstate == "23503"
    assert (
        error.value.orig.diag.constraint_name
        == f"fk_{table.name}_store_id_integration_id_integrations"
    )



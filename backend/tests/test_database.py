import pytest
from sqlalchemy import text

from backend.core.config import Settings
from backend.database.connection import create_database_engine, has_vector_extension


@pytest.mark.integration
def test_postgres_can_compute_vector_distance():
    engine = create_database_engine(Settings())
    try:
        assert has_vector_extension(engine)
        with engine.connect() as connection:
            distance = connection.scalar(
                text("SELECT '[1,0]'::vector <=> '[0,1]'::vector")
            )
            assert distance == pytest.approx(1.0)
    finally:
        engine.dispose()


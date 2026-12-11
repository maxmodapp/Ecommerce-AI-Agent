import logging

from alembic import context
from sqlalchemy import create_engine, pool

from backend.core.config import Settings
from backend.database.models import Base

logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")

database_url = Settings().database_url

if context.is_offline_mode():
    context.configure(url=database_url, literal_binds=True, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(database_url, poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()


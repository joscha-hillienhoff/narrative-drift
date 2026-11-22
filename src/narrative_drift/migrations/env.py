"""Alembic environment. Migrations are hand-written; there is no ORM metadata to compare."""

from alembic import context
from sqlalchemy import create_engine, pool

from narrative_drift.config import Settings

database_url = context.config.get_main_option("sqlalchemy.url") or Settings().database_url
engine = create_engine(database_url, poolclass=pool.NullPool)

with engine.connect() as connection:
    context.configure(connection=connection, transaction_per_migration=True)
    with context.begin_transaction():
        context.run_migrations()

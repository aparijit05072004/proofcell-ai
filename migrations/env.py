"""Alembic environment: the database URL always comes from ProofCell settings, never from alembic.ini."""

from alembic import context

from proofcell.api.db import Base, make_engine
from proofcell.core.config import get_settings

if context.is_offline_mode():
    context.configure(url=get_settings().sqlite_url, target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = context.config.attributes.get("engine") or make_engine(get_settings().sqlite_url)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata, render_as_batch=True)
        with context.begin_transaction():
            context.run_migrations()

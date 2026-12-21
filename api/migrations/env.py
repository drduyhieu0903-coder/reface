"""Use the caller's connection so schema/search_path and transactions are retained."""
from alembic import context
from api.models import Base
from api.collab import models as collab_models
from api.jobs import models as job_models  # register all metadata for future autogeneration
from api.sharing import models as sharing_models

config = context.config
target_metadata = Base.metadata


def run(connection):
    context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    context.configure(url=config.get_main_option("sqlalchemy.url"), target_metadata=target_metadata,
                      literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()
elif config.attributes.get("connection") is not None:
    run(config.attributes["connection"])
else:
    from api.config import get_settings
    from api.db import Database

    database = Database(get_settings().database_url)
    try:
        with database.engine.connect() as connection:
            run(connection)
    finally:
        database.engine.dispose()

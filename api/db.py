"""PostgreSQL unit-of-work and cwd-independent Alembic migration entry point."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, make_url
from sqlalchemy.orm import Session, sessionmaker


class Database:
    def __init__(self, database_url: str):
        if not database_url:
            raise ValueError("DATABASE_URL must be configured with a PostgreSQL database")
        url = make_url(database_url)
        if url.drivername in {"postgres", "postgresql"}:
            url = url.set(drivername="postgresql+psycopg")
        if url.drivername != "postgresql+psycopg":
            raise ValueError("DATABASE_URL must use PostgreSQL with psycopg 3")
        self.engine = create_engine(url, pool_pre_ping=True)
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Commit on success, rollback on error, and always close the session."""
        with self._sessions() as session:
            with session.begin():
                yield session

    def upgrade(self, connection: Connection | None = None) -> None:
        root = Path(__file__).resolve().parent
        config = Config(str(root / "alembic.ini"))
        config.set_main_option("script_location", str(root / "migrations"))
        if connection is not None:
            connection.execute(text("SELECT pg_advisory_xact_lock(49801476)"))
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        else:
            with self.engine.begin() as conn:
                conn.execute(text("SELECT pg_advisory_xact_lock(49801476)"))
                config.attributes["connection"] = conn
                command.upgrade(config, "head")

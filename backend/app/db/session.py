"""SQLAlchemy engine/session factory and real PostgreSQL health probe."""

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker


def create_db_engine(database_url: str, *, connect_timeout: int = 5) -> Engine:
    """Create a SQLAlchemy 2 engine with pre-ping enabled."""
    connect_args: dict[str, int] = {}
    if database_url.startswith("postgresql"):
        connect_args["connect_timeout"] = connect_timeout

    return create_engine(
        database_url,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a configured SQLAlchemy session factory."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def check_database_health(database_url: str, timeout_seconds: int = 2) -> tuple[bool, str | None]:
    """Verify PostgreSQL connectivity via a real SELECT 1 query.

    Never fabricates a connected status when the database cannot be reached.
    """
    engine = create_db_engine(database_url, connect_timeout=timeout_seconds)
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True, None
    except SQLAlchemyError as exc:
        return False, type(exc).__name__
    finally:
        engine.dispose()

from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.core.config import settings


def resolve_database_url() -> URL:
    raw_url = settings.database_url.get_secret_value().strip()
    if raw_url and settings.environment != "test":
        parsed = make_url(raw_url)
        if parsed.drivername in {"postgres", "postgresql"}:
            parsed = parsed.set(drivername="postgresql+psycopg")
        sslmode = settings.database_sslmode.strip()
        if sslmode and "sslmode" not in parsed.query:
            parsed = parsed.update_query_dict({"sslmode": sslmode})
        return parsed

    built = URL.create(
        drivername="postgresql+psycopg",
        username=settings.database_user,
        password=settings.database_password.get_secret_value(),
        host=settings.database_host,
        port=settings.database_port,
        database=settings.database_name,
    )
    sslmode = settings.database_sslmode.strip()
    if sslmode and settings.environment != "test":
        built = built.update_query_dict({"sslmode": sslmode})
    return built


DATABASE_URL = resolve_database_url()

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=300,
    pool_size=settings.database_pool_size,
    max_overflow=settings.database_max_overflow,
    connect_args={"connect_timeout": 10},
)

if settings.environment == "test" and DATABASE_URL.database != "trustra_test":
    raise RuntimeError("Tests may only connect to the trustra_test database.")

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_database_connection() -> bool:
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    return True

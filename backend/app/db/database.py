from __future__ import annotations
from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from ..core.settings import SETTINGS

class Base(DeclarativeBase):
    pass

_sqlite = SETTINGS.database_url.startswith("sqlite")
engine = create_engine(SETTINGS.database_url, pool_pre_ping=True, connect_args={"check_same_thread": False} if _sqlite else {})
if _sqlite:
    @event.listens_for(engine, "connect")
    def _pragmas(conn, _):
        c = conn.cursor(); c.execute("PRAGMA foreign_keys=ON"); c.execute("PRAGMA journal_mode=WAL"); c.close()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

def get_db():
    with SessionLocal() as db:
        yield db

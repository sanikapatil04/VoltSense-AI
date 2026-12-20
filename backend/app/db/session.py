"""
SQLAlchemy session factory.

Configuration is loaded from the DATABASE_URL environment variable.
Loads .env automatically for development convenience.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

_REPO_ROOT = Path(__file__).resolve().parents[3]

# Load .env if present (development convenience)
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).resolve().parents[3] / ".env"
    if _env_path.exists():
        load_dotenv(str(_env_path), override=False)
except ImportError:
    pass


def resolve_database_url(url: str) -> str:
    """Anchor a relative SQLite path to the repository root.

    ``sqlite:///./voltsense_dev.db`` would otherwise resolve against the
    process working directory, which differs depending on whether the backend
    is launched from the repo root or from ``backend/``.
    """
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        return url
    rel = url[len(prefix):]
    if (
        not rel
        or rel.startswith(("/", "\\"))
        or re.match(r"^[A-Za-z]:[\\/]", rel)
    ):
        return url
    anchored = (_REPO_ROOT / rel).resolve().as_posix()
    return f"{prefix}{anchored}"


def _get_database_url() -> str:
    """Read DATABASE_URL at call time (not at import time) so .env is loaded first."""
    url = os.getenv("DATABASE_URL", "")
    if not url:
        raise RuntimeError(
            "DATABASE_URL environment variable is not set. "
            "Copy .env.example to .env and configure it."
        )
    return resolve_database_url(url)


def get_engine(database_url: str | None = None):
    """Create a SQLAlchemy engine."""
    url = database_url or _get_database_url()
    # SQLite needs check_same_thread=False
    kwargs = {}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, pool_pre_ping=True, **kwargs)


def get_session_factory(database_url: str | None = None):
    """Return a bound session factory."""
    engine = get_engine(database_url)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_session(database_url: str | None = None) -> Session:
    """Return a new SQLAlchemy session (caller must close it)."""
    factory = get_session_factory(database_url)
    return factory()

"""
Structured logging configuration for the VoltSense backend.
"""

from __future__ import annotations

import logging
import sys


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger with a structured format."""
    fmt = "%(asctime)s [%(levelname)s] %(name)s request_id=%(request_id)s %(message)s"
    # Fallback format without request_id for non-request contexts
    simple_fmt = "%(asctime)s [%(levelname)s] %(name)s %(message)s"

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=simple_fmt,
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )

    # Suppress noisy third-party loggers
    for noisy in ("uvicorn.access", "sqlalchemy.engine"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

"""
FastAPI dependency injectors: DB session, model cache, simulation params.
"""

from __future__ import annotations

import logging
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Generator

from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.db.session import get_session_factory

logger = logging.getLogger(__name__)


# ── Database session ──────────────────────────────────────────────────────────


def get_db() -> Generator[Session, None, None]:
    """Yield a database session, closing it after the request."""
    factory = get_session_factory()
    db = factory()
    try:
        yield db
    finally:
        db.close()


# ── Model cache ───────────────────────────────────────────────────────────────


class ModelRegistry:
    """Thread-safe cache for loaded model artifacts."""

    def __init__(self) -> None:
        self._gb_soh = None
        self._gb_rul = None
        self._loaded = False

    def load(self, model_dir: str | Path | None = None) -> None:
        """Load models from disk. Called once at startup."""
        settings = get_settings()
        d = Path(model_dir or settings.MODEL_DIR)

        for attr, filename in [("_gb_soh", "gb_soh.pkl"), ("_gb_rul", "gb_rul.pkl")]:
            path = d / filename
            if path.exists():
                try:
                    with open(path, "rb") as f:
                        setattr(self, attr, pickle.load(f))
                    logger.info("Loaded model: %s", path)
                except Exception as exc:
                    logger.warning("Failed to load %s: %s", path, exc)
            else:
                logger.info("Model not found (will be unavailable): %s", path)
        self._loaded = True

    @property
    def gb_soh(self):
        return self._gb_soh

    @property
    def gb_rul(self):
        return self._gb_rul

    @property
    def has_soh_model(self) -> bool:
        return self._gb_soh is not None

    @property
    def has_rul_model(self) -> bool:
        return self._gb_rul is not None


# Singleton registry — populated at startup
_model_registry = ModelRegistry()


def get_model_registry() -> ModelRegistry:
    return _model_registry


# ── Simulation params ─────────────────────────────────────────────────────────


@lru_cache
def get_degradation_params():
    """Return calibrated (or default) degradation model parameters."""
    from ml.src.simulation.calibration import load_calibrated_params  # noqa: PLC0415
    settings = get_settings()
    params_path = Path(settings.MODEL_DIR) / "sim_calibrated_params.json"
    params, rmse = load_calibrated_params(params_path)
    if not __import__("math").isnan(rmse):
        logger.info("Using calibrated simulation params (RMSE=%.5f Ah)", rmse)
    else:
        logger.info("Using default simulation params (not yet calibrated).")
    return params

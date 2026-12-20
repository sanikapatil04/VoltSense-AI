"""
VoltSense AI — FastAPI application entry point.

Endpoints:
  POST /predict/soh
  POST /predict/rul
  GET  /cells
  GET  /cells/{id}/cycles
  POST /simulate
  POST /recommend
  GET  /runs
  GET  /health
  GET  /metrics
  GET  /docs      (OpenAPI — served by FastAPI automatically)
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add repo root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.api.routes import router
from backend.app.core.config import get_settings
from backend.app.core.dependencies import get_model_registry
from backend.app.core.logging import configure_logging

logger = logging.getLogger(__name__)


# ── Lifespan ──────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load models. Shutdown: nothing needed."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)
    logger.info("VoltSense AI backend starting up...")
    registry = get_model_registry()
    registry.load(settings.MODEL_DIR)
    logger.info(
        "Model registry: soh=%s, rul=%s",
        registry.has_soh_model, registry.has_rul_model,
    )
    # Load training-data medians for feature imputation at inference time
    from backend.app.services.prediction_service import median_store, cell_censoring_registry  # noqa: PLC0415
    repo_root = Path(__file__).resolve().parents[2]
    median_store.load(repo_root / "data" / "processed" / "cycle_features.parquet")
    cell_censoring_registry.load(repo_root / "data" / "processed" / "discharge_cycles.parquet")
    yield
    logger.info("VoltSense AI backend shutting down.")


# ── Application ───────────────────────────────────────────────────────────────


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="VoltSense AI",
        description=(
            "EV Battery State of Health (SOH) and Remaining Useful Life (RUL) "
            "Prediction, Degradation Simulation and Intelligent Charging Recommendation.\n\n"
            "**Scope**: Individual laboratory battery cell predictions. "
            "Not validated for full EV battery pack behaviour.\n\n"
            "**Data**: NASA PCoE Li-ion Battery Aging Dataset (B0005–B0018)."
        ),
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list + ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request ID middleware
    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        import uuid
        req_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error("Unhandled exception: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "detail": str(exc)},
        )

    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)

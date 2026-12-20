"""
Application configuration loaded from environment variables.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """All settings come from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    SECRET_KEY: str = "change-this-secret"

    # Database
    DATABASE_URL: str = "postgresql://voltsense_user:changeme@localhost:5432/voltsense"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "voltsense"
    POSTGRES_USER: str = "voltsense_user"
    POSTGRES_PASSWORD: str = "changeme"

    # CORS
    CORS_ORIGINS: str = "http://localhost:3000,http://localhost:8080"

    # Model paths
    MODEL_DIR: str = "ml/models/saved"
    SIM_CONFIG_PATH: str = "ml/configs/simulation.yaml"
    MODEL_CONFIG_PATH: str = "ml/configs/model.yaml"

    @field_validator("MODEL_DIR", "SIM_CONFIG_PATH", "MODEL_CONFIG_PATH")
    @classmethod
    def _anchor_repo_paths(cls, v: str) -> str:
        """Resolve relative paths against the repo root, not the CWD."""
        p = Path(v)
        if not p.is_absolute():
            p = (_REPO_ROOT / p).resolve()
        return str(p)

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()

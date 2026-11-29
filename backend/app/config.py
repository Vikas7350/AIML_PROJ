"""Application configuration loaded via environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent


def _resolve_default_models_dir() -> Path:
    """Locate exported model artifacts independent of current working directory."""
    candidates = [
        REPO_ROOT / "models",
        BACKEND_DIR / "models",
    ]
    for path in candidates:
        if path.exists():
            return path
    return REPO_ROOT / "models"


class Settings(BaseSettings):
    """Runtime settings for the MetroGuard AI backend."""

    model_config = SettingsConfigDict(
        env_prefix="METROGUARD_",
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = "MetroGuard AI Backend"
    app_version: str = "2.0.0"
    environment: str = "development"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, validation_alias=AliasChoices("PORT", "METROGUARD_PORT"))
    models_dir: Path = Field(default_factory=_resolve_default_models_dir)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
    rolling_window_size: int = 30
    min_history_rows: int = 30
    gap_threshold_seconds: float = 60.0
    history_max_items: int = 500
    log_level: str = "INFO"

    @field_validator("environment")
    @classmethod
    def _normalize_env(cls, value: str) -> str:
        return value.strip().lower() or "development"

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    def get_cors_origins_list(self) -> List[str]:
        origins = [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]
        if "*" in origins and self.is_production:
            raise ValueError("Wildcard '*' CORS origin is forbidden in production.")
        return [o for o in origins if o != "*"]


settings = Settings()

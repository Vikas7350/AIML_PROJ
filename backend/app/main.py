"""FastAPI application factory and lifespan initialization for MetroGuard AI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import Settings, settings as default_settings
from app.services.feature_engineering import FeatureEngineeringService
from app.services.history_service import HistoryService
from app.services.model_service import ModelService
from app.services.prediction_service import PredictionService

logger = logging.getLogger("metroguard")


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def create_app(custom_settings: Settings | None = None, fail_on_model_error: bool = True) -> FastAPI:
    """Build and configure the FastAPI application with CORS and loaded ML artifacts."""
    cfg = custom_settings or default_settings
    _configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        model_svc = ModelService(cfg.models_dir)
        try:
            model_svc.load()
            logger.info(
                "Models loaded cleanly from %s (warnings=%d)",
                cfg.models_dir,
                len(model_svc.version_warnings),
            )
            for warn in model_svc.version_warnings:
                logger.warning("Dependency version mismatch: %s", warn)
        except Exception as exc:
            logger.exception("Failed to load model artifacts: %s", exc)
            if fail_on_model_error:
                raise

        feature_order = model_svc.feature_order if model_svc.is_ready else []
        feature_svc = FeatureEngineeringService(
            feature_order=feature_order,
            window_size=cfg.rolling_window_size,
            min_history_rows=cfg.min_history_rows,
            gap_threshold_seconds=cfg.gap_threshold_seconds,
        )
        history_svc = HistoryService(max_items=cfg.history_max_items)
        prediction_svc = PredictionService(
            model_service=model_svc,
            feature_service=feature_svc,
            history_service=history_svc,
        )

        app.state.settings = cfg
        app.state.model_service = model_svc
        app.state.feature_service = feature_svc
        app.state.history_service = history_svc
        app.state.prediction_service = prediction_svc
        yield

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Predictive Maintenance REST API for Railway Air Compressors "
            "(XGBoost Classifier + Advisory Decision Tree RUL Regressor)."
        ),
        debug=False,
        lifespan=lifespan,
    )

    allowed_origins = cfg.get_cors_origins_list()
    logger.info("Configured CORS origins (%d): %s", len(allowed_origins), allowed_origins)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    application.include_router(router)
    return application


app = create_app()

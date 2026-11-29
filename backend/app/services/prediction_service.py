"""Prediction orchestration service combining causal features, classifier, RUL regressor, and history."""

from __future__ import annotations

from app.schemas.prediction import PredictionResponse
from app.schemas.sensor import SensorIngestResponse, SensorObservation
from app.services.feature_engineering import FeatureEngineeringService
from app.services.history_service import HistoryService
from app.services.model_service import ModelService

RUL_ADVISORY_DISCLAIMER = (
    "Experimental advisory estimate capped at 0-12 hours (trained on 4 MetroPT-3 failure episodes; "
    "negative R^2 observed on Cycle 4 under covariate shift). Does not reliably predict next failure "
    "time and never overrides the primary XGBoost failure classifier."
)


class PredictionService:
    """Coordinates sensor ingestion, causal feature calculation, inference, and history recording."""

    def __init__(
        self,
        model_service: ModelService,
        feature_service: FeatureEngineeringService,
        history_service: HistoryService,
    ) -> None:
        self.model_service = model_service
        self.feature_service = feature_service
        self.history_service = history_service

    def ingest_sensor_data(self, obs: SensorObservation) -> SensorIngestResponse:
        fe = self.feature_service.ingest_and_compute(obs)
        return SensorIngestResponse(
            timestamp=obs.timestamp,
            window_observations=fe.window_observations,
            min_history_required=fe.min_history_required,
            has_sufficient_history=fe.has_sufficient_history,
            gap_reset_triggered=fe.gap_reset_triggered,
            dt_seconds=fe.dt_seconds,
            engineered_features=fe.features_dict,
        )

    def predict(self, obs: SensorObservation) -> PredictionResponse:
        fe = self.feature_service.ingest_and_compute(obs)
        preds = self.model_service.predict(fe.features_df)

        pred_state = preds["predicted_failure_state"]
        failure_status = "ACTIVE_AIR_LEAK_STRESS" if pred_state == 1 else "NORMAL"

        if fe.has_sufficient_history:
            history_note = (
                f"Full {fe.min_history_required}-observation (~5-minute) rolling history active."
            )
        else:
            history_note = (
                f"Insufficient rolling history ({fe.window_observations}/{fe.min_history_required} "
                "observations); 5-minute rolling statistics use partial window."
            )
        if fe.gap_reset_triggered:
            history_note = (
                f"Timestamp gap ({fe.dt_seconds:.1f}s > {self.feature_service.gap_threshold_seconds:.0f}s) "
                "triggered rolling-window reset. " + history_note
            )

        response = PredictionResponse(
            timestamp=obs.timestamp,
            failure_probability=round(preds["failure_probability"], 8),
            predicted_failure_state=pred_state,
            failure_status=failure_status,
            classification_threshold=self.model_service.classification_threshold,
            rul_estimate_hours=round(preds["rul_estimate_hours"], 4),
            rul_cap_hours=self.model_service.rul_cap_hours,
            rul_advisory_disclaimer=RUL_ADVISORY_DISCLAIMER,
            window_observations=fe.window_observations,
            min_history_required=fe.min_history_required,
            has_sufficient_history=fe.has_sufficient_history,
            gap_reset_triggered=fe.gap_reset_triggered,
            history_note=history_note,
        )
        self.history_service.add(response)
        return response

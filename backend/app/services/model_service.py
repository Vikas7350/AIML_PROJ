"""Model loading, version verification, and inference service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost


class ModelService:
    """Loads exported MetroGuard AI classifier and RUL regressor without altering artifacts."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self.classifier: Any = None
        self.regressor: Any = None
        self.classifier_meta: Dict[str, Any] = {}
        self.regressor_meta: Dict[str, Any] = {}
        self.feature_defs: Dict[str, Any] = {}
        self.feature_order: List[str] = []
        self.classification_threshold: float = 0.008337954059243202
        self.rul_cap_hours: float = 12.0
        self.version_warnings: List[str] = []
        self._loaded: bool = False

    @property
    def is_ready(self) -> bool:
        return self._loaded and self.classifier is not None and self.regressor is not None

    def load(self) -> None:
        """Load models and metadata JSON files and validate feature schemas and library versions."""
        required_files = [
            "model_metadata.json",
            "rul_metadata.json",
            "feature_definitions.json",
        ]
        for fname in required_files:
            fpath = self.models_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Required metadata file missing: {fpath}")

        self.classifier_meta = json.loads(
            (self.models_dir / "model_metadata.json").read_text(encoding="utf-8")
        )
        self.regressor_meta = json.loads(
            (self.models_dir / "rul_metadata.json").read_text(encoding="utf-8")
        )
        self.feature_defs = json.loads(
            (self.models_dir / "feature_definitions.json").read_text(encoding="utf-8")
        )

        cls_path = self.models_dir / self.classifier_meta["model_file"]
        rul_path = self.models_dir / self.regressor_meta["model_file"]
        if not cls_path.exists():
            raise FileNotFoundError(f"Classifier artifact missing: {cls_path}")
        if not rul_path.exists():
            raise FileNotFoundError(f"RUL regressor artifact missing: {rul_path}")

        self.classifier = joblib.load(cls_path)
        self.regressor = joblib.load(rul_path)

        self.feature_order = list(self.feature_defs["feature_order"])
        expected_n = int(self.feature_defs["n_features"])
        if len(self.feature_order) != expected_n:
            raise RuntimeError(
                f"Feature count mismatch in feature_definitions.json: {len(self.feature_order)} vs {expected_n}"
            )

        if list(self.classifier_meta["input_feature_names"]) != self.feature_order:
            raise RuntimeError("Classifier metadata feature order disagrees with feature_definitions.json")
        if list(self.regressor_meta["input_feature_names"]) != self.feature_order:
            raise RuntimeError("Regressor metadata feature order disagrees with feature_definitions.json")

        for label, model in [("classifier", self.classifier), ("regressor", self.regressor)]:
            if getattr(model, "n_features_in_", None) != expected_n:
                raise RuntimeError(
                    f"Loaded {label} expects {getattr(model, 'n_features_in_', None)} features, expected {expected_n}"
                )
            if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != self.feature_order:
                raise RuntimeError(f"Loaded {label} feature_names_in_ does not match canonical feature order.")

        self.classification_threshold = float(self.classifier_meta["prediction_threshold"])
        self.rul_cap_hours = float(self.regressor_meta["rul_cap_hours"])

        # Check runtime dependency versions against training metadata
        self.version_warnings = []
        exp_xgb = self.classifier_meta.get("dependency_versions", {}).get("xgboost")
        if exp_xgb and xgboost.__version__ != exp_xgb:
            self.version_warnings.append(
                f"XGBoost runtime {xgboost.__version__} differs from trained {exp_xgb}"
            )
        exp_skl = self.regressor_meta.get("dependency_versions", {}).get("scikit_learn")
        if exp_skl and sklearn.__version__ != exp_skl:
            self.version_warnings.append(
                f"scikit-learn runtime {sklearn.__version__} differs from trained {exp_skl}"
            )

        self._loaded = True

    def predict(self, features_df: pd.DataFrame) -> Dict[str, Any]:
        """Run both classifier and advisory RUL regressor on a single 30-feature row."""
        if not self.is_ready:
            raise RuntimeError("Models are not loaded. Call load() first.")
        if list(features_df.columns) != self.feature_order:
            features_df = features_df[self.feature_order]

        prob = float(self.classifier.predict_proba(features_df)[0, 1])
        pred_state = int(prob >= self.classification_threshold)

        raw_rul = float(self.regressor.predict(features_df)[0])
        clipped_rul = float(np.clip(raw_rul, 0.0, self.rul_cap_hours))

        return {
            "failure_probability": prob,
            "predicted_failure_state": pred_state,
            "rul_estimate_hours": clipped_rul,
        }

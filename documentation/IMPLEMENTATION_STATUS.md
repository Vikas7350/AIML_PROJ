# MetroGuard AI — Implementation Status (Stage 2 Complete: Classification + Mandatory Regression)

**Updated:** 2026-11-26  
**Status:** Stage 2 ML Pipelines, Experiments, Evaluation Reports & Model Exports Complete (Both **Classification** and **RUL Regression** implemented as mandatory components).

---

## 1. Mandatory Project Components Status

| Component | Status | Primary Artifacts | Key Verified Outcomes |
|---|---|---|---|
| **Data Audit & Gap-Aware Preprocessing** | **Complete** | `src/features.py`, `notebooks/03_improved_preprocessing.ipynb`, `reports/data_leakage_audit.md` | 332 segments (`dt <= 60s`), calendar leakage removed, `mode`/`skewness`/`kurtosis` computed, `StandardScaler` replaces distorted `RobustScaler`. |
| **Mandatory Failure Classification** | **Complete** | `notebooks/04_classification_experiments.ipynb`, `notebooks/08_final_model_evaluation.ipynb`, `reports/model_comparison.csv`, `reports/final_evaluation.json` | 11 models compared; **`XGBClassifier`** selected by CV/Val PR-AUC (`0.9615` / `0.9434`): **Test Recall `100.0%` (`1,622/1,622`), Precision `29.57%` (`32.55%` w/ 1-min persistence), F1 `0.4565` (`0.4911` w/ persistence), ROC-AUC `0.9971`, PR-AUC `0.3978`**. |
| **Mandatory RUL Regression** | **Complete** | `notebooks/09_rul_regression.ipynb`, `reports/regression_model_comparison.csv`, `reports/regression_evaluation.md`, `reports/rul_target_methodology.md` | Corrupted `RUL_hours` audited (`RUL_hours_original_audit` preserved); `344,233` censored rows excluded; 4 mandatory regressors tuned on `RUL_capped_12h`: **`DecisionTreeRegressor`** (`Val R²=0.3133, MAE=2.25 h`; `Test MAE=0.2623 h, RMSE=1.2925 h, R²=-0.0165`). |
| **PCA & Feature Selection** | **Complete** | `notebooks/05_clustering_pca.ipynb` | Train-fitted PCA (`9` PCs = 90%, `12` = 95%), Mutual Information, RFE, RF & LightGBM importance. |
| **Unsupervised Clustering** | **Complete** | `notebooks/05_clustering_pca.ipynb` | K-Means (`k=2`, sil=`0.6004`) & Ward Hierarchical Clustering (`k=2`, sil=`0.6048`) with quantitative cluster profiles. |
| **Anomaly Detection** | **Complete** | `notebooks/06_anomaly_detection.ipynb` | `IsolationForest` trained strictly on `854,338` normal train rows: `Test ROC-AUC=0.9537`, `PR-AUC=0.0581`, false-positive analysis completed. |
| **Early-Warning Feasibility** | **Complete (Exploratory)** | `notebooks/04_classification_experiments.ipynb`, `reports/early_warning_feasibility.md` | `Failure_Upcoming` (15/30/60 min) documented as exploratory (`Test PR-AUC <= 0.0025`). |
| **Exported Model Artifacts (`models/`)** | **Complete & Verified** | `models/metroguard_xgb_model.joblib`, `models/metroguard_rul_regressor.joblib`, `models/standard_preprocessor.joblib`, `models/rul_preprocessor.joblib`, `models/model_metadata.json`, `models/rul_metadata.json`, `models/feature_definitions.json`, `models/training_config.json` | Fresh subprocess load & prediction parity verified (`max_diff = 0.00e+00`) for both classifier and regressor. |
| **FastAPI Backend & Web Dashboard** | **Pending (Stage 3)** | Planned: `api/`, `app/`, `tests/` | Ready for integration of both `metroguard_xgb_model.joblib` and `metroguard_rul_regressor.joblib`. |

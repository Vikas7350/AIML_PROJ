# MetroGuard AI — FastAPI Backend

Production-structured REST API serving the exported **XGBoost Failure Classifier** (`models/metroguard_xgb_model.joblib`) and **Advisory Decision Tree RUL Regressor** (`models/metroguard_rul_regressor.joblib`) for railway Air Production Unit (APU) compressors.

---

## 1. Environment Setup & Dependencies

From the project root (`AIML_PROJECT_SEM_5/`), activate or use the project `.venv` (Python 3.10+):

```powershell
# Install production backend dependencies into .venv
.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# Optional: install test & parquet verification dependencies
.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
```

Optional environment configuration (`backend/.env` based on `backend/.env.example`):
- `METROGUARD_ENVIRONMENT`: `development` or `production` (disallows wildcard `*` CORS in production).
- `METROGUARD_CORS_ORIGINS`: Comma-separated allowed frontend origins (default: `http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000`). Wildcard `*` is forbidden in production.
- `PORT`: Listening port (defaults to `8000`; Render injects `$PORT`).
- `METROGUARD_ROLLING_WINDOW_SIZE`: `30` (5-minute rolling buffer at ~10-second sampling).
- `METROGUARD_GAP_THRESHOLD_SECONDS`: `60.0` (resets buffer on telemetry gaps `> 60 s`).

---

## 2. Running the Backend Server

Run locally from project root or inside `backend/`:

```powershell
# Development (with auto-reload)
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload

# Production / Render-equivalent startup from backend/
Set-Location backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

See [DEPLOYMENT_GUIDE.md](../DEPLOYMENT_GUIDE.md) for full Render + Vercel + GitHub instructions and single-stream in-memory state limitations.

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

---

## 3. Model Artifacts, Threshold & RUL Limitations

- **Classifier:** `models/metroguard_xgb_model.joblib` (`XGBClassifier`, `xgboost==3.2.0`), expecting **30 unscaled features** in canonical order (`models/feature_definitions.json`), threshold = **`0.008337954059243202`** (`0` = normal, `1` = active air-leak stress detected).
- **Advisory RUL Regressor:** `models/metroguard_rul_regressor.joblib` (`DecisionTreeRegressor`, `scikit-learn==1.7.2`), predicting `RUL_capped_12h` clipped to **`[0.0, 12.0]` hours**.
- **Important Limitations:**
  - The classifier performs **active failure-state detection**, not long-horizon future failure prediction.
  - The RUL regressor is an **experimental advisory estimate** trained on only 4 documented MetroPT-3 failure episodes (negative Test $R^2 = -0.0165$ observed on Cycle 4 under covariate shift). It does not reliably predict next failure time and **never overrides** the primary XGBoost classifier.

---

## 4. Rolling-Window & Gap-Reset Behavior

- Expects **15 raw sensors** (`7` analogue + `8` digital) and an ISO-8601 `timestamp` sampled nominally every ~10 seconds.
- Maintains a causal trailing **30-observation (~5-minute)** buffer (`has_sufficient_history = true` once 30 observations are present in the active segment).
- **Never** uses future observations and **resets** the rolling buffer whenever `dt > 60.0` seconds.

---

## 5. API Endpoints & Examples

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service name, version, model readiness, endpoint map |
| `GET` | `/health` | Readiness & dependency version check |
| `GET` | `/api/model-info` | Model algorithms, versions, 30 feature names, threshold, RUL cap & limitations |
| `POST` | `/api/sensor-data` | Ingest a raw observation into the rolling buffer & inspect 30 causal features |
| `POST` | `/api/predict` | Ingest a raw observation, run classifier + advisory RUL, record to history |
| `GET` | `/api/history?limit=50` | Retrieve recent predictions (newest first) |
| `POST` | `/api/reset` | Reset rolling window and prediction history |

### Example `POST /api/predict` Request
```json
{
  "timestamp": "2020-07-15T16:44:00",
  "TP2": 8.514,
  "TP3": 8.114,
  "H1": -0.004,
  "DV_pressure": -0.006,
  "Reservoirs": 8.114,
  "Oil_temperature": 85.45,
  "Motor_current": 5.4775,
  "COMP": 0.0,
  "DV_eletric": 1.0,
  "Towers": 0.0,
  "MPG": 0.0,
  "LPS": 0.0,
  "Pressure_switch": 1.0,
  "Oil_level": 1.0,
  "Caudal_impulses": 1.0
}
```

### Example `POST /api/predict` Response
```json
{
  "timestamp": "2020-07-15T16:44:00",
  "failure_probability": 0.350476,
  "predicted_failure_state": 1,
  "failure_status": "ACTIVE_AIR_LEAK_STRESS",
  "classification_threshold": 0.008337954059243202,
  "rul_estimate_hours": 11.9825,
  "rul_cap_hours": 12.0,
  "rul_advisory_disclaimer": "Experimental advisory estimate capped at 0-12 hours...",
  "window_observations": 30,
  "min_history_required": 30,
  "has_sufficient_history": true,
  "gap_reset_triggered": false,
  "history_note": "Full 30-observation (~5-minute) rolling history active."
}
```

---

## 6. Running Automated Tests

```powershell
.venv\Scripts\python.exe -m pytest backend\tests -v
```

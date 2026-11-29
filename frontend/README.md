# MetroGuard AI — React Dashboard (`frontend/`)

Industrial predictive-maintenance & fault-detection web interface for railway Air Production Unit (APU) compressors, integrated with the MetroGuard AI FastAPI backend.

---

## 1. Prerequisites

- **Node.js:** `v20+` (verified on `v22.14.0` / `npm 10.9.2`)
- **Running FastAPI Backend:** Start the backend server from the repository root (`AIML_PROJECT_SEM_5/`) on `http://127.0.0.1:8000` (see `backend/README.md`).

---

## 2. Environment Configuration

Copy `.env.example` to `.env` if you need to override the backend API URL:

```powershell
Copy-Item frontend\.env.example frontend\.env
```

Supported variable:
- `VITE_API_BASE_URL` (default fallback: `http://127.0.0.1:8000`)

---

## 3. Install & Run Locally

From `AIML_PROJECT_SEM_5/`:

```powershell
# 1. Install dependencies
npm --prefix frontend install

# 2. Start Vite development server (http://127.0.0.1:5173)
npm --prefix frontend run dev

# 3. Create production bundle
npm --prefix frontend run build
```

---

## 4. Pages & Capabilities

1. **Overview (`/`)** — Backend connectivity & model readiness status, active air-leak stress status (`XGBClassifier`), advisory RUL (`0–12 h`), recent prediction log, and latest 15-sensor snapshot.
2. **Live Monitoring (`/monitoring`)** — All 15 raw sensor cards (7 analogue + 8 digital), multi-channel Recharts time-series, single-observation telemetry submission form, and sequential **Historical Dataset Replay** (`MetroPT-3` Failure #4 onset & real 20,158s gap-reset verification, strictly labeled as historical/demo telemetry).
3. **Failure Detection (`/failure-detection`)** — Primary `XGBClassifier` (`threshold = 0.008338`) live inspection, probability vs threshold trajectory, persistence guidance, and scope clarification (active air-leak stress detection vs long-horizon forecasting).
4. **RUL Estimation (`/rul-estimation`)** — Experimental advisory `DecisionTreeRegressor` (`0–12 h` capped horizon), RUL trajectory chart, honest explanation of Cycle 4 negative Test $R^2$ (`-0.0165`) and covariate shift, explicitly never overriding the primary classifier.
5. **Analytics (`/analytics`)** — Verified offline outputs and saved figures from Stage 2 PCA (`9` PCs = 90%, `12` PCs = 95%), K-Means (`k=2`, Sil `0.6004`), Ward Hierarchical (`k=2`, Sil `0.6048`), Isolation Forest (`Test ROC-AUC = 0.9537`, `PR-AUC = 0.0581`), and exploratory Early-Warning findings.
6. **Model Performance (`/model-performance`)** — Complete validation & test metrics separated cleanly across Classification (`11` tuned algorithms from `reports/model_comparison.csv` + `reports/final_evaluation.json`) and RUL Regression (`5` models/baselines from `reports/regression_model_comparison.csv`), saved diagnostic curves/residual plots, and scientific limitations.

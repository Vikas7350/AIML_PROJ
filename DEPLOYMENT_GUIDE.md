# MetroGuard AI — Production Deployment Guide (GitHub + Render + Vercel)

## 1. Deployment Status Summary

* **Local Preparation Status:** **COMPLETE & VERIFIED LOCALLY** (backend `PORT`/`0.0.0.0` binding, model path resolution, production CORS/error hardening, `render.yaml`, `frontend/vercel.json`, `VITE_API_BASE_URL` production build wiring, and `.gitignore`).
* **Live Cloud Deployment Status:** **NOT YET DEPLOYED LIVE.** No Render or Vercel URLs exist until you execute the GitHub, Render, and Vercel dashboard steps below and test the live URLs.

---

## 2. Repository & Artifact Readiness (GitHub Preparation)

* **Model Artifacts (`models/`, ~304 KB total):** All 8 exported files (`metroguard_xgb_model.joblib` at `282,248` bytes, `metroguard_rul_regressor.joblib` at `5,585` bytes, preprocessors, and JSON metadata) fit directly in standard Git hosting without Git LFS.
* **Excluded Large Files (`.gitignore`):** Raw and intermediate datasets exceeding GitHub limits (`MetroPT3(AirCompressor).csv` 208 MB, `X_train.csv` 407 MB, `cleaned_dataset.csv` 341 MB, `X_test.csv` 128 MB, `metroguard_processed.parquet` 54 MB), `.venv/`, `node_modules/`, `dist/`, and local `.env` secrets are excluded by `.gitignore`.
* **Runtime Memory Footprint:** Measured RSS for FastAPI + `xgboost==3.2.0` + `scikit-learn==1.7.2` + both models is **~163 MB**, fitting inside Render Free tier (`512 MB` RAM).

### PowerShell Commands to Initialize & Push to GitHub

Run from `c:\Users\vikas\Projects\AIML_PROJECT_SEM_5`:

```powershell
# 1. Initialize Git repository (if not already initialized)
git init

# 2. Verify ignored files and confirm no large (>50 MB) or .env secret files are staged
git status

# 3. Stage, inspect largest staged objects, and commit
git add .
git status --short
git commit -m "Prepare MetroGuard AI backend (Render) and frontend (Vercel) for deployment"

# 4. Push to your GitHub repository (replace <YOUR_GITHUB_URL> with your repo URL)
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

---

## 3. Deploy FastAPI Backend on Render

You can deploy either via the included **`render.yaml` Blueprint** or manually in the **Render Dashboard**:

### Render Service Settings (Manual or via `render.yaml`)

> **CRITICAL — Why Manual Web Services Fail if Root Directory Is Blank:** The repository root contains a notebook [requirements.txt](./requirements.txt) (`ipython`, `matplotlib`, `jupyter_client`, etc.) that does **not** include `fastapi` or `uvicorn`. Always set **Root Directory** to `backend` so Render installs `backend/requirements.txt`.

| Setting | Exact Value (with `Root Directory: backend`) |
|---|---|
| **Service Type** | Web Service |
| **Root Directory** | `backend` |
| **Runtime** | Python 3 |
| **Build Command** | `pip install --upgrade pip && pip install -r requirements.txt` |
| **Start Command** | `python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| **Health Check Path** | `/health` |
| **Workers** | `1` *(single-worker default; required by in-memory rolling buffer)* |

*(If your Render Web Service leaves **Root Directory** blank at repo root `.`, change Build Command to `pip install --upgrade pip && pip install -r backend/requirements.txt` and Start Command to `python -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port $PORT`.)*

### Render Environment Variables

Configure these in **Render Dashboard -> Service -> Environment**:

| Variable | Value | Notes |
|---|---|---|
| `PYTHON_VERSION` | `3.10.11` | Matches trained model metadata (`xgboost==3.2.0`, `scikit-learn==1.7.2`) |
| `METROGUARD_ENVIRONMENT` | `production` | Enables strict production CORS checks |
| `METROGUARD_CORS_ORIGINS` | `https://<YOUR_VERCEL_DOMAIN>` | Set after Vercel creates your frontend URL (comma-separated if multiple; no trailing `/`, `*` forbidden) |
| `METROGUARD_ROLLING_WINDOW_SIZE` | `30` | Causal 5-minute window (~10 s sampling) |
| `METROGUARD_MIN_HISTORY_ROWS` | `30` | Warm-up threshold |
| `METROGUARD_GAP_THRESHOLD_SECONDS` | `60.0` | Gap reset threshold |
| `METROGUARD_HISTORY_MAX_ITEMS` | `500` | In-memory history ring size |
| `METROGUARD_LOG_LEVEL` | `INFO` | Server logging verbosity |

> **Important:** Initially, you can temporarily set `METROGUARD_CORS_ORIGINS` to `http://localhost:5173`, copy your assigned Render URL (e.g. `https://metroguard-ai-backend.onrender.com`), deploy Vercel next, and then update `METROGUARD_CORS_ORIGINS` on Render to your real `https://*.vercel.app` domain.

---

## 4. Deploy React + Vite Frontend on Vercel

Import the same GitHub repository in **Vercel Dashboard -> Add New Project**:

### Vercel Project Settings

| Setting | Exact Value |
|---|---|
| **Root Directory** | `frontend` |
| **Framework Preset** | `Vite` |
| **Build Command** | `npm run build` |
| **Output Directory** | `dist` |
| **SPA Routing** | Automatically handled by `frontend/vercel.json` |

### Vercel Environment Variables

Configure in **Vercel Dashboard -> Project Settings -> Environment Variables**:

| Variable | Value | Security Note |
|---|---|---|
| `VITE_API_BASE_URL` | `https://<YOUR_RENDER_SERVICE>.onrender.com` | **No trailing slash.** Never store private keys/secrets in `VITE_*` variables. |

> **Order of Operations:** Because Vite bakes `VITE_API_BASE_URL` into the static bundle at build time, if you add or change `VITE_API_BASE_URL` in Vercel later, trigger a **Redeploy** (without build cache) on Vercel. Then confirm `METROGUARD_CORS_ORIGINS` on Render includes the exact `https://<your-project>.vercel.app` origin and **Save Changes** (Render restarts with the new CORS header).

---

## 5. How to Test the Live Deployed Application

Replace the URLs below with your real Render and Vercel URLs once deployed:

```powershell
$RENDER_URL = "https://<YOUR_RENDER_SERVICE>.onrender.com"
$VERCEL_URL = "https://<YOUR_VERCEL_PROJECT>.vercel.app"

# 1. Verify Render health (note: first request after sleep may take 30-60s on Free tier)
Invoke-RestMethod "$RENDER_URL/health"

# 2. Verify loaded models & 30-feature contract
Invoke-RestMethod "$RENDER_URL/api/model-info" | Select-Object project, feature_count, classification_threshold, rul_cap_hours

# 3. Verify CORS response header for your Vercel origin
Invoke-WebRequest "$RENDER_URL/health" -Headers @{ Origin = $VERCEL_URL } | Select-Object StatusCode, @{n='ACAO';e={$_.Headers['Access-Control-Allow-Origin']}}
```

Then open `$VERCEL_URL` in Chrome:
1. Confirm **Overview** shows `Connected · Models Ready`.
2. Navigate to **Live Monitoring**, keep `Call POST /api/reset before start` checked, and click **Start** on Scenario 1 (`Failure #4 Onset`, 80 historical records).
3. Watch the rolling window count up cleanly (`1/30` -> `30/30`), pressure/thermal curves stream, and **Failure Detection** switch to `ACTIVE AIR-LEAK STRESS DETECTED`.
4. Directly refresh a sub-route (e.g. `$VERCEL_URL/model-performance`) to verify Vercel `vercel.json` SPA rewrites return `200 OK` instead of `404`.

---

## 6. Known Limitations (Academic Demonstration Architecture)

1. **In-Memory Rolling Buffer & History:** The 30-observation rolling buffer and recent prediction log live in process memory and **reset on every backend restart or redeploy**.
2. **Render Free Tier Sleep:** Render Free web services spin down after inactivity (~15 minutes); the next request triggers a cold start (~30–60 s) and clears in-memory history.
3. **Single Telemetry Stream Only:** Concurrent users sharing the same deployed backend share a single compressor rolling buffer (`FeatureEngineeringService`). Run **Historical Replay** from one browser tab at a time and keep it sequential.
4. **Single-Worker Requirement:** Multi-worker Uvicorn (`--workers > 1`) is unsupported because workers do not share in-memory rolling state.
5. **Scientific Model Scope:** `XGBClassifier` detects **active air-leak stress** (not hours-ahead forecasting), and the `DecisionTreeRegressor` (`0–12 h` capped RUL) is strictly **experimental/advisory** (negative Test $R^2 = -0.0165$ on Cycle 4 covariate shift) and never overrides classifier alerts.

---

## 7. Troubleshooting Common Deployment Failures

* **`bash: line 1: uvicorn: command not found` (Exit Code 127) and notebook packages installed during build:** You created a manual Render Web Service without setting **Root Directory** to `backend`, so Render ran `pip install -r requirements.txt` against the **root** notebook `requirements.txt` instead of `backend/requirements.txt`. Fix: in **Render -> Settings**, set **Root Directory** to `backend`, **Build Command** to `pip install --upgrade pip && pip install -r requirements.txt`, and **Start Command** to `python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT` (or deploy via Blueprint `render.yaml`), then **Clear build cache & deploy**.
* **Browser CORS error on Vercel (`Access-Control-Allow-Origin` missing):** Ensure `METROGUARD_CORS_ORIGINS` on Render matches your exact Vercel URL (`https://...vercel.app`, no trailing `/`, never `*`), and restart Render after updating.
* **Frontend displays `VITE_API_BASE_URL is not configured`:** Add `VITE_API_BASE_URL` in Vercel Environment Variables and trigger a fresh Vercel **Redeploy**.
* **Render build/start fails finding `models/`:** Ensure `Root Directory` is `backend` inside the full GitHub repository containing sibling `models/`, and check `models/` was pushed (`.gitignore` does NOT ignore `models/`).
* **404 when refreshing `/monitoring` or `/analytics` on Vercel:** Verify `frontend/vercel.json` is committed inside the `frontend/` directory.
* **Request timeout during exam demo:** Render Free instance woke from sleep; wait 45 seconds, click **Check Status**, and reset state via **Reset State** before starting a fresh Historical Replay.

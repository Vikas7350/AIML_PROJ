# MetroGuard AI — Comprehensive Project Audit

**Project Title:** MetroGuard AI – Machine Learning-Based Predictive Maintenance and Intelligent Failure Detection for Railway Air Compressors  
**Dataset:** UCI MetroPT-3 Air Compressor Dataset (`https://archive.ics.uci.edu/dataset/791/metropt+3+`)  
**Audit Scope:** Full read-only inspection of repository structure, notebooks, data schemas, serialized artifacts, statistical/EDA outputs, modeling experiments, validation methodology, leakage risks, and missing engineering/academic deliverables.  
**Status:** Stage 1 Audit complete (original project files preserved untouched). **Faculty Requirement Update & Stage 2 Completion:** Per faculty instruction, **both Failure Classification and RUL Regression are mandatory project components**; see [IMPLEMENTATION_STATUS.md](./IMPLEMENTATION_STATUS.md) for the completed Stage 2/2B deliverables.

---

## 1. Existing Project Structure

```text
AIML_PROJECT_SEM_5/
├── MetroGuard_AI_Model_Training_ipynb.ipynb                  (1,349,398 bytes | 88 cells, executed in Google Colab)
└── metroguard_ai/
    ├── MetroGuard_AI_Person1_Data_Preprocessing.ipynb        (45,728 bytes | 39 cells, unexecuted: all execution_count=null)
    ├── data/
    │   ├── Data Description_Metro.pdf                        (81,208 bytes | 3 pages, official MetroPT-3 datasheet)
    │   └── MetroPT3(AirCompressor).csv                       (218,300,507 bytes | 1,516,948 rows × 17 cols)
    └── MetroGuard_AI_Person1_Output/
        ├── MetroGuard_AI_Person1_Data_Preprocessing.ipynb    (45,728 bytes | MD5-identical copy of Person 1 notebook)
        ├── cleaned_dataset.csv                               (357,123,023 bytes | 1,516,948 rows × 33 cols)
        ├── X_train.csv                                       (426,369,967 bytes | 1,150,000 rows × 30 cols)
        ├── X_test.csv                                        (134,670,992 bytes | 366,948 rows × 30 cols)
        ├── y_train.csv                                       (3,450,009 bytes | 1,150,000 rows × 1 col)
        ├── y_test.csv                                        (1,100,853 bytes | 366,948 rows × 1 col)
        ├── preprocessing_pipeline.joblib                     (3,853 bytes | ColumnTransformer pickled with sklearn 1.8.0)
        ├── dataset_summary.txt                               (1,657 bytes)
        ├── feature_engineering_report.txt                    (4,966 bytes)
        ├── feature_names.txt                                 (3,407 bytes)
        ├── pca_results.csv                                   (7,879 bytes | 30 features × PC1–PC10 + variance ratios)
        └── plots/
            ├── correlation_heatmap.png                       (2400×2000 | 453,272 bytes)
            ├── pca_2d_projection.png                         (2000×1200 | 390,546 bytes)
            ├── pca_variance_elbow.png                        (2000×1000 | 101,792 bytes)
            ├── scatter_relationships.png                     (3600×1000 | 541,601 bytes)
            ├── sensor_boxplots.png                           (3200×1600 | 150,013 bytes)
            ├── sensor_distributions.png                      (3200×1600 | 276,528 bytes)
            ├── target_distribution.png                       (2400×1000 | 109,375 bytes)
            └── timeseries_failures.png                       (3200×1800 | 670,896 bytes)
```

### Observed Data & Pipeline Schemas
- **Raw Dataset (`MetroPT3(AirCompressor).csv`):** 1,516,948 rows (`2020-02-01 00:00:00` to `2020-09-01 03:59:50`), 17 columns (`Unnamed: 0`, `timestamp`, 7 analogue sensors `TP2`, `TP3`, `H1`, `DV_pressure`, `Reservoirs`, `Oil_temperature`, `Motor_current`, and 8 digital signals `COMP`, `DV_eletric`, `Towers`, `MPG`, `LPS`, `Pressure_switch`, `Oil_level`, `Caudal_impulses`). Note: `Unnamed: 0` increments by `10` per row (a 1-in-10 subsampled ~10-second version of the official 15,169,480-row 1 Hz MetroPT-3 dataset described in `Data Description_Metro.pdf`).
- **Cleaned Dataset (`cleaned_dataset.csv`):** 1,516,948 rows × 33 columns (`timestamp`, 15 raw sensors, `failure`, `RUL_hours`, and 15 engineered columns—note: `dataset_summary.txt` says "14 domain-specific indicators", while `feature_engineering_report.txt` and `cleaned_dataset.csv` actually define 15 engineered columns, yielding 15 raw + 15 engineered = 30 model features).
- **Split Feature/Target Matrices (`X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`):**
  - Cutoff at index `1,150,000` (`2020-07-12 06:41:43`): Train = 1,150,000 rows (`28,332` failures = 2.46%, covering Failures #1–#3); Test = 366,948 rows (`1,622` failures = 0.44%, covering Failure #4).
  - Column order in `X_train.csv` / `X_test.csv`: 21 continuous/cyclical features (`RobustScaler`) followed by 9 digital/binary features (`passthrough`) = 30 columns.
- **Deleted Model Artifact:** No `.joblib`/`.pkl` classifier exists in the workspace (as intentionally removed by the user). Only `preprocessing_pipeline.joblib` (the fitted `ColumnTransformer`) remains.

---

## 2. Work Completed by Member 1

**Primary Artifacts:** `metroguard_ai/MetroGuard_AI_Person1_Data_Preprocessing.ipynb` (39 cells) and `metroguard_ai/MetroGuard_AI_Person1_Output/`.

1. **Data Ingestion & Quality Audit (Cells 5–8):**
   - Loaded `MetroPT3(AirCompressor).csv`, dropped `Unnamed: 0`.
   - Checked missing values (`0` across all columns) and duplicate timestamps (`0`), retaining 57,475 repeated steady-state rows for temporal continuity.
   - Documented sensor telemetry metadata (table in Cell 9) and ground-truth failure windows from `Data Description_Metro.pdf`.
2. **Target Construction (Cell 10):**
   - Parsed `timestamp`, sorted chronologically, and mapped the 4 documented air-leak intervals into binary `failure` (`0` = 1,486,994 rows [98.03%]; `1` = 29,954 rows [1.97%]):
     - F1: `2020-04-18 00:00:00` – `2020-04-18 23:59:00` (8,657 rows)
     - F2: `2020-05-29 23:30:00` – `2020-05-30 06:00:00` (2,360 rows)
     - F3: `2020-06-05 10:00:00` – `2020-06-07 14:30:00` (17,315 rows)
     - F4: `2020-07-15 14:30:00` – `2020-07-15 19:00:00` (1,622 rows)
   - Computed `RUL_hours` in `cleaned_dataset.csv` (contains a critical logic bug; see Section 6).
3. **Descriptive Statistical Analysis (Cells 11–14):**
   - Implemented `mean`, `median`, `std`, `variance`, `min`, `25%`, `50%`, `75%`, `max`, and `IQR` across the 7 analogue sensors, plus class-wise (`failure == 0` vs `1`) mean comparison and fail-to-normal ratios.
   - Markdown Cell 11 claims `Mode` is computed, but `mode`, `skewness`, and `kurtosis` are **not** computed in Cell 12.
4. **Exploratory Data Analysis (Cells 15–21 + `plots/*.png`):**
   - Coded 6 EDA plots (target distribution bar/pie, sensor histograms + KDE on 100k sample, boxplots, Pearson correlation heatmap, 3 scatter plots for Normal vs Failure, and a 7-month timeline + Failure #3 zoom).
   - 8 PNG plots exist in `MetroGuard_AI_Person1_Output/plots/`.
5. **Feature Engineering (Cells 23–24):**
   - Implemented 15 engineered features: `pressure_diff_TP3_Reservoirs`, `pressure_ratio_TP2_TP3`, `motor_power_proxy`, `temp_change_1min`, `motor_active`, `hour_sin`, `hour_cos`, `dayofweek`, `TP2_rolling_mean_1min`, `TP2_rolling_std_1min`, `Motor_current_rolling_mean_1min`, `Motor_current_rolling_std_1min`, `Oil_temp_rolling_mean_1min`, `TP2_lag_1`, `Motor_current_lag_1`.
6. **Chronological Split & Preprocessing Pipeline (Cells 25–28):**
   - Split chronologically at index `1,150,000` (`2020-07-12 06:41:43`).
   - Built `ColumnTransformer` (`RobustScaler` on 21 continuous/temporal features, `passthrough` on 9 digital/binary features), fitted strictly on `X_train_raw`, and serialized `preprocessing_pipeline.joblib`.
7. **Feature Selection, PCA & CV Setup (Cells 29–35):**
   - Ran `SelectKBest(f_classif)` (results recorded in `feature_engineering_report.txt`), `StandardScaler` + `PCA()` scree/cumulative variance analysis, 2D PCA plot code, and demonstrated `TimeSeriesSplit(n_splits=5)`.
   - Exported 10 deliverables into `MetroGuard_AI_Person1_Output/` (though export `to_csv`/`savefig` code is absent from the saved `.ipynb` itself).

---

## 3. Work Completed by Member 2

**Primary Artifact:** `MetroGuard_AI_Model_Training_ipynb.ipynb` (88 cells, executed in Google Colab against zipped `MetroGuard_AI_Person1_Output/` files).

1. **Data Loading & Integrity Audits (Cells 0–5, 33–37, 46, 51–54):**
   - Loaded `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`.
   - Verified 0 missing values, 46,116 duplicate feature rows in `X_train` with `0` conflicting labels (Cell 5), and 4,331 duplicate feature rows in `X_test` (Cell 53).
   - Split `X_train` chronologically into `X_tr` (`0..890,809`, 890,810 rows, 11,017 failures = 1.24%, Failures #1–#2) and `X_val` (`890,810..1,149,999`, 259,190 rows, 17,315 failures = 6.68%, Failure #3).
2. **Algorithms Actually Trained (with Exact Observed Outputs):**
   - **Random Forest (`RandomForestClassifier`, 30 features, Cells 7–13):** `n_estimators=100, max_depth=16, class_weight="balanced_subsample"`. Evaluated **only on `X_val`** (never evaluated on `X_test`!). At threshold `0.5`: Acc `0.9485`, Prec `1.0000`, Rec `0.2291`, F1 `0.3728`, PR-AUC `0.9962`. At PR-tuned threshold `0.1371`: Acc `0.9961`, Prec `0.9901`, Rec `0.9512`, F1 `0.9703` (`TN=241,875, FP=0` at 0.5; `FP=164, FN=845` at 0.1371).
   - **XGBoost (`XGBClassifier`, 30 features, Cells 14–16):** `scale_pos_weight=79.86, eval_metric="aucpr", early_stopping_rounds=30`. **Stopped at `best_iteration=0`** (validation `aucpr` fell from `0.7895` at iter 0 to `0.7444` at iter 30). Evaluated **only on `X_val`**: default Acc `0.9694`, Prec `0.9984`, Rec `0.5434`, F1 `0.7038`, PR-AUC `0.8179`; tuned threshold `0.4750`: Prec `0.6033`, Rec `0.9990`, F1 `0.7522` (`FP=11,376, FN=18`). Never evaluated on `X_test`.
   - **LightGBM — Full 30 Features (`lgb_model`, Cells 18–22, 27):** `best_iteration=50`.
     - Validation (`X_val`, thresh `0.2311`): Acc `0.9968`, Prec `1.0000`, Rec `0.9528`, F1 `0.9758`, PR-AUC `0.9997`.
     - **Test (`X_test`, Failure #4):** Acc `0.9955`, **Prec `0.0`, Rec `0.0`, F1 `0.0`, PR-AUC `0.1199`** (`TP=0, FN=1,622, FP=19`). Feature gain importance showed `DV_pressure` = **92.14%** and calendar features (`dayofweek` + `hour_cos` + `hour_sin`) = **4.61%**.
   - **LightGBM — Sensor-Only 27 Features (`lgb_no_time`, dropped `dayofweek`, `hour_sin`, `hour_cos`, Cells 23–26, 28):** `best_iteration=108`.
     - Validation (`X_val`, thresh `0.00099`): PR-AUC `0.9476`, Prec `0.8593`, Rec `0.9504`, F1 `0.9025`.
     - **Test (`X_test`):** Acc `0.9827`, Prec `0.1999`, Rec `0.9710`, F1 `0.3316`, PR-AUC `0.5553` (`TP=1,575, FN=47, FP=6,302`).
   - **LightGBM — Final 27 Features (`final_model`, Cell 48):** `learning_rate=0.03, early_stopping(100)` -> `best_iteration=14`. Validation PR-AUC `0.7995` (thresh `0.00815`: Prec `0.6350`, Rec `0.9897`); **Test PR-AUC `0.4094`, Prec `0.0873`, Rec `1.0000`, F1 `0.1605`** (`TP=1,622, FP=16,963`). Saved locally in Colab as `metroguard_final_model.joblib` / `MetroGuard_Model_Package.zip`.
   - **LightGBM — Without `DV_pressure` (29 features, `lgb_no_dv`, Cells 62–66):** `best_iteration=14`. Validation PR-AUC `0.9796`; **Test PR-AUC `0.0490`**. Shifted 87.45% gain to `Oil_temp_rolling_mean_1min`.
   - **LightGBM — Temperature-Only 2 Features (`temp_model`, `Oil_temperature`, `Oil_temp_rolling_mean_1min`, Cells 69–76, 80–87):** `best_iteration=108`.
     - Validation: PR-AUC `0.8983`, ROC-AUC `0.9904`; at F1-optimal thresh `0.49`: Prec `0.5007`, Rec `0.9884`, F1 `0.6647`.
     - **Test (`X_test`):** **PR-AUC `0.0333`, ROC-AUC `0.8810`, Prec `0.00` (0.0028), Rec `0.05` (`83/1,622`), F1 `0.01`** (`TP=83, FN=1,539, FP=29,123`).
     - Despite this collapse, Cell 85 exported `temp_model` as `metroguard_model.joblib` (with `model_metadata.json` explicitly flagged `"status": "Experimental - Not production ready"`).
   - **Logistic Regression — Temperature-Only 2 Features (`log_model`, Cells 77, 79):** Evaluated **only on `X_val`** (`PR-AUC=0.8541`, `ROC-AUC=0.9903`). Never evaluated on `X_test`.
3. **Distribution Shift & Failure Diagnostic Investigation (Cells 29–76):**
   - Ran Kolmogorov-Smirnov (`ks_2samp`) drift tests across `X_tr`, `X_val`, and `X_test`, identifying major covariate shifts in `Oil_temperature` (KS `0.471`), `DV_pressure` (KS `0.408`), and `Oil_level` (KS `0.342`), and event-level comparisons proving Failure #4 differs sharply in `DV_pressure` (`median 2.0` scaled vs `318–354` in Failures #1–#3) and higher summer `Oil_temperature` (`median 2.40` vs `1.38–1.48`).
   - Computed single-sensor ROC-AUC and PR-AUC on `X_test` (Cell 67): `Oil_temp_rolling_mean_1min` alone achieved `ROC-AUC = 0.99970, PR-AUC = 0.96594`.

---

## 4. Requirement-Wise Completion Matrix

| ID | Requirement | Status | Evidence & Gap Details |
|---|---|---|---|
| **A** | **Data Collection** | **Complete (Minor Discrepancy)** | Official UCI MetroPT-3 PDF + 1,516,948-row CSV present; sensor table documented. Note: CSV is 10s-subsampled (1.517M rows) vs 1 Hz (15.17M rows) in PDF. |
| **B** | **Statistical Analysis** | **Partial** | Mean, median, std, variance, quantiles, IQR, and class-wise means coded in Person 1 NB. **Missing:** `mode`, `skewness`, `kurtosis`, and saved numerical outputs (Person 1 NB is unexecuted). |
| **C** | **EDA** | **Substantial (Needs NB Execution)** | 8 PNG plots exist in `plots/`, 6 EDA visualizations + interpretations written in Person 1 NB, but Person 1 NB is unexecuted and has no `savefig()` calls. |
| **D** | **Preprocessing** | **Partial (Has Technical Bugs)** | Missing/duplicate audit, 15 engineered features, `ColumnTransformer` (`RobustScaler` + `passthrough`), and justification present. Issues: `RUL_hours` bug, boundary rolling/lag leakage, sklearn 1.8.0 vs 1.4.0 mismatch, missing export code in NB. |
| **E** | **Data Splitting** | **Partial** | Chronological split (`1,150,000`) avoids random shuffle. `TimeSeriesSplit(5)` only demonstrated, never used in training. Member 2's `X_val` split (`890,810`) cuts right at Failure #3 onset, and `RobustScaler` was fitted on `X_train` (including `X_val`). |
| **F** | **Machine Learning** | **Partial (Experimental Only)** | Trained RF, XGBoost, LightGBM (multiple variants), and Logistic Regression (2-feature). **Missing:** systematic hyperparameter tuning (`GridSearch`/`RandomizedSearch`/`Optuna` with `TimeSeriesSplit`), fair 27-feature test comparison across all models, working production model. |
| **G** | **Evaluation** | **Partial** | Confusion matrix, accuracy, precision, recall, F1, PR-AUC computed per model; ROC-AUC only computed in late temperature-only cells (Cells 67, 69–70, 77, 79, 84) and **never** for RF, XGBoost, `lgb_model`, or `lgb_no_time`. RF & XGBoost never evaluated on `X_test`. |
| **H** | **Deployment** | **Missing (0%)** | No REST API (FastAPI/Flask), no web app/dashboard, no cloud deployment config, no reliability/monitoring/ethical considerations section. |
| **I** | **Presentation** | **Missing (0%)** | No presentation slides, demo script, or viva Q&A / architecture docs. |
| **Add-1** | **Predictive Maintenance / Early Warning** | **Incomplete** | Only instantaneous failure-state detection (`failure == 1`) exists; post-hoc 60-min lookback on Failure #4 (Cells 83–84) had 29,123 FPs across test set. |
| **Add-2** | **Failure Classification** | **Partial (Broken Artifact)** | Best test PR-AUC was `lgb_no_time` (`0.5553`, `F1=0.3316`), while saved `temp_model` failed on test (`PR-AUC=0.0333, Rec=0.05`). |
| **Add-3** | **RUL Regression (Mandatory per Faculty Update)** | **Resolved in Stage 2B** *(Originally Broken)* | Original `RUL_hours` in `cleaned_dataset.csv` was corrupted (preserved for audit). Stage 2B (`notebooks/09_rul_regression.ipynb`) fixed boundaries (`RUL_hours_corrected`), excluded `344,233` right-censored rows, justified `RUL_capped_12h` (`min(RUL_hours_corrected, 12.0)`), tuned/compared all 4 mandatory regressors (`LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, `GradientBoostingRegressor`), and exported `models/metroguard_rul_regressor.joblib`. |
| **Add-4** | **Clustering** | **Missing (0%)** | No K-Means, DBSCAN, GMM, or HDBSCAN clustering anywhere. |
| **Add-5** | **PCA** | **Partial** | PCA code in Person 1 NB + `pca_results.csv` + 2 PCA plots exist, but Person 1 NB Cell 33 runs 2D PCA on `X_tr_std[:50000]` (which contains **0** failure rows!) and no downstream ML/clustering uses PCA. |
| **Add-6** | **Anomaly Detection** | **Missing (0%)** | No Isolation Forest, One-Class SVM, LOF, or Autoencoder/PCA-reconstruction anomaly detector (which is the standard MetroPT-3 paradigm!). |
| **Add-7** | **Web Interface** | **Missing (0%)** | No Streamlit/React/web UI exists. |
| **Add-8** | **Documentation** | **Minimal** | Only 3 `.txt` files in `MetroGuard_AI_Person1_Output/`; no `README.md`, architecture docs, API docs, or model card. |
| **Add-9** | **Testing & Validation** | **Missing (0%)** | No `tests/` directory, no `pytest` unit/integration/API/data-validation tests. |

---

## 5. Missing Components

1. **Production-Ready Trained Model Artifact & Reproducible Training Script:** No saved classifier exists (deleted by user), and neither of the two Colab-saved LightGBM models (`final_model` or `temp_model`) is production-viable.
2. **Early-Warning Target Formulation & Evaluation:** Explicit pre-failure horizon labeling (e.g., 30–60 min lead-time prediction) vs instantaneous failure detection, plus episode-level precision/recall/false-alarm-rate per day.
3. **Unsupervised Anomaly Detection:** Standard MetroPT-3 approach (Isolation Forest, One-Class SVM, PCA $T^2$ / $Q$-statistic reconstruction error, or Autoencoder) trained strictly on normal operating regimes—crucial because Failure #4 differs from Failures #1–#3.
4. **Clustering Module:** Operating-regime clustering (e.g., idle, offloaded, loaded, thermal-stress, leak states) using K-Means/GMM/DBSCAN with Silhouette/Davies-Bouldin evaluation and cluster interpretation.
5. **RUL Feasibility Study & Fix (or Scientific Exclusion):** Either fix `RUL_hours` and evaluate feasibility strictly, or formally document why supervised RUL regression across only 4 failure events with inter-failure calendar gaps is scientifically ill-posed.
6. **Complete Statistical Analysis & Executed Person 1 Notebook:** Add `mode`, `skewness`, `kurtosis`, fix `to_csv`/`savefig` exports, and execute cleanly.
7. **Unified Model Comparison & Tuning:** Hyperparameter tuning (chronological CV via `TimeSeriesSplit` / expanding-window event-grouped splits) and full test-set evaluation (`Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC`, `PR-AUC`, Confusion Matrix) across all candidate classifiers (Logistic Regression, Random Forest, XGBoost, LightGBM, Anomaly Detectors).
8. **Backend REST API (`FastAPI`):** `/health`, `/predict`, `/predict/batch`, `/metrics`, schema validation (`Pydantic`), model/pipeline loading, error handling.
9. **Interactive Web Interface (`Streamlit` or Web Dashboard):** Real-time/replay compressor telemetry monitor, sensor trend plots, anomaly/failure probability gauge, PCA/cluster view, early-warning alerts.
10. **Automated Testing Suite (`pytest`):** Data schema tests, preprocessing/feature engineering unit tests, leakage regression tests, model inference tests, and API endpoint tests.
11. **Project & Deployment Documentation + Viva Assets:** `README.md`, `requirements.txt`, `Dockerfile`/deployment guide, reliability & ethical considerations report, presentation outline/viva notes.

---

## 6. Technical Problems

1. **Corrupted `RUL_hours` Target in `cleaned_dataset.csv` and Person 1 Notebook (Cell 10):**
   - Code uses `prev_start = failure_starts[f_idx-1]` instead of previous failure **end**. Consequently, during active Failure #1 (`2020-04-18`), `RUL_hours` is **`983.52` to `1007.5` hours** instead of `0.0`; during Failure #2 it is **`148.0` to `154.5` hours**; during Failure #3 it is **`912.17` to `964.5` hours**.
   - Additionally, `345,861` normal rows *after* Failure #4 (`> 2020-07-15 19:00:00`) are assigned `RUL_hours = 0.0` (right-censored normal data indistinguishable from active Failure #4!).
2. **Person 1 Notebook Is Unexecuted and Lacks Export Code:**
   - All 39 cells in `MetroGuard_AI_Person1_Data_Preprocessing.ipynb` have `execution_count: null` and empty `outputs: []`.
   - The notebook contains **zero** `to_csv()`, `savefig()`, or file-writing code for `cleaned_dataset.csv`, `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, `pca_results.csv`, `dataset_summary.txt`, `feature_engineering_report.txt`, `feature_names.txt`, or `plots/*.png`.
   - Cell 33 fits 2D PCA on `X_tr_std[:50000]`, which contains **zero failure samples** (Failure #1 begins at index `562,564`).
3. **Catastrophic Model Selection & Export in Person 2 Notebook (Cell 85):**
   - Member 2 exported `temp_model` (2-feature LightGBM) as `metroguard_model.joblib`, which achieved **Test Recall = 5.12% (83/1,622)**, **Test PR-AUC = 0.03326**, and **29,123 False Positives** (`Precision ≈ 0.0028`).
   - Tree-based `temp_model` failed on Failure #4 because Failure #4 occurred in July with higher summer `Oil_temperature` (`scaled 1.25–2.86`) exceeding Training/Validation failure `Oil_temperature` (`max 1.75`), causing tree leaves above `1.75` to output `0.010257` (non-monotonic collapse).
4. **Calendar Feature Memorization (`dayofweek`, `hour_sin`, `hour_cos`):**
   - Failures #1–#3 occurred on weekend/specific windows (`dayofweek` scaled `0.50`), whereas Failure #4 occurred on Wednesday (`-0.25`). Including calendar features caused `lgb_model` (Cell 27) to get **0% Recall (`0/1,622`)** on `X_test`.
5. **Extreme `RobustScaler` Scaling Distortion on Zero-Inflated Sensors:**
   - `TP2` and `DV_pressure` stay near `0` for >75% of operation (`IQR ≈ 0.003–0.004 bar`). Dividing by a near-zero IQR inflates active-load values to **`TP2 = 2,672`** and **`DV_pressure = 1,644`**. While monotonic for trees on single features, this severely distorts distance-based models (K-Means, SVM, Logistic Regression, PCA if unstandardized, Neural Nets).
6. **Non-Uniform Time Grid & Rolling/Lag Cross-Gap Artifacts:**
   - `MetroPT3(AirCompressor).csv` is subsampled at every 10th row (`Unnamed: 0` step = 10), but real timestamps exhibit jitter (`8s–13s`) and **331 gaps > 60s** (including **160 gaps > 1 hour**, up to **172,918s ≈ 48 hours**). `diff(periods=6)` and `rolling(window=6)` blindly compute derivatives and means across multi-day train shutdowns.
   - Rolling/lag features were also computed *before* splitting at index `1,150,000`, leaking 6 rows across the train/test boundary.
7. **Validation Split & Scaling Leakage in Member 2 Notebook:**
   - `X_train.csv` was scaled using `RobustScaler` fitted on indices `0..1,149,999`, which includes `X_val` (`890,810..1,149,999`, containing Failure #3).
   - `split_index = 890,810` splits `X_tr` / `X_val` at the **exact first row of Failure #3**, leaving zero pre-failure context in `X_val`.
8. **Environment & Reproducibility Mismatches:**
   - **Deleted Model Reproducibility:** `MetroGuard_AI_Model_Training_ipynb.ipynb` *does* contain deterministic code (`random_state=42`) to retrain `lgb_model`, `lgb_no_time`, `final_model`, and `temp_model` from `X_train.csv`/`y_train.csv`, **but** it cannot run locally as-is because:
     1. Paths are hardcoded to Google Colab (`/content/drive/MyDrive/...`, `/content/MetroGuard_Training/`).
     2. Local Python (`3.10`) is missing `lightgbm`, `xgboost`, `matplotlib`, `seaborn`, `shap`, and `imblearn`.
     3. `preprocessing_pipeline.joblib` was pickled with `scikit-learn 1.8.0`, whereas local `scikit-learn` is `1.4.0` (`InconsistentVersionWarning` on load).
     4. Two different final models exist in the notebook (`final_model` in Cell 48 vs `temp_model` in Cell 85), creating ambiguity over which artifact was previously saved.
   - **Note on Execution State:** `MetroGuard_AI_Model_Training_ipynb.ipynb` cells have `execution_count: null` (Colab export stripped counts) and duplicated/re-executed cell traces in IPython history (Cell 50).

---

## 7. Scientific Limitations

1. **Failure-State Detection vs. Early-Warning Prediction:**
   - The ground-truth `failure` label (`1` only inside `failure_windows`) represents **concurrent fault state detection**, not **early warning** (predicting failure $k$ minutes/hours *before* onset).
   - Measuring "lead time" by checking whether a failure-state classifier triggers false positives before `failure_start` (Cells 83–84) conflates false alarms with predictive lead time—especially when the same model fires `29,123` false positives across normal operation.
2. **Severe Event-Level Sample Scarcity ($N_{\text{events}} = 4$):**
   - Although there are 29,954 positive *rows*, they belong to **only 4 independent air leak events** across 7 months (3 in Train+Val, 1 in Test).
   - Failure #4 exhibits a fundamentally different `DV_pressure` signature (`median 2.0` scaled vs `337–354` in Failures #1–#3) and higher ambient/summer `Oil_temperature` (`2.40` vs `1.38–1.48`).
   - Supervised classifiers trained on Failures #1–#3 overfit to Failure #1–#3's specific `DV_pressure` magnitude (92.1% gain in `lgb_model`) and `Oil_temperature` ceiling (`1.75`). This strongly motivates **unsupervised/semi-supervised anomaly detection** (trained on normal baseline dynamics) and **physics-informed / regime-normalized features** (e.g., temperature excess over ambient/duty cycle, compressor duty ratio).
3. **Ill-Posedness of Supervised RUL Regression on MetroPT-3:**
   - With only 4 failures (3 after correcting censoring, or 4 if counting from Feb 1), non-monotonic maintenance resets, wall-clock gaps when trains are stabled in depots, and `345,861` right-censored post-Failure #4 rows, training a standard supervised RUL regressor on raw `RUL_hours` is scientifically weak without survival analysis / health-index degradation modeling or operating-hour normalization (and must be explicitly justified in the project report/viva).
4. **Subsampled 10s Telemetry vs. 1 Hz Original Specification:**
   - Using every 10th row (`Unnamed: 0` step 10) loses sub-10-second valve switching transients (`COMP`, `MPG`, `Caudal_impulses`) and introduces uneven sampling intervals (`8s–13s` + multi-hour gaps).

---

## 8. Recommended Implementation Order

1. **Phase 1 — Environment Standardization & Reproducibility Baseline:**
   - Create `requirements.txt` / pin compatible package versions (`scikit-learn`, `lightgbm`, `xgboost`, `matplotlib`, `seaborn`, `fastapi`, `uvicorn`, `streamlit`, `pytest`), verify `preprocessing_pipeline.joblib` compatibility, and establish a clean `src/` + `artifacts/` + `tests/` + `documentation/` project layout.
2. **Phase 2 — Data & Preprocessing Audit Fixes (Member 1 Upgrades):**
   - Fix statistical analysis (`mode`, `skewness`, `kurtosis`) and run/verify exports cleanly without corrupting existing valid outputs.
   - Fix `RUL_hours` computation (and document RUL scientific feasibility / censoring) + gap-aware rolling/lag feature computation without split-boundary leakage; drop calendar features (`dayofweek`, `hour_sin`, `hour_cos`) from model training inputs.
   - Re-fit `ColumnTransformer` cleanly on `X_tr` only (or use appropriate scaling such as `StandardScaler`/`QuantileTransformer` alongside `RobustScaler` where needed for clustering/PCA/linear models).
3. **Phase 3 — Unsupervised PCA, Clustering & Anomaly Detection:**
   - Fix 2D/3D PCA visualization using stratified/full-train samples containing all 4 failure regimes.
   - Implement operating-state **Clustering** (K-Means / GMM with Silhouette analysis) and **Anomaly Detection** (Isolation Forest, PCA reconstruction error / One-Class SVM) trained strictly on normal data—testing generalization on Failure #4.
4. **Phase 4 — Rigorous Supervised Modeling, Early-Warning & RUL Feasibility:**
   - Define and compare both (a) **Failure-State Classification** and (b) **Early-Warning Horizon Target** (e.g., 30-min/60-min pre-failure window).
   - Train & tune Logistic Regression, Random Forest, XGBoost, and LightGBM using chronological CV (`TimeSeriesSplit` / leave-one-failure-event-out CV across F1/F2/F3) and evaluate **all** models consistently on `X_test` (Confusion Matrix, Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, plus event/episode-level false-alarm rate).
   - Conduct RUL regression feasibility experiment (on fixed `RUL_hours` / health index) and document findings honestly.
   - Persist verified production model bundle (`model.joblib`, `preprocessor.joblib`, `model_metadata.json`).
5. **Phase 5 — Deployment: FastAPI Backend & Web Dashboard:**
   - Build FastAPI inference service (`/health`, `/predict`, `/predict/batch`, `/model-info`) with Pydantic validation and preprocessing integration.
   - Build Streamlit web interface for live telemetry replay, failure/early-warning alerts, sensor diagnostics, clustering/PCA visualization, and reliability/ethical disclaimers.
6. **Phase 6 — Automated Testing, Documentation & Viva Preparation:**
   - Add `pytest` suite (data checks, preprocessing, leakage checks, model inference, FastAPI endpoints).
   - Finalize `README.md`, deployment guide, reliability/ethics analysis, and presentation/viva documentation.

---

## 9. Exact Files That Will Need Modification (and New Files to Create)

### Existing Files to Modify (Only After Approval)
- `metroguard_ai/MetroGuard_AI_Person1_Data_Preprocessing.ipynb` — Add `mode`, `skewness`, `kurtosis`; fix `RUL_hours` calculation; fix 2D PCA sampling (`[:50000]` -> balanced/full sample); add gap-aware rolling/lag & split-boundary handling; add explicit file export cells (`to_csv`, `savefig`); execute cleanly. (Also update/sync copy in `metroguard_ai/MetroGuard_AI_Person1_Output/` or remove redundant copy).
- `MetroGuard_AI_Model_Training_ipynb.ipynb` — Replace Colab `/content/...` paths with local/configurable paths; remove calendar-feature leakage; evaluate **all** models (Logistic Regression, Random Forest, XGBoost, LightGBM, Anomaly Detectors) on `X_test` with full metrics including `ROC-AUC`; add hyperparameter tuning with chronological CV; add Clustering, Anomaly Detection, Early-Warning target comparison, and RUL feasibility experiment; save a verified, production-ready model artifact.
- `metroguard_ai/MetroGuard_AI_Person1_Output/*` (regenerated outputs: `cleaned_dataset.csv`, `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, `preprocessing_pipeline.joblib`, `feature_names.txt`, `dataset_summary.txt`, `feature_engineering_report.txt`, `pca_results.csv`, `plots/*.png` if preprocessing is updated).

### New Files / Modules to Create (Only After Approval)
- `requirements.txt` — Reproducible Python dependencies.
- `src/preprocessing.py` / `src/features.py` — Reusable, tested feature engineering & preprocessing module shared between training and API deployment.
- `src/train.py` / `src/evaluate.py` — Reproducible training, tuning, clustering, anomaly detection, and evaluation scripts.
- `models/` (e.g., `models/metroguard_model.joblib`, `models/preprocessing_pipeline.joblib`, `models/model_metadata.json`) — Saved production model & metadata.
- `api/main.py` (and `api/schemas.py`) — FastAPI REST service for real-time and batch inference.
- `app/dashboard.py` — Interactive web application (Streamlit) for predictive maintenance monitoring.
- `tests/` (`test_preprocessing.py`, `test_model.py`, `test_api.py`) — Automated `pytest` test suite.
- `documentation/` (`README.md`, `ARCHITECTURE.md`, `DEPLOYMENT_AND_ETHICS.md`, `PRESENTATION_VIVA_GUIDE.md`) — Project, cloud deployment, reliability/ethical considerations, and presentation documentation.

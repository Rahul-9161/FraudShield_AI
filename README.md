# FraudShield AI

End-to-end credit card fraud detection and MLOps system covering dataset validation, chronological splitting, imbalanced model comparison, business-cost threshold optimization, MLflow experiment tracking, FastAPI inference, optimized Docker containerization, Prometheus/Grafana observability, and GitHub Actions CI.

## Problem Statement & Project Overview

Credit card fraud is an extreme rare-event classification problem (`0.1727%` positive class in the European Credit Card Fraud dataset). Optimizing raw accuracy is misleading because predicting "legitimate" for every transaction yields `99.83%` accuracy while missing 100% of fraud. FraudShield AI addresses this with leakage-free chronological splitting, **PR-AUC**-driven model selection, asymmetric cost-sensitive threshold tuning, reproducible local MLflow tracking, a strict-schema FastAPI scoring service, a minimal inference-only Docker image (`165 MB` compressed), Prometheus/Grafana monitoring, and automated CI verification.

## Technology Stack

- **Language & Core Data:** Python `3.11`, NumPy, Pandas, SciPy, Joblib
- **ML & Experiment Tracking:** Scikit-learn, XGBoost (training only, lazily imported), MLflow
- **EDA & Visualization:** Matplotlib, Seaborn
- **API Serving & Validation:** FastAPI, Uvicorn, Pydantic
- **Containerization & Orchestration:** Docker (`python:3.11-slim`), Docker Compose
- **Monitoring & Observability:** `prometheus-client`, Prometheus, Grafana
- **Testing, Quality & CI:** Pytest, HTTPX, Ruff, GitHub Actions

## Architecture Overview

```mermaid
flowchart LR
    D["Raw Dataset<br/>(data/raw/creditcard.csv)"] --> V["Validation<br/>(data_validation.py)"]
    V --> P["Preprocessing<br/>(data_preprocessing.py)"]
    P --> S["Chronological Split<br/>(70% / 15% / 15%)"]
    S --> T["Model Training<br/>(LR, RF, XGBoost)"]
    T --> E["Validation Evaluation<br/>(PR-AUC / ROC-AUC)"]
    E --> O["Threshold Optimization<br/>(threshold_optimization.py)"]
    E --> M["MLflow Tracking<br/>(experiment_tracking.py)"]
    O --> M
    O --> A["Saved Model Artifacts<br/>(artifacts/)"]
    A --> F["FastAPI Inference<br/>(api.py: /, /health, /predict, /metrics)"]
    F --> K["Docker Image<br/>(fraudshield-api:latest)"]
    K --> PR["Prometheus<br/>(Scrape /metrics)"]
    PR --> GR["Grafana Dashboard<br/>(6 Provisioned Panels)"]

    GH["GitHub Actions CI<br/>(.github/workflows/ci.yml)"] -. "Ruff + Pytest + Compose Check +<br/>Synthetic Docker Smoke Test" .-> K
```

## Project Structure

```text
FraudShield-AI/
├── .github/workflows/ci.yml             # GitHub Actions CI pipeline
├── artifacts/                           # Local Git-ignored model & threshold artifacts
├── data/raw/creditcard.csv              # Local Git-ignored raw dataset
├── grafana/
│   ├── dashboards/fraudshield_overview.json
│   └── provisioning/                    # Auto-provisioned datasource & dashboard
├── mlruns/                              # Local Git-ignored MLflow tracking store
├── notebooks/01_dataset_exploration.ipynb
├── src/fraudshield/
│   ├── __init__.py
│   ├── data_validation.py               # Phase 2 schema & quality checks
│   ├── data_preprocessing.py            # Phase 3 chronological split & scaling
│   ├── model_training.py                # Phase 4 LR, RF, XGBoost training & selection
│   ├── threshold_optimization.py        # Phase 5 cost optimization & calibration check
│   ├── experiment_tracking.py           # Phase 6 local MLflow logging
│   └── api.py                           # Phase 7 & 9 FastAPI inference + /metrics
├── tests/                               # 85 automated unit & API tests
├── .dockerignore
├── .gitattributes
├── .gitignore
├── Dockerfile                           # Inference-only container (no XGBoost/MLflow)
├── docker-compose.yml                   # Local API + Prometheus + Grafana stack
├── prometheus.yml                       # Prometheus scrape config
├── requirements-inference.txt           # Minimal runtime inference dependencies
├── requirements.txt                     # Inference + training/EDA/MLflow dependencies
└── requirements-dev.txt                 # Complete dev & test dependencies
```

## Python Environment Setup (Windows PowerShell)

Create and activate the virtual environment explicitly with Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

Expected output: `Python 3.11.9`

## Dependency Installation

With `.venv` activated, install full development/training or inference-only dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

- Inference-only runtime: `pip install -r requirements-inference.txt`
- Training + EDA + MLflow + inference: `pip install -r requirements.txt`
- Full development + testing: `pip install -r requirements-dev.txt`

## End-to-End Commands (Windows PowerShell)

With `.venv` activated from the project root (and `data/raw/creditcard.csv` present for steps 1–4):

```powershell
# Enable src/ package discovery for this PowerShell session
$env:PYTHONPATH = "src"

# 1. Validate raw dataset
python -m fraudshield.data_validation

# 2. Verify chronological splitting & scaling
python -m fraudshield.data_preprocessing

# 3. Train & compare models on validation data (saves provisional model)
python -m fraudshield.model_training

# 4. Run threshold & business-cost optimization (saves threshold metadata)
python -m fraudshield.threshold_optimization

# 5. Log Phase 4 & 5 experiments to local MLflow (mlruns/)
python -m fraudshield.experiment_tracking

# 6. Run full test & lint checks
pytest -q
ruff check .
ruff format --check .
```

## Current Development Status

**Phases 0–10 Complete (Local End-to-End ML Pipeline, API, Docker, Monitoring & GitHub Actions CI).**

Dataset validation, EDA, chronological preprocessing, model comparison, threshold optimization, MLflow tracking, FastAPI serving, inference-only Docker packaging, Prometheus/Grafana monitoring, and GitHub Actions CI are implemented and verified. Cloud deployment, automated retraining, drift detection, and live ground-truth feedback remain future enhancements.

## Phase 2 — Dataset Validation & Exploratory Data Analysis

Implemented reusable dataset validation ([`src/fraudshield/data_validation.py`](src/fraudshield/data_validation.py)), unit tests ([`tests/test_data_validation.py`](tests/test_data_validation.py)), and exploratory analysis ([`notebooks/01_dataset_exploration.ipynb`](notebooks/01_dataset_exploration.ipynb)).

- **Dataset Source:** [Kaggle — Credit Card Fraud Detection (ULB Machine Learning Group)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Dataset Location:** `data/raw/creditcard.csv` (read-only, Git-ignored)
- **Dimensions:** `284,807` rows x `31` columns (`Time`, `V1`–`V28`, `Amount`, `Class`; `30` `float64` features, `1` `int64` target)
- **Class Distribution:** `284,315` legitimate (`0`) and `492` fraudulent (`1`) transactions
- **Fraud Percentage & Imbalance Ratio:** `0.1727%` fraudulent (`577.88:1` legitimate-to-fraud ratio)
- **Missing & Infinite Values:** `0` missing values, `0` infinite values, `0` negative `Amount` values
- **Duplicate Rows:** `1,081` extra duplicate rows (`1,854` total rows across `773` repeated patterns: `1,062` extra legitimate rows and `19` extra fraudulent rows), reported without silent mutation of the raw CSV
- **Key EDA Observations:**
  - `Amount` is strongly right-skewed (`skew = 16.9777`); fraud has a higher mean (`122.21` vs `88.29`) but lower median (`9.25` vs `22.00`), with `181` frauds `<= 1.00` (including `27` zero-amount transactions).
  - `Time` increases monotonically from `0` to `172,792` seconds (`48.00` hours) with diurnal volume cycles, non-stationary fraud rates (`0.1941%` on Day 1 vs `0.1507%` on Day 2; peak `2.0548%` in Hour 26), and short-interval fraud bursts (`82` frauds within `<= 10s` of the prior fraud).
  - `V1`–`V28` behave as orthogonal PCA components (near-zero means, strictly decreasing standard deviations from `1.9587` to `0.3301`, max pairwise `|r| = 2.32e-14`); strongest linear correlations with `Class` are `V17` (`-0.3265`), `V14` (`-0.3025`), `V12` (`-0.2606`), `V10` (`-0.2169`), `V11` (`+0.1549`), and `V4` (`+0.1334`).
- **Recommended Splitting Strategy:** **Timestamp-snapped chronological splitting (`70%` train / `15%` validation / `15%` test)** ordered by `Time`. Snapping boundaries at unique timestamps (`Time <= 132,928` train [`199,364` rows, `384` frauds], `132,929 <= Time <= 151,328` validation [`42,722` rows, `56` frauds], `Time >= 151,329` test [`42,721` rows, `52` frauds]) prevents equal-timestamp boundary crossings (`151,328.0s`), prevents exact duplicate and short-interval burst leakage across splits, and reflects real-world past-to-future scoring under temporal shift. No split files are created in Phase 2.

## Phase 3 — Chronological Splitting & Leakage-Safe Preprocessing

Implemented reproducible chronological splitting and leakage-safe preprocessing in [`src/fraudshield/data_preprocessing.py`](src/fraudshield/data_preprocessing.py) with unit tests in [`tests/test_data_preprocessing.py`](tests/test_data_preprocessing.py).

- **Chronological Split Strategy (`70% / 15% / 15%`):**
  - **Training:** `199,364` rows (`Time`: `0`–`132,928s`), `384` frauds (`0.1926%`)
  - **Validation:** `42,722` rows (`Time`: `132,929`–`151,328s`), `56` frauds (`0.1311%`)
  - **Test:** `42,721` rows (`Time`: `151,329`–`172,792s`), `52` frauds (`0.1217%`)
  - **Boundary Handling:** Boundaries are snapped with `np.searchsorted(..., side="right")` so equal-timestamp groups never split across datasets (`train.Time.max() < val.Time.min() < test.Time.min()`), preserving all `284,807` rows without omissions or repetitions.
- **Feature-Target Separation:** `Class` is separated into `y` (`y_train`, `y_val`, `y_test`) and excluded from `X` (`30` candidate features: `Time`, `V1`–`V28`, `Amount`), with index alignment verified and `Time` retained for Phase 4 evaluation.
- **Duplicate Retention Policy:** All `1,081` exact 31-column duplicate rows (`716` in train, `182` in validation, `183` in test; `0` crossing split boundaries) are retained to preserve real-world frequency distributions, because exact duplicates share identical timestamps (prevented from crossing timestamp-snapped boundaries) and feature-identical records at different timestamps (`9,144` rows ignoring `Time`) may represent legitimate repeated transactions.
- **Numerical Preprocessing & Leakage Prevention:**
  - Pre-preprocessing readiness checks fail loudly on unexpected missing, infinite, or non-numeric values without silent imputation/deletion, and high-value `Amount` outliers (`max = 25,691.16`, `9` frauds `> 1,000`) are preserved as fraud-relevant signal.
  - Provides both **unscaled splits** (`X_train`, `X_val`, `X_test`) for tree-based models (Random Forest, XGBoost) and **`StandardScaler`-scaled splits** (`X_train_scaled`, `X_val_scaled`, `X_test_scaled`) for linear models (Logistic Regression), with `StandardScaler` fitted **only** on `X_train` (`199,364` samples) and reused to transform validation/test while preserving feature names, column order, and finiteness. No SMOTE/resampling or model training is performed in Phase 3.

## Phase 4 — Model Development, Validation Comparison & Provisional Selection

Implemented baseline and tree-based fraud detection models in [`src/fraudshield/model_training.py`](src/fraudshield/model_training.py) with unit tests in [`tests/test_model_training.py`](tests/test_model_training.py), and added `xgboost>=2.1.0,<3.1.0` to [`requirements.txt`](requirements.txt).

- **Algorithms Compared:**
  - **Logistic Regression (Baseline, scaled features):** Simple, fast, interpretable linear benchmark (`class_weight="balanced"`, `max_iter=1000`, `random_state=42`).
  - **Random Forest (unscaled features):** Bagged non-linear ensemble (`n_estimators=100`, `max_depth=12`, `min_samples_leaf=5`, `class_weight="balanced"`, `random_state=42`).
  - **XGBoost (unscaled features):** Gradient-boosted trees (`n_estimators=200`, `max_depth=5`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `scale_pos_weight=518.1771` from `198,980 / 384` training labels, `eval_metric="aucpr"`, `random_state=42`).
- **Imbalance & Metric Strategy:** Imbalance is handled via training-only class/positive weighting without SMOTE. Models are ranked primarily by **validation PR-AUC** (which focuses on precision-recall performance for the rare `0.1311%` validation positive class, unlike ROC-AUC which can look optimistically high due to `42,666` negatives). Precision, recall, F1, and confusion matrices use the temporary `0.5` probability threshold (not yet optimized).
- **Actual Validation Results (`42,722` rows, `56` frauds; threshold = `0.5` temporary):**

| Model | Features | Train Time (s) | ROC-AUC | PR-AUC | Precision@0.5 | Recall@0.5 | F1@0.5 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Random Forest | unscaled | `20.069` | `0.972500` | **`0.871401`** | `1.000000` | `0.750000` | `0.857143` | `[[42666, 0], [14, 42]]` |
| XGBoost | unscaled | `4.242` | `0.987499` | `0.845037` | `0.977273` | `0.767857` | `0.860000` | `[[42665, 1], [13, 43]]` |
| Logistic Regression | scaled | `0.834` | `0.982762` | `0.839355` | `0.053007` | `0.928571` | `0.100289` | `[[41737, 929], [4, 52]]` |

- **Provisional Model Selection:** **Random Forest** (`unscaled` features) is selected provisionally because it achieved the highest validation **PR-AUC (`0.871401`)**, beating XGBoost (`0.845037`) by `+0.0264` and Logistic Regression (`0.839355`) by `+0.0320`, while keeping false positives at `0` at the temporary `0.5` threshold (and remaining simpler than boosted ensembles; note XGBoost achieved higher ROC-AUC `0.987499` and faster training `4.242s`, so Phase 5 threshold/cost optimization will be critical). Persisted to Git-ignored `artifacts/provisional_model.joblib` and `artifacts/provisional_model_metadata.json`.
- **Test Set Integrity:** `X_test`, `X_test_scaled`, and `y_test` remain completely untouched and un-evaluated in Phase 4.

## Phase 5 — Threshold Optimization, Business-Cost Analysis & Calibration Assessment

Implemented validation-only threshold evaluation, normalized business-cost optimization, sensitivity analysis, and calibration assessment in [`src/fraudshield/threshold_optimization.py`](src/fraudshield/threshold_optimization.py) with unit tests in [`tests/test_threshold_optimization.py`](tests/test_threshold_optimization.py).

- **Why Threshold Optimization Is Needed:** The default `0.50` probability threshold assumes equal error costs and balanced priors, missing `14` of `56` validation frauds (`75.00%` recall). Because fraud detection has asymmetric error impacts, the decision cutoff should balance missed fraud (**False Negatives, FN**) against unnecessary fraud alerts (**False Positives, FP**).
- **Hypothetical Business-Cost Model:** `Total Cost = (FP × FP_Cost) + (FN × FN_Cost)` using normalized hypothetical cost units (illustrative baseline: `FP_Cost = 1`, `FN_Cost = 10` units; these do **not** represent real banking economics or measured currency losses).
- **Default vs. Optimized Validation Results (`42,722` validation rows, `56` frauds; `1:10` FP:FN cost):**

| Threshold | TP | FP | FN | TN | Precision | Recall | F1 | Total Cost (Units) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.50` (Default) | `42` | `0` | `14` | `42,666` | `1.0000` | `0.7500` | `0.8571` | `140.00` |
| **`0.25` (Selected)** | **`47`** | **`5`** | **`9`** | **`42,661`** | **`0.9038`** | **`0.8393`** | **`0.8704`** | **`95.00`** |

  - Selecting `0.25` reduces total normalized validation cost by **`45.00` units** (`32.14%`), catching `5` additional frauds at the trade-off of `5` false alerts (`0.0117%` FPR).
- **Cost Sensitivity Analysis (`0.01`–`0.99` grid):**
  - `2:1` FN:FP → optimal threshold `0.25` (`Total Cost = 23.0`, `TP=47, FP=5, FN=9`)
  - `5:1` FN:FP → optimal threshold `0.25` (`Total Cost = 50.0`, `TP=47, FP=5, FN=9`)
  - `10:1` FN:FP → optimal threshold `0.25` (`Total Cost = 95.0`, `TP=47, FP=5, FN=9`)
  - `20:1` FN:FP → optimal threshold `0.13` (`Total Cost = 167.0`, `TP=50, FP=47, FN=6`)
- **Calibration Assessment & Decision:** Validation **Brier score = `0.000410`** (vs. `0.001309` base-rate Brier) and **Log loss = `0.005608`**, with `100%` observed precision for predictions `>= 0.50`. Original uncalibrated Random Forest probabilities were **retained** (`calibration_used: false`) because monotonic post-hoc calibration does not alter ranking or achievable cost-optimal `(FP, FN)` operating points while avoiding extra complexity or duplicate model artifacts.
- **Persistence & Test-Set Isolation:** Selected threshold and full metadata are saved in Git-ignored `artifacts/threshold_metadata.json`, leaving `artifacts/provisional_model.joblib` and `data/raw/creditcard.csv` unchanged. The test split (`42,721` rows) remains completely untouched and un-evaluated in Phase 5.

## Phase 6 — MLflow Experiment Tracking

Implemented local experiment tracking in [`src/fraudshield/experiment_tracking.py`](src/fraudshield/experiment_tracking.py) with isolated unit tests in [`tests/test_experiment_tracking.py`](tests/test_experiment_tracking.py), and added `mlflow>=2.18.0,<2.23.0` to [`requirements.txt`](requirements.txt).

- **Why MLflow Is Used:** Records model parameters, validation metrics, tags, threshold-optimization results, and model/metadata artifacts in a reproducible local tracking store so model comparisons and operating-threshold decisions can be audited without retraining or overwriting existing artifacts.
- **Tracking Configuration & Experiment:**
  - **Local tracking directory:** `mlruns/` (Git-ignored via `.gitignore`)
  - **Experiment name:** `FraudShield-AI`
- **Tracked Runs:**
  1. `logistic-regression` — Phase 4 scaled linear baseline (`val_pr_auc=0.839355`, `val_roc_auc=0.982762`, `training_time_seconds=0.834`)
  2. `random-forest` — Phase 4 selected provisional model (`selected_model=true`, `val_pr_auc=0.871401`, `val_roc_auc=0.972500`, logs `provisional_model.joblib` and `provisional_model_metadata.json`)
  3. `xgboost` — Phase 4 gradient-boosted baseline (`scale_pos_weight=518.177083`, `val_pr_auc=0.845037`, `val_roc_auc=0.987499`, `training_time_seconds=4.242`)
  4. `selected-model-threshold-optimization` — Phase 5 cost optimization & calibration decision (`selected_threshold=0.25`, `fp_cost_unit=1.0`, `fn_cost_unit=10.0` hypothetical normalized units, `val_total_cost=95.0`, sensitivity scenarios `2:1`–`20:1`, `calibration_used=false`, logs `threshold_metadata.json` and model artifacts)
- **Launching the MLflow UI (Windows PowerShell):**
  From the project root with `.venv` activated:

  ```powershell
  .\.venv\Scripts\Activate.ps1
  mlflow ui --backend-store-uri ./mlruns --port 5000
  ```

  Then open `http://127.0.0.1:5000` in your browser, select the `FraudShield-AI` experiment to compare runs side-by-side by `val_pr_auc` / `val_roc_auc` / `val_total_cost`, and click any run's **Artifacts** tab to inspect `model_artifacts/` and `threshold_artifacts/`.
- **Test-Set Isolation:** All tracked runs record `test_set_evaluated=false`; no test data is accessed or evaluated in Phase 6.

## Phase 7 — FastAPI Inference Service

Implemented a local REST inference service in [`src/fraudshield/api.py`](src/fraudshield/api.py) with API unit tests in [`tests/test_api.py`](tests/test_api.py), and declared `fastapi`, `uvicorn`, `pydantic` (runtime) and `httpx` (dev/test) dependencies.

- **Purpose & Architecture:** Loads the approved Phase 4 model bundle (`artifacts/provisional_model.joblib`, unscaled `RandomForestClassifier`, `scaler=None`) and Phase 5 threshold configuration (`artifacts/threshold_metadata.json`, `selected_threshold=0.25`) once at application startup via FastAPI `lifespan`, validates incoming 30-feature JSON payloads (`Time`, `V1`–`V28`, `Amount`; rejecting missing/extra fields, `Class`, strings, booleans, `NaN`/`Inf`, and negative `Time`/`Amount`), extracts class-`1` probability in a single `predict_proba()` call, and applies the inclusive `>= 0.25` threshold (`FRAUD` vs. `LEGITIMATE`).
- **Why Threshold `0.25` Is Used:** Loaded dynamically from `artifacts/threshold_metadata.json`, `0.25` was selected in Phase 5 on validation data under the illustrative `1:10` FP:FN cost ratio (vs. `0.50`, which missed more validation frauds). *Note: This service is for local development/testing and is not yet production-deployed.*
- **Available Endpoints:**
  - `GET /` — Application name, status, and version.
  - `GET /health` — Readiness status, model loading status, model name, and threshold availability (`503` if artifacts failed to load).
  - `POST /predict` — Scores a single 30-feature transaction and returns `fraud_probability`, `threshold`, `prediction`, and `model_name`.
- **Starting the API Locally (Windows PowerShell):**

  ```powershell
  .\.venv\Scripts\Activate.ps1
  $env:PYTHONPATH = "src"
  uvicorn fraudshield.api:app --host 127.0.0.1 --port 8000
  ```

- **Interactive API Docs:** Open `http://127.0.0.1:8000/docs` (Swagger UI) or `http://127.0.0.1:8000/redoc`.
- **Illustrative Example Request (dummy values) & Response:**

  ```powershell
  $body = @{
    Time = 120.0; Amount = 49.95
    V1 = 0.1; V2 = -0.2; V3 = 0.3; V4 = -0.1; V5 = 0.05; V6 = 0.0; V7 = 0.1
    V8 = -0.05; V9 = 0.2; V10 = -0.1; V11 = 0.0; V12 = 0.15; V13 = -0.05; V14 = 0.0
    V15 = 0.1; V16 = -0.1; V17 = 0.05; V18 = 0.0; V19 = -0.02; V20 = 0.03; V21 = 0.0
    V22 = 0.01; V23 = -0.01; V24 = 0.02; V25 = 0.0; V26 = -0.03; V27 = 0.01; V28 = 0.0
  } | ConvertTo-Json
  Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
  ```

  Illustrative response format *(example numbers only, not a real transaction outcome)*:

  ```json
  {
    "fraud_probability": 0.01,
    "threshold": 0.25,
    "prediction": "LEGITIMATE",
    "model_name": "random_forest"
  }
  ```

## Phase 8 — Docker Containerization

Containerized the FastAPI inference service in [`Dockerfile`](Dockerfile) with build exclusions in [`.dockerignore`](.dockerignore) and environment-configurable artifact loading (`FRAUDSHIELD_ARTIFACTS_DIR`) in [`src/fraudshield/api.py`](src/fraudshield/api.py).

- **Purpose & Design:** Packages only the Python `3.11-slim` runtime, `src/fraudshield/`, and the approved artifacts (`artifacts/provisional_model.joblib` and `artifacts/threshold_metadata.json`) under non-root user `appuser`, while excluding `data/raw/creditcard.csv`, `.venv/`, `mlruns/`, `tests/`, `notebooks/`, and development tools (`pytest`, `ruff`, `mlflow`, `matplotlib`, `seaborn`).
- **Build Docker Image (PowerShell):**

  ```powershell
  docker build -t fraudshield-api:latest .
  ```

- **Run Container Locally (PowerShell):**

  ```powershell
  docker run -d --name fraudshield-container -p 127.0.0.1:8000:8000 fraudshield-api:latest
  ```

- **Access Endpoints:**
  - Base URL: `http://127.0.0.1:8000`
  - Health Check (verifies model & `0.25` threshold readiness): `GET http://127.0.0.1:8000/health`
  - Prediction: `POST http://127.0.0.1:8000/predict`
  - Interactive Docs: `http://127.0.0.1:8000/docs`
- **Inspect Container Status & Logs (PowerShell):**

  ```powershell
  docker ps --filter "name=fraudshield-container"
  docker inspect --format "{{.State.Status}} / {{.State.Health.Status}}" fraudshield-container
  docker logs fraudshield-container
  ```

- **Stop and Remove Container (PowerShell):**

  ```powershell
  docker stop fraudshield-container
  docker rm fraudshield-container
  ```

*Note: Containerization is verified locally on Docker Desktop and does not include Docker Compose, monitoring stacks, or cloud deployment.*

## Phase 9 — Monitoring & Observability (Prometheus & Grafana)

Added lightweight operational and prediction-behavior observability across [`src/fraudshield/api.py`](src/fraudshield/api.py), [`prometheus.yml`](prometheus.yml), [`docker-compose.yml`](docker-compose.yml), and Grafana provisioning (`grafana/`).

- **Architecture & Components:**
  - **FastAPI (`api`, `127.0.0.1:8000`):** Exposes `GET /metrics` in Prometheus text format using `prometheus-client` (`CollectorRegistry`) without self-instrumenting `/metrics`.
  - **Prometheus (`prometheus`, `127.0.0.1:9090`):** Scrapes `http://api:8000/metrics` every `15s` (job `fraudshield-api`) and stores metrics in named volume `prometheus_data`.
  - **Grafana (`grafana`, `127.0.0.1:3000`):** Auto-provisions the Prometheus datasource (`grafana/provisioning/datasources/prometheus.yml`) and 6-panel overview dashboard (`grafana/dashboards/fraudshield_overview.json`), persisting state in named volume `grafana_data`.
- **Implemented Metrics:**
  - `http_requests_total{method,endpoint,status_code}` — Total HTTP requests using normalized route paths (`unmatched` for 404s; no high-cardinality IDs/IPs).
  - `http_request_duration_seconds{method,endpoint}` — Request latency histogram (`0.005s`–`5.0s` buckets).
  - `fraudshield_predictions_total{prediction}` — Successful prediction counts (`FRAUD` vs. `LEGITIMATE`; never incremented on `422`/`500`/`503`).
  - `fraudshield_prediction_probability` — Histogram of predicted fraud probabilities (`0.05`–`1.0` buckets, including `0.25` threshold boundary).
- **Dashboard PromQL Queries:**
  - API Request Rate: `sum by (endpoint) (rate(http_requests_total[1m]))`
  - HTTP Status Distribution: `sum by (status_code) (http_requests_total)`
  - API Latency (Avg & p95): `sum(rate(http_request_duration_seconds_sum[2m])) / clamp_min(sum(rate(http_request_duration_seconds_count[2m])), 1e-9)` and `histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket[2m])))`
  - Prediction Distribution: `sum by (prediction) (fraudshield_predictions_total)`
  - Fraud Prediction Rate (%): `100 * sum(fraudshield_predictions_total{prediction="FRAUD"}) / clamp_min(sum(fraudshield_predictions_total), 1)`
  - Prediction Probability Distribution: `sum by (le) (fraudshield_prediction_probability_bucket)`
- **Running the Monitoring Stack (Windows PowerShell):**
  Set `GRAFANA_ADMIN_PASSWORD` in your shell first (never commit passwords or `.env` files):

  ```powershell
  $env:GRAFANA_ADMIN_PASSWORD = "<choose-a-strong-password>"
  docker compose up -d --build
  ```

- **Monitoring URLs:**
  - API Metrics: `http://127.0.0.1:8000/metrics`
  - Prometheus UI & Targets: `http://127.0.0.1:9090`
  - Grafana UI (`admin` / `$env:GRAFANA_ADMIN_PASSWORD`): `http://127.0.0.1:3000`
- **Inspecting & Stopping the Stack (PowerShell):**

  ```powershell
  docker compose ps
  docker compose logs -f
  docker compose down
  ```

  *(Use `docker compose down` without `-v` to preserve `prometheus_data` and `grafana_data` volumes.)*
- **ML Monitoring Limitations:** Because FraudShield AI does not yet receive live ground-truth transaction outcome labels (`Class`), this monitoring stack observes **operational health and prediction/score behavior only**. It does **not** measure live accuracy, precision, recall, confirmed fraud loss prevention, or verified data/concept drift; genuine model performance monitoring requires delayed ground-truth label feedback.

## Phase 10 — Continuous Integration (GitHub Actions)

Added an automated GitHub Actions CI workflow in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) alongside focused import-isolation and monitoring-config tests in [`tests/test_api.py`](tests/test_api.py).

- **When CI Runs:** Triggered automatically on `push` and `pull_request` events targeting `main` or `master`.
- **What the CI Workflow Validates:**
  1. Checks out the repository and sets up Python `3.11` with pip caching.
  2. Installs `requirements-dev.txt` (inheriting `requirements.txt` and `requirements-inference.txt`) and runs `python -m pip check` plus `xgboost`/`mlflow` availability checks.
  3. Enforces code quality via `ruff check .` and `ruff format --check .`.
  4. Runs the complete `pytest -q` suite.
  5. Validates `docker-compose.yml` syntax via `docker compose config -q` using a temporary non-secret `GRAFANA_ADMIN_PASSWORD=ci-validation-only`.
  6. Generates temporary, runner-only synthetic artifacts, builds `fraudshield-api:latest`, confirms `xgboost`/`mlflow`/`pytest`/`ruff`/`nvidia-nccl-cu12` are absent from the inference image, and smoke-tests `/`, `/health`, `/metrics`, valid `POST /predict` (`threshold == 0.25`), and invalid `POST /predict` (`422`).
- **Why Synthetic Artifacts Are Used in CI:** Real model artifacts (`artifacts/`) and raw datasets (`data/`) are intentionally Git-ignored. Generating a tiny synthetic `RandomForestClassifier` bundle inside the temporary runner workspace lets CI verify Docker image assembly and API contract behavior without committing large binary models or data. These synthetic CI artifacts are **never** used for model evaluation and do **not** represent real model performance.
- **Inspecting GitHub Actions Results:** Once pushed to GitHub, open the repository's **Actions** tab and select the **FraudShield AI CI** workflow run to inspect per-step logs and status checks.
- **Why No Cloud Deployment Is Configured:** No cloud target or deployment credentials have been defined or provisioned for FraudShield AI yet; Phase 10 focuses strictly on repeatable Continuous Integration.

## Known Limitations & Scope Boundaries

1. **Dataset Limitations:**
   - Contains `284,807` transactions (`492` frauds, `~0.1727%`) covering roughly `48` hours.
   - `V1`–`V28` are already PCA-transformed; original cardholder identities, merchant identities, and calendar dates are unavailable, so customer-level or merchant-level fraud patterns cannot be inferred.
   - `1,081` extra exact duplicate rows were retained because their provenance (genuine retries vs. logging duplicates) cannot be established; chronological splitting (`70/15/15`) preserves temporal order.
2. **Model Generalization Limitations:**
   - Candidate models were compared on validation data (`RandomForestClassifier` selected via validation PR-AUC = `0.871401`), and threshold `0.25` was optimized on validation data, while the held-out test set (`42,721` rows, `52` frauds) remained isolated during selection and thresholding.
   - Because the dataset spans a limited historical window and no external banking dataset validation has been performed, real-world fraud performance on other populations may differ and is not guaranteed.
3. **Business-Cost Assumptions:**
   - Threshold `0.25` was selected on validation data using **hypothetical normalized cost units** (`FP Cost = 1`, `FN Cost = 10`).
   - The observed `~32.14%` reduction in normalized validation cost (`140.0` → `95.0` units) is an experimental trade-off metric, **not** measured real-world banking or currency savings.
4. **Production Ground-Truth Monitoring (Not Implemented):**
   - Prometheus currently tracks HTTP request counts, request duration, `FRAUD`/`LEGITIMATE` prediction counts, and probability distribution only.
   - It does **not** measure actual production precision, recall, F1, accuracy, false-positive rate, or false-negative rate because the service does not receive verified ground-truth transaction labels (`Class`). Calculating genuine production performance requires a trusted delayed transaction-outcome feedback mechanism.
5. **Data & Model Drift Detection (Not Implemented):**
   - Prediction probability histograms (`fraudshield_prediction_probability`) reflect model output distribution only and are **not** complete drift detection.
   - Distinct monitoring dimensions—(1) prediction distribution monitoring, (2) input feature drift detection, (3) prediction drift detection, and (4) model performance degradation monitoring—require reference training distributions, statistical drift tests, configurable thresholds, alerts, and ground-truth labels.
6. **Continuous Deployment & Cloud Hosting (Not Implemented):**
   - GitHub Actions CI validates code and builds/smoke-tests the inference container, and Docker Compose runs the API, Prometheus, and Grafana locally.
   - Automated Continuous Deployment (CD) and public cloud deployment (AWS/GCP/Azure/etc.) are not implemented because no deployment target or credentials are configured.
7. **Automated Model Retraining (Not Implemented):**
   - Training, MLflow tracking, model selection/artifact persistence, and FastAPI serving are implemented as modular offline/serving stages, without scheduled or automated retraining pipelines.

## Future Improvements

- **Continuous Deployment (CD) & Artifact Registry:** Publish versioned inference images and model artifacts to a registry and automate staged deployment after CI passes.
- **Ground-Truth Feedback & Drift Monitoring:** Integrate delayed chargeback/outcome labels to measure live precision/recall/F1, and compare incoming feature/prediction distributions against training reference baselines with statistical drift tests and alerting.
- **Automated Retraining Lifecycle:** Add scheduled/triggered retraining on newly labelled transactions with candidate vs. champion evaluation, approval gates, model replacement, and rollback support.
- **Public Cloud Deployment:** Host the containerized API and monitoring stack on a managed cloud environment with TLS, authentication, and secret management.

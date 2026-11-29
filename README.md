# SCSE3040 MLOps Mini Project --- Group G172

## Project: MP255 --- OPD Waiting Time (Surat)

- **Client:** Surat District Hospital (Out-Patient Department)
- **Problem Statement:** Predict OPD waiting time (`wait_min`) from patient token to doctor consultation.
- **Evaluation Metric:** MAE (Mean Absolute Error) in minutes.
- **Faculty:** Dr. Richa Sharma
- **Batch:** 29

---

## Group Members

| Enrolment No. | Name | GitHub Username | Role |
| :--- | :--- | :--- | :--- |
| **S24CSEU2867** | Retiksingh | retik898 | Data & Monitoring Lead |
| **S24CSEU0606** | NishikaUpadhyay | nishika841 | Model Lead & Repository Admin |
| **S24CSEU0571** | SupriyaSharma | Supriya0987sharma | Service & QA Lead |

---

## Repository Architecture

```
├── .dvc/                            # DVC initialization & tracking files
│   ├── config
│   └── .gitignore
├── .github/workflows/ci.yml         # CI pipeline running pytest on push
├── app/
│   ├── __init__.py
│   └── main.py                      # FastAPI inference service (POST /predict, GET /health)
├── data/
│   ├── raw/
│   │   ├── train.csv.dvc            # DVC tracked raw training dataset
│   │   ├── later.csv.dvc            # DVC tracked raw later dataset
│   │   ├── holdout_features.csv     # Final holdout features (250 records)
│   │   └── .gitignore
│   └── processed/                   # Cleaned datasets
├── k8s/
│   ├── deployment.yaml              # Kubernetes Deployment (mp255-api, 3 replicas)
│   └── service.yaml                 # Kubernetes Service (mp255-svc, port 80 -> 8000)
├── models/
│   └── model.joblib                 # Champion model artifact (Version 2)
├── predictions/
│   └── holdout_predictions.csv      # Output predictions on holdout_features.csv (250 rows)
├── reports/
│   └── findings.yaml                # Verified findings document
├── src/
│   └── mp255/
│       ├── __init__.py
│       ├── clean.py                 # Data cleaning pipeline
│       ├── config.py                # Config loader reading params.yaml safely
│       ├── data_check.py            # Automated audit for the 7 data anomalies
│       ├── monitoring.py            # PSI drift detection & slice-based error analysis
│       └── retrain.py               # Retraining v2 pipeline & champion promotion
├── tests/
│   ├── __init__.py
│   ├── conftest.py                  # Pytest synthetic data fixtures
│   ├── test_api.py                  # FastAPI TestClient endpoint & rule tests
│   ├── test_clean.py                # Data cleaning unit tests
│   ├── test_model.py                # Model inference tests
│   └── test_stage4.py               # Monitoring, drift, & holdout validation tests
├── .dockerignore
├── Dockerfile                       # Production container (python:3.12-slim)
├── findings.yaml                    # Official submission findings form
├── mlflow.db                        # Tracked MLflow SQLite database
├── params.yaml                      # Project parameters
├── pytest.ini                       # Pytest configuration
├── README.md                        # Project documentation
└── requirements.txt                 # Pinned dependencies
```

---

## Stage 1: Data Hunting & Anomaly Findings

Run the automated data check script:
```bash
python -m src.mp255.data_check
```

### Summary of Data Findings
1. **Duplicate Rows:** **Present** (52 duplicate rows detected in `train.csv`).
2. **Stuck Sensor:** **Present** (`avg_consult_min` stuck at `14.0` from `2026-05-03` to `2026-05-17`).
3. **Spelling Variants:** **Present** (`department` contains variants such as `'Pae.'`, `'Gen.'`, `' PAEDIATRICS'`; 3 true categories).
4. **Leaking Column:** **Absent** (No post-consultation target proxy columns present).
5. **Unit Mixup:** **Absent** (No unit discrepancies between hospital wings).
6. **Sentinel Value:** **Absent** (No sentinel numbers like -1 or 999).
7. **Target Typos:** **Absent** (All `wait_min` targets fall within normal range 19–136 min).

---

## Stage 2: Data Cleaning, MLflow Tracking & Model Registry

### 1. Data Cleaning Pipeline
Run the data cleaning pipeline:
```bash
python -m src.mp255.clean
```
- Drops 52 duplicate records.
- Filters out stuck sensor records during the corrupted date range (May 3–17, 2026).
- Maps all department spelling variants to 3 canonical categories (`General`, `Paediatrics`, `Orthopaedics`).
- Output: `data/processed/cleaned_train.csv` (918 cleaned rows from 1052 raw rows).

### 2. Model Training with MLflow Tracking
Run the model training pipeline:
```bash
python -m src.mp255.train
```
- **MLflow Tracking Backend:** `sqlite:///mlflow.db` (committed).
- **Mandatory Parameter:** `data_sha256` = `5cade7ba8609894419af93f243d68f9c6474b9c80f3508ceef35be01fd4aaacc`.
- Explored 3 candidate models:
  - **Ridge Regression (alpha=1.0):** Validation MAE = **`4.2515 min`** (Best Model)
  - **Gradient Boosting (n=100, lr=0.1):** Validation MAE = `4.8286 min`
  - **Random Forest (n=100):** Validation MAE = `5.8027 min`
- **Model Registry:** Best model registered as `mp255_opd_predictor` Version 1 with alias **`@champion`**.
- Artifact exported to `models/model.joblib`.

---

## Stage 3: FastAPI Inference Service, Docker & Kubernetes

### 1. Run the Prediction API Locally
Start the FastAPI server:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- **Health Check:** `GET /health` returns `{"status": "ok"}`.
- **Prediction Endpoint:** `POST /predict`.
- **Client Validation Rules:**
  - Rule 1: `patients_ahead > 150` rejected with HTTP 422.
  - Rule 2: `avg_consult_min < 2.0` rejected with HTTP 422.
- **Logging:** Structured JSON logs emitted to stdout per prediction.
- **Interactive Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs).

### 2. Containerization & Orchestration
- **Dockerfile:** Multi-stage build on `python:3.12-slim`, layer-cached dependencies, exposed port 8000.
- **Kubernetes Manifests:**
  - `k8s/deployment.yaml`: Deployment `mp255-api`, 3 replicas, readiness & liveness probes on `/health`.
  - `k8s/service.yaml`: Service `mp255-svc`, ClusterIP, port 80 forwarding to port 8000.
- **CI Pipeline:** `.github/workflows/ci.yml` runs full pytest suite on every push.

---

## Stage 4: Drift Monitoring, Retraining v2 & Holdout Predictions

### 1. Data Drift Monitoring (PSI)
Run the monitoring analysis:
```bash
python -m src.mp255.monitoring
```
- **Population Stability Index (PSI, 10 bins):**
  - `patients_ahead`: **`4.5141`** ➔ **`most_drifted_feature`** (Critical covariate drift).
  - `doctors_on_duty`: `0.0548`
  - `arrival_hour`: `0.0391`
  - `avg_consult_min`: `0.0559`
  - `lab_tests_pending`: `0.0204`
  - `distance_km`: `0.0422`
- **Slice-Based Error by Wing on `later.csv`:**
  - `Annexe`: `7.9760 min`
  - `Old Wing`: `8.6142 min`
  - `New Wing`: **`42.6623 min`** ➔ **`worst_served_group`**

### 2. Model Retraining v2 & Promotion Rule
Run the retraining pipeline:
```bash
python -m src.mp255.retrain
```
- Retrained on cleaned `train.csv` + first 70% of `later.csv` (1128 rows total).
- Evaluated on last 30% check set (90 rows):
  - **Model v1 MAE on check set:** `17.6994 min`
  - **Model v2 MAE on check set:** `11.4415 min`
  - **Relative Error Reduction:** **`35.36%`** (Threshold: `>= 15.0%`).
- **Client Promotion Decision:** **`promote`**
  - Registered as `mp255_opd_predictor` Version 2.
  - Alias **`@champion`** moved to Version 2.
  - Production artifact updated in `models/model.joblib`.

### 3. Final Holdout Predictions
- Predicted `data/raw/holdout_features.csv` using the `@champion` model.
- Exported to `predictions/holdout_predictions.csv` with exactly `record_id,prediction` (250 rows, zero null values).

---

## Running the Automated Test Suite

Run the full pytest suite (14 unit and integration tests):
```bash
python -m pytest -v
```
All 14 tests pass:
- `tests/test_api.py` (5 tests for `/health`, `/predict`, and validation rules)
- `tests/test_clean.py` (4 tests for deduplication, stuck sensor, and department normalization)
- `tests/test_model.py` (2 tests for champion model artifact loading and inference)
- `tests/test_stage4.py` (3 tests for PSI drift detection, holdout prediction schema, and findings completion)

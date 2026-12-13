# Compliant Credit Risk & Underwriting MLOps Engine

An end-to-end, leak-free Probability of Default (PD) modeling, economic profit optimization, regulatory compliance, and portfolio stress-testing platform built on **1,345,350** real-world LendingClub loans.

Instead of stopping at classification AUC, this engine connects calibrated default probabilities directly to unit-economic lending profit (**+$20.01M** out-of-time lift), Equal Credit Opportunity Act (ECOA) adverse-action reason codes (TreeSHAP), finite-sample uncertainty routing (MAPIE v1), algorithmic fairness auditing (Fairlearn), 100,000-path correlated tail-risk stress testing (Vasicek Gaussian Copula), PSI/KS drift detection, and sub-60 ms FastAPI inference.

---

## System Architecture

```text
+---------------------------------------------------------------------------------+
|                         1. ANTI-LEAKAGE DATA PIPELINE                           |
|  LendingClub Raw CSV (1.35M resolved loans)                                     |
|       |--> DuckDB SQL Filter (strip post-origination leakage columns)           |
|       |--> Strict Temporal Splits: Train (1.12M) | Val (169K) | OOT (56K)       |
|       +--> Polars Stateless Ratios + Sparse float32 Preprocessor (fit on Train) |
+---------------------------------------+-----------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
|                  2. MODELING, CALIBRATION & PROFIT OPTIMIZATION                 |
|  LogReg / LightGBM / XGBoost (fit on Train)                                     |
|       |--> Isotonic Probability Calibration (fit strictly on Val)               |
|       |--> MLflow Experiment Tracking & @champion Model Registry                |
|       +--> Cost-Sensitive Cutoff Sweep on Val (Margin=12%, LGD=60% -> PD<=0.16) |
+---------------------------------------+-----------------------------------------+
                                        |
                    +-------------------+-------------------+
                    v                                       v
+---------------------------------------+   +-------------------------------------+
|   3. COMPLIANCE & TAIL RISK ENGINE    |   |   4. SERVING & DRIFT MONITORING     |
|  - TreeSHAP Top-3 Reason Codes (ECOA) |   |  - FastAPI + MLflow @champion       |
|  - Fairlearn Income-Proxy Bias Audit  |   |  - Startup-Compiled NumPy Encoder   |
|  - MAPIE v1 Conformal Manual Review   |   |  - Native C++ XGBoost pred_contribs |
|  - 100k-Path Gaussian Copula VaR/CVaR |   |  - PSI / KS Drift Alerts (OOT)      |
+---------------------------------------+   |  - Docker Compose + pytest Suite    |
                                            +-------------------------------------+
```

---

## Benchmarks & Key Results (Out-of-Time Evaluation)

### 1. Model Discrimination & Calibration (`Train -> Val -> OOT`)

| Model | Val Cal ROC-AUC | OOT Cal ROC-AUC | OOT Cal PR-AUC | OOT Brier (Raw -> Cal) | OOT ECE (Raw -> Cal) | Registry Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.7145** | **0.7140** | **0.3023** | 0.1244 -> 0.1263 | 0.0332 -> 0.0528 | **`@champion`** |
| **LightGBM** | 0.7140 | 0.7140 | 0.3001 | 0.1244 -> 0.1263 | 0.0323 -> 0.0525 | Challenger |
| **Logistic Regression** | 0.7028 | 0.6950 | 0.2761 | 0.1269 -> 0.1292 | 0.0290 -> 0.0576 | Baseline |

### 2. Cost-Sensitive Profit Optimization (`OOT`, n = 56,318)

Modeled at `avg_interest_margin = 12%` and `LGD = 60%` (theoretical break-even PD = `16.67%`; empirical `val`-optimal cutoff = **`16.00%`**).

| Portfolio Metric (OOT) | Naive Cutoff (`0.50`) | Profit-Optimized (`0.16`) | Impact / Delta |
| :--- | :---: | :---: | :---: |
| **Net Portfolio Profit ($)** | $283,998.00 | **$20,297,943.00** | **+$20,013,945.00** |
| **Interest Earned ($)** | $79,164,738.00 | $33,725,553.00 | -$45,439,185.00 |
| **Default Losses ($)** | $78,880,740.00 | **$13,427,610.00** | **-$65,453,130.00** |
| **Approval Rate** | 96.03% (54,084 loans) | 41.97% (23,637 loans) | -54.06 pp |
| **Approved Default Rate** | 14.69% | **6.50%** | **-8.19 pp** |

### 3. Regulatory Compliance, Uncertainty & Tail Capital (`OOT`)

| Pillar | Key Finding / Quantitative Result |
| :--- | :--- |
| **Fairlearn Bias Audit** | Unmitigated `PD <= 0.16` yielded `0.2175` demographic parity diff (`53.14%` high-income vs. `31.38%` low-income approval). Unconstrained `ThresholdOptimizer` cut disparity by **97.7%** (`0.0049`), but pushed bad-loan approvals to `98.0%–98.6%`, proving fairness constraints must be paired with explicit loss budgets. |
| **MAPIE v1 Conformal** | Target `90.00%` confidence (`alpha = 0.10`) achieved **`94.00%` empirical OOT coverage**, auto-clearing `57.95%` `{0}` and `0.13%` `{1}` while routing `41.92%` ambiguous `{0, 1}` applicants to `MANUAL_REVIEW`. |
| **100k-Path Monte Carlo** | On `$303.43M` approved EAD (`23,637` loans), adding asset correlation (`rho = 0.15`) increased **99.9% VaR 4.38x** over independent defaults (`$16.99M` -> **`$74.34M`**, CVaR `$81.91M`). Under a `1.5x` macro PD shock, 99.9% VaR hit **`$90.89M`** (Unexpected Loss buffer: **`$67.41M`**, `22.22%` of EAD). |
| **PSI / KS Drift** | `21` OK, `5` WARNING (`fico_*` PSI `0.1451`, `int_rate` PSI `0.1364`), `1` CRITICAL (`revol_util` PSI `0.3306`, KS `0.2418`). Model score distribution remained stable (`predicted_pd_score` PSI `0.0228` OK; mean PD `21.80%` -> `21.04%`). |
| **FastAPI Latency** | **13.6x speedup** from `768.61 ms` down to **`56.50 ms` p50** / **`72.21 ms` p95** / **`82.06 ms` p99** (50 warm requests end-to-end: featurization + calibrated PD + C++ TreeSHAP + MAPIE, within the `< 100 ms` test budget). |

**Key Takeaways:**
* **Calibration matches economics:** The empirical profit-maximizing cutoff (`0.1600`) landed within `67 bps` of the analytical break-even PD (`0.1667`), confirming strong local calibration around the decision boundary.
* **Correlation drives bank solvency:** Ignoring borrower correlation underestimates 99.9% economic capital by **45x** (`$1.29M` vs. `$58.72M` unexpected loss).
* **Sub-60 ms compliant inference is achievable on CPU:** Pre-compiling Scikit-learn transformers into NumPy lookups and fusing scoring + TreeSHAP into a single XGBoost C++ `pred_contribs=True` call removes per-request Python/Pandas bottlenecks.

---

## Tech Stack

* **Data & Feature Engineering:** DuckDB, Polars, PyArrow, NumPy, SciPy, Scikit-learn (sparse `float32` pipelines)
* **Modeling & Experiment Tracking:** XGBoost, LightGBM, MLflow Tracking & Model Registry (`@champion` alias)
* **Explainability, Fairness & Uncertainty:** SHAP (`TreeExplainer` + native XGBoost `pred_contribs`), Fairlearn (`MetricFrame`, `ThresholdOptimizer`), MAPIE v1 (`SplitConformalClassifier`)
* **Serving, Validation & Deployment:** FastAPI, Uvicorn, Pydantic v2, PyYAML, Pytest, Docker & Docker Compose

---

## Project Structure

```text
credit-risk-mlops/
├── config.yaml                  # Centralized paths, splits, model hyperparams, risk & drift thresholds
├── config_loader.py             # Path-independent Pydantic v2 config schema & loader
├── pytest.ini                   # Pytest root pythonpath & test discovery config
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Slim Python 3.12 image with OpenMP (libgomp1)
├── docker-compose.yml           # Multi-container MLflow + FastAPI stack
├── data/
│   ├── ingest.py                # DuckDB ingestion, leak-column filtering & temporal Parquet splits
│   └── features.py              # Stateless row-wise ratios & memory-safe sparse float32 preprocessor
├── modeling/
│   ├── train.py                 # LogReg / LightGBM / XGBoost training, calibration & MLflow registry
│   └── profit_opt.py            # Val-tuned economic threshold sweep & untouched OOT profit lift
├── risk/
│   ├── explain_fairness.py      # Top-3 SHAP adverse-action codes & Fairlearn income-proxy audit
│   ├── conformal.py             # MAPIE v1 SplitConformalClassifier uncertainty flagging
│   └── monte_carlo.py           # Batched 100k-path Gaussian Copula VaR / CVaR stress tester
├── monitoring/
│   └── drift.py                 # Quantile-deduplicated PSI & two-sample KS drift detector
├── api/
│   └── main.py                  # FastAPI /health & /predict with NumPy encoder & C++ TreeSHAP
├── tests/                       # 28 automated pytest checks
│   ├── test_data_leakage.py         # Chronological split & zero post-origination column guards
│   ├── test_features_and_config.py  # Config validation, stateless ratios & train/serve parity
│   ├── test_risk_and_drift.py       # Profit math, Monte Carlo monotonicity & PSI/KS shift tests
│   └── test_api.py                  # Health, contract, approve/reject, null handling, 422 & latency tests
├── artifacts/                   # Serialized preprocessor, champion, conformal model & JSON reports (generated locally, gitignored)
└── README.md                    # Public portfolio overview
```

---

## Quickstart

### Prerequisites
* Python 3.12+ (native Windows or Linux)
* LendingClub accepted loans CSV placed at the `raw_data` path in `config.yaml`
* Docker Desktop (optional, for containerized serving)

### Option A: Native Local Execution
```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate
pip install -r requirements.txt

# 2. Terminal 1 — Start MLflow Tracking Server
mlflow server --host 127.0.0.1 --port 5000

# 3. Terminal 2 — Execute end-to-end pipeline
python -m data.ingest
python -m modeling.train
python -m modeling.profit_opt
python -m risk.explain_fairness
python -m risk.conformal
python -m risk.monte_carlo
python -m monitoring.drift

# 4. Run automated test suite
pytest -v

# 5. Launch FastAPI microservice
python -m api.main
```

### Option B: Docker Compose (MLflow + FastAPI)
> **Prerequisite on a fresh clone:** `artifacts/` is gitignored, so run `python -m data.ingest`, `python -m modeling.train`, `python -m modeling.profit_opt`, and `python -m risk.conformal` locally first to populate `./artifacts` before starting the containers.

```bash
docker compose up --build -d
# Verify health & Swagger UI:
#   API Docs:  http://127.0.0.1:8000/docs
#   MLflow UI: http://127.0.0.1:5000
docker compose down
```

---

## API & CLI Usage

### Health Check
```bash
curl http://127.0.0.1:8000/health
```

### Real-Time Underwriting Decision (`POST /predict`)
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amnt": 15000.0,
    "int_rate": 11.49,
    "installment": 494.57,
    "annual_inc": 75000.0,
    "dti": 16.5,
    "fico_range_low": 700.0,
    "fico_range_high": 704.0,
    "open_acc": 9.0,
    "pub_rec": 0.0,
    "revol_bal": 12400.0,
    "revol_util": 42.3,
    "total_acc": 21.0,
    "mort_acc": 1.0,
    "pub_rec_bankruptcies": 0.0,
    "term": "36 months",
    "grade": "B",
    "sub_grade": "B3",
    "emp_length": "5 years",
    "home_ownership": "MORTGAGE",
    "verification_status": "Verified",
    "purpose": "debt_consolidation",
    "addr_state": "CA"
  }'
```

**Sample Response:**
```json
{
  "pd_score": 0.1768,
  "decision": "REJECT",
  "uncertainty_flag": false,
  "recommended_action": "REJECT",
  "prediction_set": [0],
  "threshold_used": 0.16,
  "top_3_shap_reasons": [
    { "feature": "purpose_small_business", "shap_impact": 0.4521 },
    { "feature": "purpose_medical", "shap_impact": 0.1692 },
    { "feature": "addr_state_MO", "shap_impact": 0.1144 }
  ],
  "latency_ms": 56.50
}
```

---

## Configuration Notes

All pipeline hyperparameters, temporal split dates, unit-economic assumptions (`avg_interest_margin`, `lgd`), conformal alpha, Monte Carlo correlation/shock multipliers, MLflow URIs, and PSI/KS drift thresholds are centralized in `config.yaml` and strictly type-checked on load via Pydantic v2 (`config_loader.py`). Relative paths resolve automatically from the repository root.
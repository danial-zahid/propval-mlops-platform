# PropVal Analytics — End-to-End MLOps Housing Valuation System

Automated residential valuation system built on the California Housing dataset (`sklearn.datasets.fetch_california_housing`, `random_state=42`) across three iterative MLOps layers:

1. **Layer 1 — Workflow Orchestration (Apache Airflow / Astro):** Two TaskFlow API DAGs automating retraining, champion-challenger promotion (`R² >= 0.78`, `ΔR² >= 0.005`), and scheduled 6-hourly batch inference with monitoring statistics and retry fault tolerance.
2. **Layer 2 — Local Serving & Slim Frontend (FastAPI + Streamlit + Docker):** Production-structured FastAPI backend exposing 6 endpoints with Pydantic v2 validation, asynchronous JSONL prediction audit logging, zero-downtime model reload, a strictly HTTP-decoupled Streamlit web card, an automated `httpx` test client, and a lean non-root Docker container.
3. **Layer 3 — Cloud Deployment (AWS Free Tier):** Managed training and Serverless Inference script for Amazon SageMaker AI (`aws/sagemaker_train.py`), containerized FastAPI deployment on Amazon EC2 with an `INFERENCE_MODE=sagemaker` toggle, and a standard-library AWS Lambda validation proxy (`aws/lambda_function.py`).

---

## Repository Structure

```text
propval-mlops-a03/
├── dags/
│   ├── retrain_and_promote_pipeline.py   # DAG 1: Daily retraining & champion-challenger promotion
│   └── batch_scoring_pipeline.py         # DAG 2: 6-hourly batch scoring & monitoring stats
├── include/
│   └── ml/
│       ├── __init__.py
│       ├── load_data.py                  # Deterministic 60/20/10/10 data partitioner (seed=42)
│       ├── preprocess.py                 # Schema, null, domain-range checks & StandardScaler
│       ├── train.py                      # Ridge, RandomForest, HistGradientBoosting pipelines
│       └── evaluate.py                   # Held-out RMSE, MAE, R² evaluator -> metrics.json
├── app/
│   ├── __init__.py
│   ├── main.py                           # FastAPI service (6 endpoints, lifespan, async logs, reload)
│   └── schemas.py                        # Pydantic v2 schemas with California domain bounds
├── frontend/
│   └── app.py                            # Slim Streamlit UI card (strictly HTTP-decoupled)
├── client/
│   └── test_client.py                    # Automated httpx verification suite
├── aws/
│   ├── sagemaker_train.py                # SageMaker training + model_fn/input_fn/predict_fn/output_fn
│   └── lambda_function.py                # Stdlib AWS Lambda validation/proxy handler
├── data/
│   └── .gitkeep
├── artifacts/
│   └── .gitkeep
├── Dockerfile                            # Lean non-root FastAPI image (python:3.12.8-slim-bookworm)
├── Dockerfile.astro                      # Astro Runtime 3.4 image for local Airflow
├── .dockerignore
├── .env.example
├── .gitignore
├── requirements.txt                      # Exact pinned dependencies
└── README.md
```

---

## Prerequisites & Local Setup

### 1. Create a Python 3.12 Virtual Environment and Install Pinned Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS / WSL:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

### 2. Run the Starter Kit Pipeline (Generate Data Splits & Champion v1.0 Baseline)

```bash
# Partition California Housing deterministically (60% baseline, 20% new_batch, 10% eval_holdout, 10% incoming_scoring)
python include/ml/load_data.py --output-dir data --seed 42

# Train initial Ridge baseline model (Champion v1.0)
python include/ml/train.py \
  --data-path data/baseline_train.csv \
  --model-name ridge \
  --output-path artifacts/champion/model.joblib \
  --seed 42

# Evaluate Champion v1.0 on eval_holdout.csv
python include/ml/evaluate.py \
  --model-path artifacts/champion/model.joblib \
  --eval-path data/eval_holdout.csv \
  --metrics-path artifacts/champion/metrics.json \
  --model-version 1.0.0 \
  --model-family Ridge \
  --seed 42
```

---

## Milestone 1: Apache Airflow Orchestration (Astro)

### Launch Airflow via Astro CLI (Docker Mode)

Because the repository root `Dockerfile` packages the Milestone 2 FastAPI backend, Astro Runtime 3.0-11 (Airflow 3 + Python 3.12, matching the pinned starter ML dependencies) is defined in `Dockerfile.astro` with its own `Dockerfile.astro.dockerignore`. Build and launch the Astro Airflow Docker stack directly without modifying `Dockerfile`:

```bash
docker build -f Dockerfile.astro -t propval-astro:3.0 .
astro dev parse -i propval-astro:3.0
astro dev start -i propval-astro:3.0 --no-browser
```

### Launch Airflow Standalone (Linux / WSL2)

```bash
export AIRFLOW_HOME=~/airflow_home
export AIRFLOW__CORE__DAGS_FOLDER="$(pwd)/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export PYTHONPATH="$(pwd)"
airflow standalone
```

Open the Airflow UI at `http://localhost:8080`:

1. Unpause and trigger **`retrain_and_promote_pipeline`** (DAG 1): merges `baseline_train.csv` + `new_batch.csv`, trains `RandomForestRegressor` and `HistGradientBoostingRegressor` in parallel, evaluates both on `eval_holdout.csv`, archives Champion v1.0 to `artifacts/archive/v1.0.0/`, and promotes the winner as **Champion v2.0.0**.
2. Unpause and trigger **`batch_scoring_pipeline`** (DAG 2): runs pre-flight validation, scores `data/incoming_scoring.csv`, writes `artifacts/predictions/batch_<run_id>.csv`, and writes `artifacts/batch_stats.json`.
3. **Failure & Retry Recovery Demo:** Temporarily rename `data/incoming_scoring.csv`, trigger DAG 2 to observe automatic retries and failure logs in `check_inputs_and_model`, restore the CSV, and trigger a clean recovery run.

---

## Milestone 2: FastAPI Local Serving, Streamlit Frontend & Docker

### 1. Start FastAPI Backend (Port 8000)

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Explore the auto-generated Swagger UI at `http://127.0.0.1:8000/docs`.

### 2. Start Slim Streamlit Frontend (Port 8501, Separate Terminal)

```bash
streamlit run frontend/app.py --server.port 8501
```

Open `http://127.0.0.1:8501` to run interactive valuations, inspect live `/model/info` and `/stats` cards, test HTTP 422 validation errors, and trigger zero-downtime `POST /model/reload`.

### 3. Run the Automated Test Client

```bash
python client/test_client.py --base-url http://127.0.0.1:8000
```

### 4. Build & Verify the Lean Non-Root Docker Container

```bash
docker build -t propval-api:1.0.0 .
docker run -d --name propval-api -p 8000:8000 propval-api:1.0.0

# Test /predict inside the running container
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252,"HouseAge":41.0,"AveRooms":6.984127,"AveBedrms":1.02381,"Population":322.0,"AveOccup":2.555556,"Latitude":37.88,"Longitude":-122.23}'

# Stop and remove container after verification
docker rm -f propval-api
```

---

## Milestone 3: AWS Free Tier Deployment

### 1. Amazon SageMaker AI Training & Serverless Inference (`aws/sagemaker_train.py`)

Test locally before launching a SageMaker Training Job:

```bash
python aws/sagemaker_train.py --train-dir data --model-dir artifacts/sagemaker_model --seed 42
```

In AWS SageMaker Studio / Notebook (`ml.t3.medium`), submit a `SKLearn` estimator using `entry_point="aws/sagemaker_train.py"` and deploy with `ServerlessInferenceConfig(memory_size_in_mb=2048, max_concurrency=2)`. Verify with `boto3.client("sagemaker-runtime").invoke_endpoint(...)`.

### 2. Amazon EC2 Containerized FastAPI Deployment

On an Ubuntu 24.04 LTS `t3.micro` instance (Security Group inbound: TCP 22 restricted to your IP, TCP 8000 open for FastAPI):

```bash
docker build -t propval-api:1.0.0 .
docker run -d --name propval-api -p 8000:8000 \
  -e INFERENCE_MODE=sagemaker \
  -e SAGEMAKER_ENDPOINT_NAME=propval-serverless-endpoint \
  -e AWS_REGION=us-east-1 \
  propval-api:1.0.0
```

Verify remotely from your local laptop:

```bash
python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000
```

### 3. AWS Lambda Serverless Proxy (`aws/lambda_function.py`)

Deploy `aws/lambda_function.py` on the Python 3.12/3.13 managed runtime with environment variable `EC2_API_URL=http://<EC2_PUBLIC_IP>:8000` and enable a Function URL (`AuthType=NONE` during testing).

Test valid & invalid requests via `curl`:

```bash
# Valid request
curl -X POST "<LAMBDA_FUNCTION_URL>" \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252,"HouseAge":41.0,"AveRooms":6.984127,"AveBedrms":1.02381,"Population":322.0,"AveOccup":2.555556,"Latitude":37.88,"Longitude":-122.23}'

# Invalid request (missing MedInc -> HTTP 400 from Lambda)
curl -X POST "<LAMBDA_FUNCTION_URL>" \
  -H "Content-Type: application/json" \
  -d '{"HouseAge":41.0,"AveRooms":6.984127}'
```

### 4. Mandatory AWS Teardown

Immediately after capturing screenshots:
1. Delete the SageMaker Serverless Endpoint and Endpoint Configuration.
2. Disable/delete the Lambda Function URL (and delete the function if no longer needed).
3. Stop or terminate the EC2 `t3.micro` instance and verify zero active billable resources.

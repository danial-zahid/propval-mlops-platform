# PropVal Analytics — Housing Valuation MLOps Platform

End-to-end California Housing valuation system (`random_state=42`) combining Apache Airflow orchestration, FastAPI model serving, a Streamlit frontend, Docker containerization, and AWS cloud deployment scripts (SageMaker, EC2, Lambda).

## Setup & Baseline Pipeline

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env

# 1. Generate deterministic 60/20/10/10 dataset splits
python include/ml/load_data.py --output-dir data --seed 42

# 2. Train Champion v1.0 baseline (Ridge)
python include/ml/train.py \
  --data-path data/baseline_train.csv \
  --model-name ridge \
  --output-path artifacts/champion/model.joblib \
  --seed 42

# 3. Evaluate Champion v1.0 on held-out data
python include/ml/evaluate.py \
  --model-path artifacts/champion/model.joblib \
  --eval-path data/eval_holdout.csv \
  --metrics-path artifacts/champion/metrics.json \
  --model-version 1.0.0 \
  --model-family Ridge \
  --seed 42
```

## Apache Airflow (Astro CLI)

```bash
docker build -f Dockerfile.astro -t propval-astro:3.0 .
astro dev parse -i propval-astro:3.0
astro dev start -i propval-astro:3.0 --no-browser
```

Airflow UI: `http://localhost:8080`
- `retrain_and_promote_pipeline` (`@daily`): merges data, trains `RandomForestRegressor` and `HistGradientBoostingRegressor` in parallel, evaluates on `eval_holdout.csv`, and promotes if `R² >= 0.78` and `ΔR² >= 0.005`.
- `batch_scoring_pipeline` (`0 */6 * * *`): validates inputs, runs batch inference on `data/incoming_scoring.csv`, saves `artifacts/predictions/batch_<run_id>.csv`, and writes `artifacts/batch_stats.json`.

## Local Serving, Frontend & Test Client

Start FastAPI (port `8000`, Swagger UI at `http://127.0.0.1:8000/docs`):
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Start the Streamlit frontend in a second terminal (port `8501`):
```bash
streamlit run frontend/app.py --server.port 8501
```

Run automated endpoint verification:
```bash
python client/test_client.py --base-url http://127.0.0.1:8000
```

## Docker Container (FastAPI Backend)

```bash
docker build -t propval-api:1.0.0 .
docker run -d --name propval-api -p 8000:8000 propval-api:1.0.0

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252,"HouseAge":41.0,"AveRooms":6.984127,"AveBedrms":1.02381,"Population":322.0,"AveOccup":2.555556,"Latitude":37.88,"Longitude":-122.23}'

docker rm -f propval-api
```

## AWS Deployment (SageMaker, EC2 & Lambda)

**1. SageMaker Training & Serverless Inference (`aws/sagemaker_train.py`)**
```bash
python aws/sagemaker_train.py --train-dir data --model-dir artifacts/sagemaker_model --seed 42
```
Run `aws/sagemaker_train.py` in SageMaker (`SKLearn` estimator) and deploy with `ServerlessInferenceConfig(memory_size_in_mb=2048, max_concurrency=2)`.

**2. EC2 Containerized FastAPI (`t3.micro`, Ubuntu 24.04, TCP 22 + 8000)**
```bash
docker build -t propval-api:1.0.0 .
docker run -d --name propval-api -p 8000:8000 \
  -e INFERENCE_MODE=sagemaker \
  -e SAGEMAKER_ENDPOINT_NAME=<your-endpoint-name> \
  -e AWS_REGION=us-east-1 \
  propval-api:1.0.0

python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000
```

**3. AWS Lambda Proxy (`aws/lambda_function.py`, Python 3.12/3.13, `EC2_API_URL=http://<EC2_PUBLIC_IP>:8000`)**
```bash
# Valid request
curl -X POST "<LAMBDA_FUNCTION_URL>" \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252,"HouseAge":41.0,"AveRooms":6.984127,"AveBedrms":1.02381,"Population":322.0,"AveOccup":2.555556,"Latitude":37.88,"Longitude":-122.23}'

# Invalid request (HTTP 400)
curl -X POST "<LAMBDA_FUNCTION_URL>" \
  -H "Content-Type: application/json" \
  -d '{"HouseAge":41.0,"AveRooms":6.984127}'
```

**Teardown:** Delete the SageMaker Serverless Endpoint, disable/delete the Lambda Function URL, and stop or terminate the EC2 instance after verification.

"""
PropVal Analytics — FastAPI Inference Service
=============================================
Production-structured FastAPI backend exposing the promoted California Housing
valuation champion model with:
  - Lifespan fail-fast model loading
  - Local scikit-learn Pipeline or Amazon SageMaker Serverless inference toggle
  - Pydantic v2 request validation (HTTP 422 on invalid input)
  - Asynchronous JSONL audit logging via FastAPI BackgroundTasks
  - Live zero-downtime champion model reload via POST /model/reload
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException

from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    BatchSummaryStats,
    EvaluationMetrics,
    HealthResponse,
    HousingFeatures,
    LiveServingStats,
    ModelInfoResponse,
    ModelReloadResponse,
    PredictionResponse,
    StatsResponse,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("propval.api")

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


def _get_config() -> Dict[str, str]:
    return {
        "model_path": os.getenv("MODEL_PATH", "artifacts/champion/model.joblib"),
        "metadata_path": os.getenv("METADATA_PATH", "artifacts/champion/metrics.json"),
        "batch_stats_path": os.getenv("BATCH_STATS_PATH", "artifacts/batch_stats.json"),
        "prediction_log_path": os.getenv(
            "PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl"
        ),
        "inference_mode": os.getenv("INFERENCE_MODE", "local").strip().lower(),
        "sagemaker_endpoint_name": os.getenv("SAGEMAKER_ENDPOINT_NAME", "").strip(),
        "aws_region": os.getenv("AWS_REGION", "us-east-1").strip(),
    }


class ModelRegistryState:
    """Thread-safe holder for the in-memory champion model, metadata, and runtime clients."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.model: Any = None
        self.metadata: Dict[str, Any] = {}
        self.sagemaker_client: Any = None
        self.inference_mode: str = "local"
        self.sagemaker_endpoint_name: str = ""
        self.startup_time: str = datetime.now(timezone.utc).isoformat()
        self.startup_epoch: float = time.time()

    def load_from_disk(self, config: Dict[str, str]) -> None:
        model_path = Path(config["model_path"])
        metadata_path = Path(config["metadata_path"])
        mode = config["inference_mode"]

        if mode not in {"local", "sagemaker"}:
            raise ValueError(
                f"Invalid INFERENCE_MODE='{mode}'. Must be 'local' or 'sagemaker'."
            )

        if not metadata_path.exists():
            logger.error("Champion metadata missing at %s", metadata_path.resolve())
            raise FileNotFoundError(
                f"Required champion metadata file not found: {metadata_path}"
            )

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        model = None
        sm_client = None
        if mode == "local":
            if not model_path.exists():
                logger.error("Champion model artifact missing at %s", model_path.resolve())
                raise FileNotFoundError(
                    f"Required champion model artifact not found: {model_path}"
                )
            model = joblib.load(model_path)
            logger.info(
                "Loaded local champion model v%s (%s) from %s",
                metadata.get("model_version"),
                metadata.get("model_family"),
                model_path,
            )
        else:
            endpoint_name = config["sagemaker_endpoint_name"]
            if not endpoint_name:
                raise ValueError(
                    "SAGEMAKER_ENDPOINT_NAME must be set when INFERENCE_MODE=sagemaker."
                )
            import boto3

            sm_client = boto3.client(
                "sagemaker-runtime", region_name=config["aws_region"]
            )
            # Also load local fallback model if present
            if model_path.exists():
                model = joblib.load(model_path)
            logger.info(
                "Configured SageMaker inference mode -> endpoint='%s' (region=%s)",
                endpoint_name,
                config["aws_region"],
            )

        with self.lock:
            self.model = model
            self.metadata = metadata
            self.sagemaker_client = sm_client
            self.inference_mode = mode
            self.sagemaker_endpoint_name = config["sagemaker_endpoint_name"]


state = ModelRegistryState()
_log_lock = threading.Lock()


def _append_audit_log(log_path: str, entry: Dict[str, Any]) -> None:
    """BackgroundTask worker appending a JSON line to artifacts/prediction_log.jsonl."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry) + "\n"
    with _log_lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)


def _predict_records(records: List[Dict[str, float]]) -> tuple[List[float], str]:
    """Run inference either locally via scikit-learn Pipeline or via SageMaker Serverless."""
    with state.lock:
        mode = state.inference_mode
        model = state.model
        sm_client = state.sagemaker_client
        endpoint_name = state.sagemaker_endpoint_name

    if mode == "sagemaker":
        if sm_client is None or not endpoint_name:
            raise HTTPException(
                status_code=503,
                detail="SageMaker runtime client is not initialized.",
            )
        payload = json.dumps({"records": records})
        try:
            response = sm_client.invoke_endpoint(
                EndpointName=endpoint_name,
                ContentType="application/json",
                Accept="application/json",
                Body=payload.encode("utf-8"),
            )
            body = json.loads(response["Body"].read().decode("utf-8"))
            preds = body.get("predictions")
            if preds is None and "predicted_median_value" in body:
                preds = [body["predicted_median_value"]]
            return [round(float(p), 4) for p in preds], "sagemaker"
        except Exception as exc:
            logger.exception("SageMaker invoke_endpoint failed: %s", exc)
            raise HTTPException(
                status_code=502,
                detail=f"SageMaker inference error: {exc}",
            ) from exc

    if model is None:
        raise HTTPException(status_code=503, detail="Champion model is not loaded.")

    df = pd.DataFrame(records, columns=FEATURE_COLUMNS)
    raw_preds = model.predict(df)
    return [round(float(p), 4) for p in raw_preds], "local"


def _read_serving_stats(log_path: str) -> LiveServingStats:
    """Compute live serving metrics since startup from the JSONL prediction audit log."""
    path = Path(log_path)
    total_predictions = 0
    total_requests = 0
    latencies: List[float] = []

    if path.exists():
        with _log_lock:
            lines = path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            entry_epoch = entry.get("epoch", 0.0)
            if entry_epoch >= state.startup_epoch:
                total_requests += 1
                total_predictions += int(entry.get("batch_size", 1))
                latencies.append(float(entry.get("latency_ms", 0.0)))

    mean_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    return LiveServingStats(
        total_predictions_served=total_predictions,
        total_requests=total_requests,
        mean_latency_ms=mean_latency,
        startup_time=state.startup_time,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load champion model and metadata once at startup; fail fast if missing."""
    config = _get_config()
    state.startup_time = datetime.now(timezone.utc).isoformat()
    state.startup_epoch = time.time()
    try:
        state.load_from_disk(config)
    except Exception as exc:
        logger.critical("Startup failed — unable to load model artifacts: %s", exc)
        raise
    yield
    logger.info("Shutting down PropVal FastAPI inference service.")


app = FastAPI(
    title="PropVal Analytics — Housing Valuation API",
    description=(
        "Automated California residential valuation API serving the Airflow-promoted "
        "champion regression model with batch scoring, async audit logging, live model "
        "reload, and Amazon SageMaker Serverless integration."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
def health_check() -> HealthResponse:
    """Return service readiness and active champion version."""
    with state.lock:
        loaded = (
            state.model is not None
            if state.inference_mode == "local"
            else state.sagemaker_client is not None
        )
        version = str(state.metadata.get("model_version", "unknown"))
    return HealthResponse(status="ok", model_loaded=loaded, model_version=version)


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_single(
    features: HousingFeatures,
    background_tasks: BackgroundTasks,
) -> PredictionResponse:
    """Predict median house value for a single California census block group."""
    t0 = time.perf_counter()
    preds, source = _predict_records([features.model_dump()])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    with state.lock:
        version = str(state.metadata.get("model_version", "unknown"))

    config = _get_config()
    background_tasks.add_task(
        _append_audit_log,
        config["prediction_log_path"],
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "epoch": time.time(),
            "endpoint": "/predict",
            "model_version": version,
            "latency_ms": latency_ms,
            "predicted_median_value": preds[0],
            "batch_size": 1,
            "inference_source": source,
        },
    )

    return PredictionResponse(
        predicted_median_value=preds[0],
        model_version=version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(
    payload: BatchPredictionRequest,
    background_tasks: BackgroundTasks,
) -> BatchPredictionResponse:
    """Predict median house values for 1 to 50 property records with summary stats."""
    t0 = time.perf_counter()
    record_dicts = [rec.model_dump() for rec in payload.records]
    preds, source = _predict_records(record_dicts)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    with state.lock:
        version = str(state.metadata.get("model_version", "unknown"))

    summary = BatchSummaryStats(
        count=len(preds),
        mean=round(sum(preds) / len(preds), 4),
        min=round(min(preds), 4),
        max=round(max(preds), 4),
    )

    config = _get_config()
    background_tasks.add_task(
        _append_audit_log,
        config["prediction_log_path"],
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "epoch": time.time(),
            "endpoint": "/predict/batch",
            "model_version": version,
            "latency_ms": latency_ms,
            "batch_size": len(preds),
            "batch_mean": summary.mean,
            "inference_source": source,
        },
    )

    return BatchPredictionResponse(
        predictions=preds,
        summary=summary,
        model_version=version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model Registry"])
def model_info() -> ModelInfoResponse:
    """Return active champion metadata, feature names, and held-out evaluation metrics."""
    with state.lock:
        meta = dict(state.metadata)
        mode = state.inference_mode

    return ModelInfoResponse(
        model_version=str(meta.get("model_version", "unknown")),
        model_family=str(meta.get("model_family", "unknown")),
        feature_names=list(meta.get("feature_names", FEATURE_COLUMNS)),
        metrics=EvaluationMetrics(
            rmse=float(meta.get("rmse", 0.0)),
            mae=float(meta.get("mae", 0.0)),
            r2=float(meta.get("r2", 0.0)),
        ),
        promoted_at=str(meta.get("promoted_at", meta.get("trained_at", ""))),
        trained_at=meta.get("trained_at"),
        inference_mode=mode,
    )


@app.get("/stats", response_model=StatsResponse, tags=["Operations"])
def serving_stats() -> StatsResponse:
    """Return live serving stats combined with the latest Airflow batch-scoring summary."""
    config = _get_config()
    live_stats = _read_serving_stats(config["prediction_log_path"])

    batch_summary: Optional[Dict[str, Any]] = None
    batch_path = Path(config["batch_stats_path"])
    if batch_path.exists():
        try:
            batch_summary = json.loads(batch_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("Could not parse batch stats file at %s", batch_path)

    return StatsResponse(
        live_serving=live_stats,
        airflow_batch_summary=batch_summary,
    )


@app.post("/model/reload", response_model=ModelReloadResponse, tags=["Model Registry"])
def reload_model() -> ModelReloadResponse:
    """Reload champion model and metadata from disk into memory without restarting."""
    config = _get_config()
    with state.lock:
        previous_version = str(state.metadata.get("model_version", "unknown"))

    try:
        state.load_from_disk(config)
    except Exception as exc:
        logger.exception("Hot reload failed: %s", exc)
        raise HTTPException(
            status_code=500, detail=f"Failed to reload champion model: {exc}"
        ) from exc

    with state.lock:
        new_version = str(state.metadata.get("model_version", "unknown"))
        family = str(state.metadata.get("model_family", "unknown"))

    return ModelReloadResponse(
        status="reloaded",
        previous_model_version=previous_version,
        new_model_version=new_version,
        model_family=family,
        reloaded_at=datetime.now(timezone.utc).isoformat(),
    )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run("app.main:app", host=host, port=port, reload=False)

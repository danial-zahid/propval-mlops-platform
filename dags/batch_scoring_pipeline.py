"""
PropVal Analytics — DAG 2: Scheduled Batch Inference and Monitoring Summary
===========================================================================
Operationally independent Airflow DAG scheduled every 6 hours that validates
the champion model and incoming feature batch, runs batch scoring, and fans out
into two parallel post-processing tasks:
  1. save_batch_predictions    -> artifacts/predictions/batch_<run_id>.csv
  2. compute_monitoring_stats  -> artifacts/batch_stats.json
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from airflow.sdk import dag, task

from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
BATCH_STATS_PATH = ARTIFACTS_DIR / "batch_stats.json"


def _sanitize_run_id(run_id: str) -> str:
    """Convert an Airflow run_id into a filesystem-safe identifier."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id).strip("_")


@dag(
    dag_id="batch_scoring_pipeline",
    description="Scheduled batch inference and monitoring summary for PropVal champion model",
    schedule="0 */6 * * *",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": timedelta(seconds=15),
    },
    tags=["propval", "mlops", "batch-inference", "monitoring"],
)
def batch_scoring_pipeline():
    @task
    def check_inputs_and_model() -> Dict[str, Any]:
        """Pre-flight guard verifying champion model, metadata, and incoming CSV schema."""
        model_path = CHAMPION_DIR / "model.joblib"
        metrics_path = CHAMPION_DIR / "metrics.json"
        incoming_path = DATA_DIR / "incoming_scoring.csv"

        missing_files = [
            str(p) for p in (model_path, metrics_path, incoming_path) if not p.exists()
        ]
        if missing_files:
            raise FileNotFoundError(
                f"Pre-flight check failed — missing required files: {missing_files}"
            )

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        for key in ("model_version", "model_family", "r2"):
            if key not in metrics:
                raise ValueError(f"Champion metadata missing required key: '{key}'")

        df_incoming = pd.read_csv(incoming_path)
        validate_dataframe(df_incoming, require_target=False)

        info = {
            "model_path": str(model_path),
            "metrics_path": str(metrics_path),
            "incoming_path": str(incoming_path),
            "model_version": str(metrics["model_version"]),
            "model_family": str(metrics["model_family"]),
            "record_count": int(len(df_incoming)),
        }
        logger.info("Pre-flight guard passed: %s", info)
        return info

    @task
    def run_batch_inference(preflight_info: Dict[str, Any], **context) -> Dict[str, Any]:
        """Load active champion model and score every row in incoming_scoring.csv."""
        run_id = _sanitize_run_id(context["run_id"])
        model = joblib.load(preflight_info["model_path"])
        df_incoming = pd.read_csv(preflight_info["incoming_path"])

        X = df_incoming[FEATURE_COLUMNS].copy()
        preds = model.predict(X)

        scored_at = datetime.now(timezone.utc).isoformat()
        df_scored = df_incoming.copy()
        df_scored["predicted_median_value"] = [round(float(p), 4) for p in preds]
        df_scored["model_version"] = preflight_info["model_version"]
        df_scored["scored_at"] = scored_at

        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        staging_path = PREDICTIONS_DIR / f"_staging_{run_id}.csv"
        df_scored.to_csv(staging_path, index=False)

        result = {
            "run_id": run_id,
            "staging_path": str(staging_path),
            "model_version": preflight_info["model_version"],
            "record_count": int(len(df_scored)),
            "scored_at": scored_at,
        }
        logger.info("Batch inference completed: %s", result)
        return result

    @task
    def save_batch_predictions(inference_info: Dict[str, Any]) -> Dict[str, Any]:
        """Persist timestamped batch predictions to artifacts/predictions/batch_<run_id>.csv."""
        staging_path = Path(inference_info["staging_path"])
        output_path = PREDICTIONS_DIR / f"batch_{inference_info['run_id']}.csv"

        df_scored = pd.read_csv(staging_path)
        df_scored.to_csv(output_path, index=False)

        result = {
            "predictions_path": str(output_path),
            "record_count": int(len(df_scored)),
            "model_version": inference_info["model_version"],
        }
        logger.info("Saved batch predictions to %s", output_path)
        return result

    @task
    def compute_monitoring_stats(inference_info: Dict[str, Any]) -> Dict[str, Any]:
        """Compute monitoring summary statistics and save to artifacts/batch_stats.json."""
        staging_path = Path(inference_info["staging_path"])
        df_scored = pd.read_csv(staging_path)
        preds = df_scored["predicted_median_value"]

        extreme_count = int(((preds < 0.5) | (preds > 5.0)).sum())
        stats = {
            "record_count": int(len(preds)),
            "mean_prediction": round(float(preds.mean()), 4),
            "min_prediction": round(float(preds.min()), 4),
            "max_prediction": round(float(preds.max()), 4),
            "extreme_prediction_count": extreme_count,
            "model_version": inference_info["model_version"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        BATCH_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        logger.info("Saved monitoring stats to %s: %s", BATCH_STATS_PATH, stats)
        return stats

    # Define TaskFlow DAG with fan-out parallel post-processing
    preflight = check_inputs_and_model()
    scored = run_batch_inference(preflight)
    save_batch_predictions(scored)
    compute_monitoring_stats(scored)


batch_scoring_pipeline()

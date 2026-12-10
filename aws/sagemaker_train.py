"""
PropVal Analytics — Amazon SageMaker AI Training & Serverless Inference Script
==============================================================================
SageMaker-compatible Scikit-Learn script supporting both:
  1. Managed Training Job execution: trains the winning HistGradientBoostingRegressor
     Pipeline on California Housing data (random_state=42), evaluates RMSE/MAE/R²,
     and saves model.joblib + metrics.json to SM_MODEL_DIR (packaged into model.tar.gz).
  2. Serverless Inference Endpoint handlers:
       - model_fn(model_dir)
       - input_fn(request_body, request_content_type)
       - predict_fn(input_data, model)
       - output_fn(prediction, response_content_type)

Local verification usage:
    python aws/sagemaker_train.py \
        --train-dir data \
        --model-dir artifacts/sagemaker_model
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
TARGET_COLUMN = "MedHouseVal"


def build_winning_pipeline(random_state: int = 42) -> Pipeline:
    """Build the winning HistGradientBoostingRegressor Pipeline."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
            ),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.06,
                    max_depth=8,
                    min_samples_leaf=20,
                    l2_regularization=0.1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _load_training_and_eval_data(
    train_dir: Path | None, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load CSV splits from SageMaker channel if present, else fetch deterministically."""
    if train_dir and train_dir.exists():
        base_csv = train_dir / "baseline_train.csv"
        new_csv = train_dir / "new_batch.csv"
        eval_csv = train_dir / "eval_holdout.csv"
        if base_csv.exists() and new_csv.exists() and eval_csv.exists():
            df_train = pd.concat(
                [pd.read_csv(base_csv), pd.read_csv(new_csv)], ignore_index=True
            )
            df_eval = pd.read_csv(eval_csv)
            return df_train, df_eval

    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame.copy()
    rng = np.random.default_rng(seed)
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    n = len(df)
    n_train = int(n * 0.80)
    n_eval = int(n * 0.10)
    return df.iloc[:n_train], df.iloc[n_train : n_train + n_eval]


def train_and_save(model_dir: str | Path, train_dir: str | Path | None = None, seed: int = 42) -> Dict[str, Any]:
    """Train the winning pipeline and persist model.joblib + metrics.json inside model_dir."""
    df_train, df_eval = _load_training_and_eval_data(
        Path(train_dir) if train_dir else None, seed=seed
    )

    X_train, y_train = df_train[FEATURE_COLUMNS], df_train[TARGET_COLUMN]
    X_eval, y_eval = df_eval[FEATURE_COLUMNS], df_eval[TARGET_COLUMN]

    pipeline = build_winning_pipeline(random_state=seed)
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_eval)
    metrics = {
        "model_version": "2.0.0",
        "model_family": "HistGradientBoostingRegressor",
        "feature_names": FEATURE_COLUMNS,
        "train_rows": int(len(X_train)),
        "eval_rows": int(len(X_eval)),
        "rmse": round(float(np.sqrt(mean_squared_error(y_eval, preds))), 4),
        "mae": round(float(mean_absolute_error(y_eval, preds)), 4),
        "r2": round(float(r2_score(y_eval, preds)), 4),
        "random_state": seed,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_dir / "model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(
        f"SageMaker training complete -> RMSE={metrics['rmse']:.4f}, "
        f"MAE={metrics['mae']:.4f}, R2={metrics['r2']:.4f}"
    )
    print(f"Saved model artifacts to '{out_dir.resolve()}'")
    return metrics


# ---------------------------------------------------------------------------
# SageMaker Serverless Inference Handlers
# ---------------------------------------------------------------------------
def model_fn(model_dir: str) -> Pipeline:
    """Load the serialized scikit-learn Pipeline from SageMaker's model directory."""
    model_path = Path(model_dir) / "model.joblib"
    return joblib.load(model_path)


def input_fn(request_body: str | bytes, request_content_type: str = "application/json") -> pd.DataFrame:
    """Deserialize incoming JSON inference payload into an ordered feature DataFrame."""
    if not request_content_type.startswith("application/json"):
        raise ValueError(f"Unsupported content type: {request_content_type}")

    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")

    payload = json.loads(request_body)
    if isinstance(payload, dict) and "records" in payload:
        records: List[Dict[str, Any]] = payload["records"]
    elif isinstance(payload, dict):
        records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("JSON payload must be a feature dict, list of dicts, or {'records': [...]}.")

    df = pd.DataFrame(records)
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required housing features: {missing}")
    return df[FEATURE_COLUMNS].astype(float)


def predict_fn(input_data: pd.DataFrame, model: Pipeline) -> List[float]:
    """Generate housing median value predictions using the loaded Pipeline."""
    preds = model.predict(input_data)
    return [round(float(p), 4) for p in preds]


def output_fn(prediction: List[float], response_content_type: str = "application/json") -> str:
    """Serialize predictions as JSON matching FastAPI's SageMaker client expectations."""
    if response_content_type not in ("application/json", "*/*") and not response_content_type.startswith("application/json"):
        raise ValueError(f"Unsupported accept content type: {response_content_type}")

    body: Dict[str, Any] = {
        "predictions": prediction,
        "count": len(prediction),
        "inference_source": "sagemaker",
    }
    if len(prediction) == 1:
        body["predicted_median_value"] = prediction[0]
    return json.dumps(body)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PropVal SageMaker training script.")
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.environ.get("SM_MODEL_DIR", "artifacts/sagemaker_model"),
        help="Directory to write model.joblib (defaults to SM_MODEL_DIR).",
    )
    parser.add_argument(
        "--train-dir",
        type=str,
        default=os.environ.get("SM_CHANNEL_TRAIN", "data"),
        help="Directory containing training CSV files (defaults to SM_CHANNEL_TRAIN).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    args, _ = parser.parse_known_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    train_and_save(model_dir=args.model_dir, train_dir=args.train_dir, seed=args.seed)

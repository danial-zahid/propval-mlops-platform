"""
PropVal Analytics — DAG 1: Automated Retraining and Champion-Challenger Promotion
=================================================================================
TaskFlow API DAG that merges baseline and newly arrived market data, validates
the combined table, trains two candidate model pipelines in parallel
(RandomForestRegressor and HistGradientBoostingRegressor), evaluates both on a
fixed held-out set, and promotes the best challenger only if it passes strict
quality and improvement gates (R² >= 0.78 and ΔR² >= 0.005).
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from airflow.sdk import dag, task

try:
    from airflow.sdk import TriggerRule
except ImportError:
    from airflow.utils.trigger_rule import TriggerRule

from include.ml.evaluate import evaluate_model
from include.ml.preprocess import validate_dataframe
from include.ml.train import train_model

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
CANDIDATES_DIR = ARTIFACTS_DIR / "candidates"
ARCHIVE_DIR = ARTIFACTS_DIR / "archive"

MIN_R2_THRESHOLD = 0.78
MIN_R2_IMPROVEMENT = 0.005
RANDOM_STATE = 42


def _increment_major_version(version: str) -> str:
    """Increment semantic version major component (e.g. '1.0.0' -> '2.0.0')."""
    parts = version.strip().lstrip("v").split(".")
    try:
        major = int(parts[0])
    except (ValueError, IndexError):
        major = 1
    return f"{major + 1}.0.0"


@dag(
    dag_id="retrain_and_promote_pipeline",
    description="Automated retraining and champion-challenger promotion for PropVal housing models",
    schedule="@daily",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": timedelta(seconds=30),
    },
    tags=["propval", "mlops", "retraining", "champion-challenger"],
)
def retrain_and_promote_pipeline():
    @task
    def ingest_and_validate_data() -> Dict[str, Any]:
        """Merge baseline_train.csv and new_batch.csv, validate schema/nulls/ranges, persist CSV."""
        baseline_path = DATA_DIR / "baseline_train.csv"
        new_batch_path = DATA_DIR / "new_batch.csv"

        if not baseline_path.exists():
            raise FileNotFoundError(f"Missing baseline training data: {baseline_path}")
        if not new_batch_path.exists():
            raise FileNotFoundError(f"Missing new batch data: {new_batch_path}")

        df_base = pd.read_csv(baseline_path)
        df_new = pd.read_csv(new_batch_path)
        combined = pd.concat([df_base, df_new], ignore_index=True)

        # Verify all 8 feature columns + MedHouseVal, zero nulls, numeric types, and California bounds
        validate_dataframe(combined, require_target=True)

        CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
        validated_path = CANDIDATES_DIR / "combined_train_validated.csv"
        combined.to_csv(validated_path, index=False)

        summary = {
            "validated_train_path": str(validated_path),
            "baseline_rows": int(len(df_base)),
            "new_batch_rows": int(len(df_new)),
            "combined_rows": int(len(combined)),
            "null_count": int(combined.isnull().sum().sum()),
        }
        logger.info("Validated combined training dataset: %s", summary)
        return summary

    @task
    def train_model_a_random_forest(data_info: Dict[str, Any]) -> Dict[str, Any]:
        """Train Candidate Model A: RandomForestRegressor Pipeline (random_state=42)."""
        output_path = CANDIDATES_DIR / "model_a_random_forest.joblib"
        train_model(
            data_path=data_info["validated_train_path"],
            output_path=output_path,
            model_name="random_forest",
            random_state=RANDOM_STATE,
        )
        return {
            "candidate_id": "model_a",
            "model_name": "random_forest",
            "model_family": "RandomForestRegressor",
            "model_path": str(output_path),
            "train_rows": data_info["combined_rows"],
        }

    @task
    def train_model_b_hist_gb(data_info: Dict[str, Any]) -> Dict[str, Any]:
        """Train Candidate Model B: HistGradientBoostingRegressor Pipeline (random_state=42)."""
        output_path = CANDIDATES_DIR / "model_b_hist_gb.joblib"
        train_model(
            data_path=data_info["validated_train_path"],
            output_path=output_path,
            model_name="hist_gb",
            random_state=RANDOM_STATE,
        )
        return {
            "candidate_id": "model_b",
            "model_name": "hist_gb",
            "model_family": "HistGradientBoostingRegressor",
            "model_path": str(output_path),
            "train_rows": data_info["combined_rows"],
        }

    @task
    def evaluate_candidate_a(model_info: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate Model A on fixed eval_holdout.csv and return lightweight XCom summary."""
        eval_path = DATA_DIR / "eval_holdout.csv"
        metrics_path = CANDIDATES_DIR / "model_a_metrics.json"
        metrics = evaluate_model(
            model_path=model_info["model_path"],
            eval_path=eval_path,
            metrics_path=metrics_path,
            model_version="candidate-a",
            model_family=model_info["model_family"],
            random_state=RANDOM_STATE,
        )
        return {
            "candidate_id": model_info["candidate_id"],
            "model_family": model_info["model_family"],
            "model_path": model_info["model_path"],
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2": metrics["r2"],
            "eval_rows": metrics["eval_rows"],
            "trained_at": metrics["trained_at"],
        }

    @task
    def evaluate_candidate_b(model_info: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate Model B on fixed eval_holdout.csv and return lightweight XCom summary."""
        eval_path = DATA_DIR / "eval_holdout.csv"
        metrics_path = CANDIDATES_DIR / "model_b_metrics.json"
        metrics = evaluate_model(
            model_path=model_info["model_path"],
            eval_path=eval_path,
            metrics_path=metrics_path,
            model_version="candidate-b",
            model_family=model_info["model_family"],
            random_state=RANDOM_STATE,
        )
        return {
            "candidate_id": model_info["candidate_id"],
            "model_family": model_info["model_family"],
            "model_path": model_info["model_path"],
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2": metrics["r2"],
            "eval_rows": metrics["eval_rows"],
            "trained_at": metrics["trained_at"],
        }

    @task.branch
    def compare_champion_vs_challenger(
        eval_a: Dict[str, Any],
        eval_b: Dict[str, Any],
        **context,
    ) -> str:
        """Compare best challenger against active champion and route promotion branch."""
        champion_metrics_path = CHAMPION_DIR / "metrics.json"
        if not champion_metrics_path.exists():
            raise FileNotFoundError(
                f"Active champion metrics file not found at {champion_metrics_path}. "
                "Run prerequisite baseline training first."
            )

        champion_metrics = json.loads(champion_metrics_path.read_text(encoding="utf-8"))
        champion_r2 = float(champion_metrics["r2"])
        champion_version = str(champion_metrics["model_version"])

        best_challenger = eval_a if eval_a["r2"] >= eval_b["r2"] else eval_b
        delta_r2 = round(float(best_challenger["r2"]) - champion_r2, 4)

        meets_min_r2 = float(best_challenger["r2"]) >= MIN_R2_THRESHOLD
        meets_improvement = delta_r2 >= MIN_R2_IMPROVEMENT
        should_promote = meets_min_r2 and meets_improvement

        comparison = {
            "champion_version": champion_version,
            "champion_family": champion_metrics.get("model_family", "Unknown"),
            "champion_r2": champion_r2,
            "candidate_a": eval_a,
            "candidate_b": eval_b,
            "best_challenger": best_challenger,
            "delta_r2": delta_r2,
            "min_r2_threshold": MIN_R2_THRESHOLD,
            "min_r2_improvement": MIN_R2_IMPROVEMENT,
            "decision": "promote_challenger" if should_promote else "keep_current_champion",
        }
        context["ti"].xcom_push(key="comparison_summary", value=comparison)

        logger.info(
            "Champion v%s (R2=%.4f) vs Best Challenger %s (R2=%.4f, delta_R2=%.4f) -> %s",
            champion_version,
            champion_r2,
            best_challenger["model_family"],
            best_challenger["r2"],
            delta_r2,
            comparison["decision"],
        )
        return comparison["decision"]

    @task
    def promote_challenger(**context) -> Dict[str, Any]:
        """Archive current champion, copy winning model, and write updated metrics.json."""
        ti = context["ti"]
        comparison = ti.xcom_pull(
            task_ids="compare_champion_vs_challenger",
            key="comparison_summary",
        )
        old_version = comparison["champion_version"]
        winner = comparison["best_challenger"]
        new_version = _increment_major_version(old_version)

        # Archive existing champion
        archive_target = ARCHIVE_DIR / f"v{old_version}"
        archive_target.mkdir(parents=True, exist_ok=True)
        champ_model_path = CHAMPION_DIR / "model.joblib"
        champ_metrics_path = CHAMPION_DIR / "metrics.json"
        if champ_model_path.exists():
            shutil.copy2(champ_model_path, archive_target / "model.joblib")
        if champ_metrics_path.exists():
            shutil.copy2(champ_metrics_path, archive_target / "metrics.json")

        # Promote winning challenger model
        CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(winner["model_path"], champ_model_path)

        # Write updated champion metrics.json
        promoted_at = datetime.now(timezone.utc).isoformat()
        updated_metrics = {
            "model_version": new_version,
            "model_family": winner["model_family"],
            "feature_names": [
                "MedInc",
                "HouseAge",
                "AveRooms",
                "AveBedrms",
                "Population",
                "AveOccup",
                "Latitude",
                "Longitude",
            ],
            "eval_rows": winner["eval_rows"],
            "rmse": winner["rmse"],
            "mae": winner["mae"],
            "r2": winner["r2"],
            "random_state": RANDOM_STATE,
            "trained_at": winner["trained_at"],
            "promoted_at": promoted_at,
            "previous_version": old_version,
            "delta_r2": comparison["delta_r2"],
        }
        champ_metrics_path.write_text(
            json.dumps(updated_metrics, indent=2),
            encoding="utf-8",
        )

        result = {
            "action": "promoted",
            "archived_to": str(archive_target),
            "previous_version": old_version,
            "new_version": new_version,
            "model_family": winner["model_family"],
            "r2": winner["r2"],
            "delta_r2": comparison["delta_r2"],
        }
        logger.info("Promoted new Champion: %s", result)
        return result

    @task
    def keep_current_champion(**context) -> Dict[str, Any]:
        """Log comparison metrics and skip promotion without modifying artifacts/champion/."""
        ti = context["ti"]
        comparison = ti.xcom_pull(
            task_ids="compare_champion_vs_challenger",
            key="comparison_summary",
        )
        winner = comparison["best_challenger"]
        reasons = []
        if float(winner["r2"]) < MIN_R2_THRESHOLD:
            reasons.append(f"best R2 ({winner['r2']:.4f}) < {MIN_R2_THRESHOLD}")
        if float(comparison["delta_r2"]) < MIN_R2_IMPROVEMENT:
            reasons.append(
                f"delta R2 ({comparison['delta_r2']:.4f}) < {MIN_R2_IMPROVEMENT}"
            )
        reason_str = "; ".join(reasons) or "Promotion criteria not met"

        result = {
            "action": "kept_current_champion",
            "champion_version": comparison["champion_version"],
            "champion_r2": comparison["champion_r2"],
            "best_challenger_family": winner["model_family"],
            "best_challenger_r2": winner["r2"],
            "delta_r2": comparison["delta_r2"],
            "reason": reason_str,
        }
        logger.info("Skipped promotion — keeping current champion: %s", result)
        return result

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary(**context) -> Dict[str, Any]:
        """Join task that always logs the final outcome regardless of chosen branch."""
        ti = context["ti"]
        comparison = ti.xcom_pull(
            task_ids="compare_champion_vs_challenger",
            key="comparison_summary",
        )
        champ_metrics = json.loads(
            (CHAMPION_DIR / "metrics.json").read_text(encoding="utf-8")
        )
        summary = {
            "branch_taken": comparison["decision"] if comparison else "unknown",
            "active_champion_version": champ_metrics["model_version"],
            "active_champion_family": champ_metrics["model_family"],
            "active_champion_r2": champ_metrics["r2"],
            "active_champion_rmse": champ_metrics["rmse"],
            "active_champion_mae": champ_metrics["mae"],
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        logger.info("Retraining pipeline finished: %s", json.dumps(summary, indent=2))
        return summary

    # Define TaskFlow DAG dependencies
    validated_data = ingest_and_validate_data()

    # Parallel candidate training & evaluation
    model_a = train_model_a_random_forest(validated_data)
    model_b = train_model_b_hist_gb(validated_data)

    eval_a = evaluate_candidate_a(model_a)
    eval_b = evaluate_candidate_b(model_b)

    # Champion-vs-challenger branching and join
    branch = compare_champion_vs_challenger(eval_a=eval_a, eval_b=eval_b)
    promoted = promote_challenger()
    kept = keep_current_champion()
    summary = log_pipeline_summary()

    branch >> [promoted, kept] >> summary


retrain_and_promote_pipeline()

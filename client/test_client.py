"""
PropVal Analytics — Automated FastAPI Verification Client
=========================================================
Executes end-to-end automated checks against a running PropVal FastAPI server
(local Uvicorn, local Docker container, or remote Amazon EC2 deployment):
  1. GET  /health
  2. GET  /model/info
  3. POST /predict (3 distinct valid payloads)
  4. POST /predict (1 invalid payload asserting HTTP 422)
  5. POST /predict/batch (3-record batch payload)
  6. GET  /stats
  7. POST /model/reload

Usage:
    python client/test_client.py --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

import httpx

VALID_PAYLOADS: List[Dict[str, float]] = [
    {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.984127,
        "AveBedrms": 1.023810,
        "Population": 322.0,
        "AveOccup": 2.555556,
        "Latitude": 37.88,
        "Longitude": -122.23,
    },
    {
        "MedInc": 3.8462,
        "HouseAge": 52.0,
        "AveRooms": 6.281853,
        "AveBedrms": 1.081081,
        "Population": 565.0,
        "AveOccup": 2.181467,
        "Latitude": 37.85,
        "Longitude": -122.25,
    },
    {
        "MedInc": 5.6431,
        "HouseAge": 28.0,
        "AveRooms": 5.817352,
        "AveBedrms": 1.073446,
        "Population": 1245.0,
        "AveOccup": 2.912500,
        "Latitude": 34.05,
        "Longitude": -118.24,
    },
]

INVALID_PAYLOAD: Dict[str, Any] = {
    "MedInc": -3.5,  # Invalid: must be > 0
    "HouseAge": 20.0,
    "AveRooms": 5.2,
    "AveBedrms": 1.1,
    "Population": 500.0,
    "AveOccup": 2.5,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


def run_check(
    client: httpx.Client,
    name: str,
    method: str,
    path: str,
    expected_status: int,
    payload: Dict[str, Any] | None = None,
    validator: Callable[[Dict[str, Any]], Tuple[bool, str]] | None = None,
) -> Dict[str, Any]:
    """Send an HTTP request, measure round-trip latency, and validate status & body."""
    t0 = time.perf_counter()
    try:
        if method == "GET":
            resp = client.get(path)
        elif method == "POST":
            resp = client.post(path, json=payload)
        else:
            raise ValueError(f"Unsupported HTTP method: {method}")
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        actual_status = resp.status_code
        body = resp.json()
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "name": name,
            "method": method,
            "path": path,
            "expected": expected_status,
            "actual": 0,
            "latency_ms": latency_ms,
            "passed": False,
            "note": f"Request exception: {exc}",
        }

    status_ok = actual_status == expected_status
    detail_ok = True
    note = ""
    if status_ok and validator is not None:
        detail_ok, note = validator(body)
    elif not status_ok:
        note = f"Expected HTTP {expected_status}, got {actual_status}: {body}"

    return {
        "name": name,
        "method": method,
        "path": path,
        "expected": expected_status,
        "actual": actual_status,
        "latency_ms": latency_ms,
        "passed": status_ok and detail_ok,
        "note": note,
    }


def run_suite(base_url: str) -> int:
    """Execute the full automated verification suite against base_url."""
    base = base_url.rstrip("/")
    print(f"\nPropVal Automated API Verification -> Target: {base}")
    print("=" * 92)

    results: List[Dict[str, Any]] = []
    with httpx.Client(base_url=base, timeout=30.0) as client:
        # 1. GET /health
        results.append(
            run_check(
                client,
                "Health Check",
                "GET",
                "/health",
                200,
                validator=lambda b: (
                    b.get("status") == "ok" and b.get("model_loaded") is True,
                    f"version={b.get('model_version')}, loaded={b.get('model_loaded')}",
                ),
            )
        )

        # 2. GET /model/info
        results.append(
            run_check(
                client,
                "Model Info",
                "GET",
                "/model/info",
                200,
                validator=lambda b: (
                    "model_version" in b and "metrics" in b and "r2" in b["metrics"],
                    f"{b.get('model_family')} v{b.get('model_version')} (R2={b.get('metrics', {}).get('r2')})",
                ),
            )
        )

        # 3. Three valid POST /predict requests
        for idx, sample in enumerate(VALID_PAYLOADS, start=1):
            results.append(
                run_check(
                    client,
                    f"Predict Valid #{idx}",
                    "POST",
                    "/predict",
                    200,
                    payload=sample,
                    validator=lambda b: (
                        isinstance(b.get("predicted_median_value"), (int, float))
                        and b.get("inference_source") in {"local", "sagemaker"},
                        f"pred={b.get('predicted_median_value')} ({b.get('inference_source')})",
                    ),
                )
            )

        # 4. Invalid POST /predict request (assert HTTP 422)
        results.append(
            run_check(
                client,
                "Predict Invalid (MedInc<0)",
                "POST",
                "/predict",
                422,
                payload=INVALID_PAYLOAD,
                validator=lambda b: (
                    "detail" in b,
                    "Rejected with HTTP 422 validation error",
                ),
            )
        )

        # 5. POST /predict/batch (3 records)
        results.append(
            run_check(
                client,
                "Predict Batch (3 records)",
                "POST",
                "/predict/batch",
                200,
                payload={"records": VALID_PAYLOADS},
                validator=lambda b: (
                    b.get("summary", {}).get("count") == len(VALID_PAYLOADS)
                    and len(b.get("predictions", [])) == len(VALID_PAYLOADS),
                    f"count={b.get('summary', {}).get('count')}, mean={b.get('summary', {}).get('mean')}",
                ),
            )
        )

        # 6. GET /stats
        results.append(
            run_check(
                client,
                "Serving & Batch Stats",
                "GET",
                "/stats",
                200,
                validator=lambda b: (
                    "live_serving" in b
                    and b["live_serving"].get("total_predictions_served", 0) >= 1,
                    f"served={b.get('live_serving', {}).get('total_predictions_served')}, "
                    f"airflow_batch={'yes' if b.get('airflow_batch_summary') else 'no'}",
                ),
            )
        )

        # 7. POST /model/reload
        results.append(
            run_check(
                client,
                "Model Hot Reload",
                "POST",
                "/model/reload",
                200,
                validator=lambda b: (
                    b.get("status") == "reloaded",
                    f"v{b.get('previous_model_version')} -> v{b.get('new_model_version')}",
                ),
            )
        )

    header = f"{'Test Case':<28} {'Method':<6} {'Endpoint':<15} {'Status':<8} {'Latency':<10} {'Result':<6} Details"
    print(header)
    print("-" * 92)
    passed_count = 0
    for r in results:
        status_str = f"{r['actual']}/{r['expected']}"
        lat_str = f"{r['latency_ms']:.2f} ms"
        res_str = "PASS" if r["passed"] else "FAIL"
        if r["passed"]:
            passed_count += 1
        print(
            f"{r['name']:<28} {r['method']:<6} {r['path']:<15} {status_str:<8} "
            f"{lat_str:<10} {res_str:<6} {r['note']}"
        )

    print("=" * 92)
    print(f"Summary: {passed_count}/{len(results)} checks passed.\n")
    return 0 if passed_count == len(results) else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated test client for PropVal FastAPI inference service."
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8000",
        help="Target FastAPI base URL (default: http://127.0.0.1:8000).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_suite(args.base_url))

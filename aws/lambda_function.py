"""
PropVal Analytics — AWS Lambda Serverless Validation & Proxy Function
=====================================================================
Lightweight AWS Lambda handler (Python 3.12 / 3.13 managed runtime) using ONLY
Python's standard library (urllib.request, json, time, os, logging) so no
external Lambda layer or dependency zip is required.

Environment Variables:
    EC2_API_URL  : Base URL of the EC2 FastAPI service, e.g. http://<EC2_PUBLIC_IP>:8000
    REQUEST_TIMEOUT_SECONDS : Optional HTTP timeout (default: 15)
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict

logger = logging.getLogger()
logger.setLevel(logging.INFO)

REQUIRED_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


def _response(status_code: int, body: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "X-Proxy-Layer": "aws-lambda-propval",
        },
        "body": json.dumps(body),
    }


def lambda_handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """Validate 8 California Housing keys and forward valid requests to EC2 /predict."""
    start = time.perf_counter()
    ec2_api_url = os.environ.get("EC2_API_URL", "").strip().rstrip("/")
    timeout = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "15"))

    if not ec2_api_url:
        logger.error("Missing required environment variable: EC2_API_URL")
        return _response(
            500,
            {"error": "Server misconfiguration: EC2_API_URL environment variable is not set."},
        )

    # Parse incoming JSON body from Lambda Function URL event (or direct dict invocation)
    raw_body = event.get("body", event)
    if isinstance(raw_body, str):
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            logger.warning("Invalid JSON payload received: %s", exc)
            return _response(
                400,
                {"error": "Invalid JSON body.", "details": str(exc)},
            )
    elif isinstance(raw_body, dict):
        payload = raw_body
    else:
        return _response(400, {"error": "Request body must be a valid JSON object."})

    # Validate that all 8 required California Housing feature keys are present
    missing_keys = [key for key in REQUIRED_FEATURES if key not in payload]
    if missing_keys:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.warning(
            "Validation failed | status=400 | latency_ms=%.2f | missing_keys=%s",
            elapsed_ms,
            missing_keys,
        )
        return _response(
            400,
            {
                "error": "Missing required California Housing feature keys.",
                "missing_keys": missing_keys,
                "required_keys": REQUIRED_FEATURES,
            },
        )

    # Forward validated payload to <EC2_API_URL>/predict
    target_url = f"{ec2_api_url}/predict"
    req_data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url=target_url,
        data=req_data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            upstream_status = resp.status
            upstream_body = json.loads(resp.read().decode("utf-8"))
        round_trip_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.info(
            "Proxy success | upstream_status=%d | lambda_round_trip_ms=%.2f | target=%s",
            upstream_status,
            round_trip_ms,
            target_url,
        )
        combined = {
            "proxy": "aws-lambda",
            "upstream_status": upstream_status,
            "lambda_round_trip_ms": round_trip_ms,
            "prediction": upstream_body,
        }
        return _response(upstream_status, combined)

    except urllib.error.HTTPError as exc:
        round_trip_ms = round((time.perf_counter() - start) * 1000.0, 2)
        err_text = exc.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(err_text)
        except json.JSONDecodeError:
            err_json = {"detail": err_text}
        logger.warning(
            "Upstream HTTP error | upstream_status=%d | lambda_round_trip_ms=%.2f | error=%s",
            exc.code,
            round_trip_ms,
            err_json,
        )
        return _response(
            exc.code,
            {
                "proxy": "aws-lambda",
                "upstream_status": exc.code,
                "lambda_round_trip_ms": round_trip_ms,
                "upstream_error": err_json,
            },
        )

    except urllib.error.URLError as exc:
        round_trip_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.error(
            "Upstream connection failed | latency_ms=%.2f | target=%s | reason=%s",
            round_trip_ms,
            target_url,
            exc.reason,
        )
        return _response(
            502,
            {
                "proxy": "aws-lambda",
                "error": f"Failed to reach EC2 FastAPI service at {target_url}",
                "reason": str(exc.reason),
                "lambda_round_trip_ms": round_trip_ms,
            },
        )

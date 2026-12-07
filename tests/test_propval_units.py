"""
Unit tests verifying data validation, SageMaker handlers, Lambda proxy logic,
and FastAPI SageMaker integration toggle.
"""

from __future__ import annotations

import io
import json
import os
from unittest.mock import MagicMock

import pandas as pd
import pytest

from aws.lambda_function import lambda_handler
from aws.sagemaker_train import input_fn, output_fn, predict_fn
from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe


def test_validate_dataframe_rejects_out_of_range():
    bad = pd.DataFrame(
        [
            {
                "MedInc": -1.0,
                "HouseAge": 20.0,
                "AveRooms": 5.0,
                "AveBedrms": 1.0,
                "Population": 500.0,
                "AveOccup": 2.5,
                "Latitude": 37.8,
                "Longitude": -122.2,
            }
        ]
    )
    with pytest.raises(ValueError, match="Domain-range validation failed"):
        validate_dataframe(bad, require_target=False)


def test_sagemaker_input_output_roundtrip():
    sample = {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.984127,
        "AveBedrms": 1.02381,
        "Population": 322.0,
        "AveOccup": 2.555556,
        "Latitude": 37.88,
        "Longitude": -122.23,
    }
    df = input_fn(json.dumps(sample), "application/json")
    assert list(df.columns) == FEATURE_COLUMNS
    fake_model = MagicMock()
    fake_model.predict.return_value = [4.3367]
    preds = predict_fn(df, fake_model)
    out = json.loads(output_fn(preds, "application/json"))
    assert out["predicted_median_value"] == 4.3367
    assert out["inference_source"] == "sagemaker"


def test_lambda_rejects_missing_keys(monkeypatch):
    monkeypatch.setenv("EC2_API_URL", "http://127.0.0.1:8000")
    resp = lambda_handler({"body": json.dumps({"HouseAge": 30.0})})
    assert resp["statusCode"] == 400
    body = json.loads(resp["body"])
    assert "MedInc" in body["missing_keys"]


def test_fastapi_sagemaker_mode_mock():
    from app import main as api_main

    fake_client = MagicMock()
    fake_body = io.BytesIO(
        json.dumps({"predictions": [3.1415], "inference_source": "sagemaker"}).encode("utf-8")
    )
    fake_client.invoke_endpoint.return_value = {"Body": fake_body}

    orig_mode = api_main.state.inference_mode
    orig_client = api_main.state.sagemaker_client
    orig_ep = api_main.state.sagemaker_endpoint_name
    try:
        api_main.state.inference_mode = "sagemaker"
        api_main.state.sagemaker_client = fake_client
        api_main.state.sagemaker_endpoint_name = "propval-test-endpoint"
        preds, src = api_main._predict_records(
            [
                {
                    "MedInc": 5.0,
                    "HouseAge": 25.0,
                    "AveRooms": 6.0,
                    "AveBedrms": 1.0,
                    "Population": 400.0,
                    "AveOccup": 2.5,
                    "Latitude": 37.5,
                    "Longitude": -122.0,
                }
            ]
        )
        assert preds == [3.1415]
        assert src == "sagemaker"
        fake_client.invoke_endpoint.assert_called_once()
    finally:
        api_main.state.inference_mode = orig_mode
        api_main.state.sagemaker_client = orig_client
        api_main.state.sagemaker_endpoint_name = orig_ep

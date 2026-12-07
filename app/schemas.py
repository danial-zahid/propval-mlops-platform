"""
PropVal Analytics — Pydantic v2 Request & Response Schemas
==========================================================
Defines strict validation bounds for all 8 California Housing features and
typed response contracts for all six FastAPI endpoints.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class HousingFeatures(BaseModel):
    """Exact 8 California Housing numeric input features with realistic bounds."""

    model_config = ConfigDict(extra="forbid")

    MedInc: float = Field(
        ...,
        gt=0.0,
        le=50.0,
        description="Median income in block group (tens of thousands of USD, > 0).",
        examples=[8.3252],
    )
    HouseAge: float = Field(
        ...,
        ge=0.0,
        le=120.0,
        description="Median house age in block group (years, >= 0).",
        examples=[41.0],
    )
    AveRooms: float = Field(
        ...,
        gt=0.0,
        le=200.0,
        description="Average number of rooms per household (> 0).",
        examples=[6.9841],
    )
    AveBedrms: float = Field(
        ...,
        gt=0.0,
        le=100.0,
        description="Average number of bedrooms per household (> 0).",
        examples=[1.0238],
    )
    Population: float = Field(
        ...,
        gt=0.0,
        le=100000.0,
        description="Block group population (> 0).",
        examples=[322.0],
    )
    AveOccup: float = Field(
        ...,
        gt=0.0,
        le=2000.0,
        description="Average number of household members (> 0).",
        examples=[2.5556],
    )
    Latitude: float = Field(
        ...,
        ge=32.0,
        le=42.5,
        description="Block group latitude within California [32.0, 42.5].",
        examples=[37.88],
    )
    Longitude: float = Field(
        ...,
        ge=-125.0,
        le=-114.0,
        description="Block group longitude within California [-125.0, -114.0].",
        examples=[-122.23],
    )


class BatchPredictionRequest(BaseModel):
    """Batch request containing between 1 and 50 California Housing records."""

    records: List[HousingFeatures] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="List of 1 to 50 property feature records.",
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class PredictionResponse(BaseModel):
    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: str


class BatchSummaryStats(BaseModel):
    count: int
    mean: float
    min: float
    max: float


class BatchPredictionResponse(BaseModel):
    predictions: List[float]
    summary: BatchSummaryStats
    model_version: str
    latency_ms: float
    inference_source: str


class EvaluationMetrics(BaseModel):
    rmse: float
    mae: float
    r2: float


class ModelInfoResponse(BaseModel):
    model_version: str
    model_family: str
    feature_names: List[str]
    metrics: EvaluationMetrics
    promoted_at: str
    trained_at: Optional[str] = None
    inference_mode: str


class LiveServingStats(BaseModel):
    total_predictions_served: int
    total_requests: int
    mean_latency_ms: float
    startup_time: str


class StatsResponse(BaseModel):
    live_serving: LiveServingStats
    airflow_batch_summary: Optional[Dict[str, Any]] = None


class ModelReloadResponse(BaseModel):
    status: str
    previous_model_version: str
    new_model_version: str
    model_family: str
    reloaded_at: str

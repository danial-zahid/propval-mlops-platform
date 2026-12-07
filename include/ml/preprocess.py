"""
PropVal Analytics — Data Validation & Preprocessing Module
==========================================================
Provides schema validation, null checks, domain-range assertions, and the
shared scikit-learn preprocessing transformer so preprocessing always travels
inside the serialized model Pipeline.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.impute import SimpleImputer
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

# Domain-range bounds for California Housing census block features
DOMAIN_BOUNDS = {
    "MedInc": (0.0, None, False),       # strictly > 0
    "HouseAge": (0.0, 120.0, True),     # >= 0 and <= 120
    "AveRooms": (0.0, None, False),     # strictly > 0
    "AveBedrms": (0.0, None, False),    # strictly > 0
    "Population": (0.0, None, False),   # strictly > 0
    "AveOccup": (0.0, None, False),     # strictly > 0
    "Latitude": (32.0, 42.5, True),     # California latitude bounds
    "Longitude": (-125.0, -114.0, True),  # California longitude bounds
}


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate column schema, non-empty shape, null values, numeric dtypes, and domain bounds."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    expected = FEATURE_COLUMNS + ([TARGET_COLUMN] if require_target else [])
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    null_counts = df[expected].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values detected in columns: {cols_with_nulls}")

    non_numeric = [
        col for col in expected if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric columns detected: {non_numeric}")

    # Domain-range assertions across California Housing features
    violations = []
    for col, (low, high, inclusive_low) in DOMAIN_BOUNDS.items():
        series = df[col]
        if low is not None:
            bad_low = (series < low).sum() if inclusive_low else (series <= low).sum()
            if bad_low > 0:
                op = "<" if inclusive_low else "<="
                violations.append(f"{col} has {int(bad_low)} values {op} {low}")
        if high is not None:
            bad_high = (series > high).sum()
            if bad_high > 0:
                violations.append(f"{col} has {int(bad_high)} values > {high}")

    if require_target:
        bad_target = (df[TARGET_COLUMN] <= 0).sum()
        if bad_target > 0:
            violations.append(f"{TARGET_COLUMN} has {int(bad_target)} values <= 0")

    if violations:
        raise ValueError(f"Domain-range validation failed: {'; '.join(violations)}")


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Validate a labeled DataFrame and return ordered (X, y)."""
    validate_dataframe(df, require_target=True)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor() -> Pipeline:
    """Return a reusable scikit-learn preprocessing pipeline for numeric features."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

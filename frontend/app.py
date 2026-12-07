"""
PropVal Analytics — Slim Frontend Card (Streamlit)
==================================================
Concise single-page web interface strictly decoupled from ML model artifacts.
All operations communicate with the FastAPI backend exclusively over HTTP
using API_BASE_URL (default: http://127.0.0.1:8000).

Run locally:
    streamlit run frontend/app.py --server.port 8501
"""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="PropVal Analytics — Housing Valuation",
    page_icon="🏠",
    layout="wide",
)


def _api_get(path: str) -> Tuple[int, Dict[str, Any]]:
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{API_BASE_URL}{path}")
            return resp.status_code, resp.json()
    except Exception as exc:
        return 0, {"detail": f"Cannot reach FastAPI server at {API_BASE_URL}: {exc}"}


def _api_post(path: str, payload: Dict[str, Any] | None = None) -> Tuple[int, Dict[str, Any]]:
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(f"{API_BASE_URL}{path}", json=payload)
            return resp.status_code, resp.json()
    except Exception as exc:
        return 0, {"detail": f"Cannot reach FastAPI server at {API_BASE_URL}: {exc}"}


st.title("🏠 PropVal Analytics — California Housing Valuation")
st.caption(f"Connected FastAPI Backend: `{API_BASE_URL}` (Strict HTTP Decoupling)")

left_col, right_col = st.columns([1.15, 1.0], gap="large")

# ---------------------------------------------------------------------------
# Left Column: Interactive Prediction Card (8 California Housing Features)
# ---------------------------------------------------------------------------
with left_col:
    st.subheader("Property Valuation Predictor")
    st.markdown(
        "Enter the 8 California census block group features and click **Predict**. "
        "Out-of-range values (e.g., `MedInc <= 0` or invalid coordinates) are validated "
        "by FastAPI Pydantic v2 and return HTTP `422`."
    )

    with st.form("valuation_form"):
        c1, c2 = st.columns(2)
        with c1:
            med_inc = st.number_input(
                "MedInc (Median Income, $10k)",
                value=8.3252,
                step=0.25,
                format="%.4f",
            )
            ave_rooms = st.number_input(
                "AveRooms (Avg Rooms / Household)",
                value=6.9841,
                step=0.25,
                format="%.4f",
            )
            population = st.number_input(
                "Population (Block Group Pop.)",
                value=322.0,
                step=10.0,
                format="%.1f",
            )
            latitude = st.number_input(
                "Latitude (CA: 32.0 to 42.5)",
                value=37.88,
                step=0.1,
                format="%.4f",
            )
        with c2:
            house_age = st.number_input(
                "HouseAge (Median House Age, yrs)",
                value=41.0,
                step=1.0,
                format="%.1f",
            )
            ave_bedrms = st.number_input(
                "AveBedrms (Avg Bedrooms / Household)",
                value=1.0238,
                step=0.1,
                format="%.4f",
            )
            ave_occup = st.number_input(
                "AveOccup (Avg Occupancy)",
                value=2.5556,
                step=0.1,
                format="%.4f",
            )
            longitude = st.number_input(
                "Longitude (CA: -125.0 to -114.0)",
                value=-122.23,
                step=0.1,
                format="%.4f",
            )

        submitted = st.form_submit_button("Predict Valuation", type="primary", use_container_width=True)

    if submitted:
        payload = {
            "MedInc": med_inc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": latitude,
            "Longitude": longitude,
        }
        status_code, data = _api_post("/predict", payload)
        if status_code == 200:
            pred_val = data["predicted_median_value"]
            est_usd = pred_val * 100_000
            st.success("Prediction succeeded (HTTP 200 OK)")
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Median Value", f"{pred_val:.4f}", f"≈ ${est_usd:,.0f}")
            m2.metric("Active Model Version", f"v{data['model_version']}")
            m3.metric("Inference Latency", f"{data['latency_ms']:.2f} ms")
            st.caption(f"Inference Source: `{data.get('inference_source', 'local')}`")
        elif status_code == 422:
            st.error("Validation Error (HTTP 422 Unprocessable Entity)")
            details = data.get("detail", [])
            if isinstance(details, list):
                for err in details:
                    loc = " -> ".join(str(x) for x in err.get("loc", []))
                    st.warning(f"**{loc}**: {err.get('msg', 'Invalid input')}")
            else:
                st.json(data)
        else:
            st.error(f"Request failed (HTTP {status_code}): {data.get('detail', data)}")

# ---------------------------------------------------------------------------
# Right Column: Model & Batch Stats Card + Reload Champion Model Button
# ---------------------------------------------------------------------------
with right_col:
    header_c1, header_c2 = st.columns([0.7, 0.3])
    with header_c1:
        st.subheader("Model & Batch Stats Card")
    with header_c2:
        if st.button("Refresh Stats", use_container_width=True):
            st.rerun()

    # Reload Champion Model control (wired to POST /model/reload)
    if st.button("Reload Champion Model", type="secondary", use_container_width=True):
        reload_code, reload_data = _api_post("/model/reload")
        if reload_code == 200:
            st.success(
                f"Model reloaded (HTTP 200): v{reload_data['previous_model_version']} "
                f"→ v{reload_data['new_model_version']} ({reload_data['model_family']})"
            )
            st.json(reload_data)
        else:
            st.error(f"Reload failed (HTTP {reload_code}): {reload_data}")

    # Active Model Metadata (GET /model/info)
    info_code, info_data = _api_get("/model/info")
    with st.container(border=True):
        st.markdown("**Active Champion Model (`GET /model/info`)**")
        if info_code == 200:
            metrics = info_data.get("metrics", {})
            c1, c2 = st.columns(2)
            c1.metric("Version", f"v{info_data['model_version']}")
            c2.metric("Model Family", info_data["model_family"])
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Held-Out R²", f"{metrics.get('r2', 0):.4f}")
            mc2.metric("RMSE", f"{metrics.get('rmse', 0):.4f}")
            mc3.metric("MAE", f"{metrics.get('mae', 0):.4f}")
            st.caption(
                f"Mode: `{info_data.get('inference_mode', 'local')}` | "
                f"Promoted: `{info_data.get('promoted_at', 'N/A')}`"
            )
        else:
            st.error(f"Could not fetch `/model/info` (HTTP {info_code}): {info_data}")

    # Live Serving & Airflow Batch Summary (GET /stats)
    stats_code, stats_data = _api_get("/stats")
    with st.container(border=True):
        st.markdown("**Live Serving & Airflow Batch Stats (`GET /stats`)**")
        if stats_code == 200:
            live = stats_data.get("live_serving", {})
            s1, s2, s3 = st.columns(3)
            s1.metric("Predictions Served", live.get("total_predictions_served", 0))
            s2.metric("API Requests", live.get("total_requests", 0))
            s3.metric("Mean Latency", f"{live.get('mean_latency_ms', 0):.2f} ms")

            batch = stats_data.get("airflow_batch_summary")
            st.divider()
            st.markdown("**Latest Airflow Batch Scoring Summary**")
            if batch:
                b1, b2, b3 = st.columns(3)
                b1.metric("Records Scored", f"{batch.get('record_count', 0):,}")
                b2.metric("Mean Prediction", f"{batch.get('mean_prediction', 0):.4f}")
                b3.metric("Extreme Count", batch.get("extreme_prediction_count", 0))
                st.caption(
                    f"Range: [{batch.get('min_prediction', 0):.4f}, "
                    f"{batch.get('max_prediction', 0):.4f}] | "
                    f"Batch Model: `v{batch.get('model_version', 'N/A')}` | "
                    f"Generated: `{batch.get('generated_at', 'N/A')}`"
                )
            else:
                st.info("No Airflow batch summary found yet (`artifacts/batch_stats.json`).")
        else:
            st.error(f"Could not fetch `/stats` (HTTP {stats_code}): {stats_data}")

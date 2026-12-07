# PropVal Analytics — Lean Non-Root FastAPI Inference Container
# Pinned Python 3.12 slim base image (no :latest tag)
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=artifacts/champion/model.joblib \
    METADATA_PATH=artifacts/champion/metrics.json \
    BATCH_STATS_PATH=artifacts/batch_stats.json \
    PREDICTION_LOG_PATH=artifacts/prediction_log.jsonl \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    INFERENCE_MODE=local

WORKDIR /app

# Create a dedicated non-root user and group
RUN groupadd --system propval && useradd --system --gid propval --create-home propval

# Install pinned Python backend dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy FastAPI application, ML utilities, and champion model artifacts
COPY app/ /app/app/
COPY include/ /app/include/
COPY artifacts/ /app/artifacts/

# Ensure non-root user owns the working and artifact directories for audit logging
RUN mkdir -p /app/artifacts/champion /app/artifacts/predictions && \
    chown -R propval:propval /app

USER propval

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

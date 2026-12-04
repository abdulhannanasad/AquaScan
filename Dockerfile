# AquaScan / FloodSight inference API (FastAPI + PyTorch, CPU only).
#   docker build -t aquascan-api .
#   docker run -p 8000:8000 -e ALLOW_UNTRAINED=1 aquascan-api     # smoke test with random weights
# Model weights are NOT baked in: they come from ./models (dvc pull) or the MLflow Model Registry.

# ---- build stage: dependencies into a virtualenv ---------------------------------------------
FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build
COPY requirements-api.txt .
# CPU-only PyTorch first (the default PyPI wheel pulls ~3 GB of CUDA libraries), then the rest.
# hadolint ignore=DL3013
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-api.txt

# ---- runtime stage -----------------------------------------------------------------------------
FROM python:3.11-slim AS runtime
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENCV_IO_MAX_IMAGE_PIXELS=100000000 \
    MODEL_CACHE_DIR=/cache \
    LOG_DIR=/app/logs
# hadolint ignore=DL3008
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --create-home app \
 && mkdir -p /app/models /app/logs /cache \
 && chown -R app:app /app /cache
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=app:app floodsight ./floodsight
COPY --chown=app:app serving ./serving
COPY --chown=app:app params.yaml ./params.yaml
COPY --chown=app:app metrics ./metrics
USER app
EXPOSE 8000
# Healthy only once both models are loaded (/health answers 503 until then).
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"
# One worker on purpose: drift windows and metrics live in process memory.
CMD ["uvicorn", "serving.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

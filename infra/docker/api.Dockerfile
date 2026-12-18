# syntax=docker/dockerfile:1.7
# VirtualCell3D API image (FastAPI + uvicorn via the `vcell-api` console script).
# Build context is the repository root:
#   docker build -f infra/docker/api.Dockerfile -t virtualcell3d/api:local .
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_TORCH_BACKEND=cpu \
    PATH="/opt/venv/bin:${PATH}" \
    VCELL_ARTIFACT_DIR=/artifacts \
    VCELL_ENV=production \
    VCELL_HOST=0.0.0.0 \
    VCELL_PORT=8000

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml ./
COPY services/ml/pyproject.toml services/ml/pyproject.toml
COPY services/api/pyproject.toml services/api/pyproject.toml
RUN uv sync --all-packages --no-dev --no-install-workspace --python /usr/local/bin/python3.11

COPY services/ml/virtualcell_ml services/ml/virtualcell_ml
COPY services/api/virtualcell_api services/api/virtualcell_api
RUN uv sync --all-packages --no-dev --python /usr/local/bin/python3.11 \
    && mkdir -p /artifacts \
    && useradd --create-home --uid 10001 vcell \
    && chown -R vcell:vcell /app

USER vcell

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=6 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"

CMD ["vcell-api"]

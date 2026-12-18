# syntax=docker/dockerfile:1.7
# VirtualCell3D ML image: fixture -> preprocess -> layout -> train/eval -> AL simulation.
# Build context is the repository root:
#   docker build -f infra/docker/ml.Dockerfile -t virtualcell3d/ml:local .
FROM python:3.11-slim AS runtime

# UV_TORCH_BACKEND=cpu: CPU-only PyTorch wheels keep the image small (no CUDA runtime needed).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_TORCH_BACKEND=cpu \
    PATH="/opt/venv/bin:${PATH}" \
    VCELL_ARTIFACT_DIR=/artifacts \
    VCELL_RAW_DIR=/data/raw

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /uvx /bin/

WORKDIR /app

# 1) Dependency layer: only the project metadata, so source edits reuse the cached install.
COPY pyproject.toml ./
COPY services/ml/pyproject.toml services/ml/pyproject.toml
COPY services/api/pyproject.toml services/api/pyproject.toml
RUN uv sync --all-packages --no-dev --no-install-workspace --python /usr/local/bin/python3.11

# 2) Workspace sources, then install the two workspace packages into /opt/venv.
COPY services/ml/virtualcell_ml services/ml/virtualcell_ml
COPY services/api/virtualcell_api services/api/virtualcell_api
RUN uv sync --all-packages --no-dev --python /usr/local/bin/python3.11 \
    && mkdir -p /artifacts /data/raw

COPY infra/docker/entrypoint-ml.sh /usr/local/bin/entrypoint-ml.sh
RUN chmod +x /usr/local/bin/entrypoint-ml.sh

VOLUME ["/artifacts", "/data/raw"]

# The entrypoint runs the deterministic pipeline only when /artifacts/manifest.json is
# missing (or VCELL_FORCE_PIPELINE=1), then exits 0. Compose/K8s wait for completion.
ENTRYPOINT ["bash", "/usr/local/bin/entrypoint-ml.sh"]

#!/usr/bin/env bash
# Entrypoint for the VirtualCell3D ML image.
#
# Ensures the deterministic pipeline artifacts exist in $VCELL_ARTIFACT_DIR:
#   - if manifest.json is missing (or VCELL_FORCE_PIPELINE=1), runs
#     `python -m virtualcell_ml.cli pipeline --seed <VCELL_SEED>`
#   - otherwise reuses the artifacts already on the shared volume
# The container exits 0 once artifacts are ready. Compose/K8s start the API with
# `depends_on: condition: service_completed_successfully` (or a Job).
set -euo pipefail

ARTIFACT_DIR="${VCELL_ARTIFACT_DIR:-/artifacts}"
RAW_DIR="${VCELL_RAW_DIR:-/data/raw}"
MANIFEST="${ARTIFACT_DIR}/manifest.json"
SEED="${VCELL_SEED:-13}"

export VCELL_ARTIFACT_DIR="${ARTIFACT_DIR}"
export VCELL_RAW_DIR="${RAW_DIR}"

mkdir -p "${ARTIFACT_DIR}" "${RAW_DIR}"

PIPE_ARGS=(--seed "${SEED}")
if [[ "${VCELL_FORCE_PIPELINE:-0}" == "1" ]]; then
  PIPE_ARGS+=(--force)
fi
if [[ "${VCELL_SKIP_SIM:-0}" == "1" ]]; then
  PIPE_ARGS+=(--skip-sim)
fi

if [[ "${VCELL_FORCE_PIPELINE:-0}" == "1" || ! -f "${MANIFEST}" ]]; then
  echo "[entrypoint-ml] artifacts missing or rebuild requested -> pipeline ${PIPE_ARGS[*]}"
  echo "[entrypoint-ml] artifact dir: ${ARTIFACT_DIR} | raw dir: ${RAW_DIR}"
  python -m virtualcell_ml.cli pipeline "${PIPE_ARGS[@]}"
else
  echo "[entrypoint-ml] ${MANIFEST} found -> reusing existing artifacts (set VCELL_FORCE_PIPELINE=1 to rebuild)"
fi

if [[ ! -f "${MANIFEST}" ]]; then
  echo "[entrypoint-ml] ERROR: ${MANIFEST} was not produced" >&2
  exit 1
fi

echo "[entrypoint-ml] artifacts ready: ${MANIFEST}"

#!/usr/bin/env bash
# Seed-reproducible active-learning policy simulation (T7.3).
#
# Re-runs `python -m virtualcell_ml.cli al-simulate` with the same defaults the
# deterministic pipeline uses (seed 13, 50 paired seeds, budget 30, batch 6, pool 60)
# and overwrites artifacts/al/simulation.json + the manifest entry the API serves at
# GET /api/v1/al/simulation.
#
# Usage:
#   scripts/reproduce_al_simulation.sh [extra al-simulate flags]
#
# Environment overrides:
#   VCELL_ARTIFACT_DIR   default <repo>/artifacts
#   VCELL_SEED           base seed                     (default 13)
#   SEEDS                paired seeds                  (default 50)
#   BUDGET               wet-lab budget per seed       (default 30)
#   BATCH                batch size                    (default 6)
#   POOL                 hidden-candidate pool size    (default 60)
#   DATASET              dataset id                    (default fixture-crispr-pilot)
#
# Requirements: Python 3.11 + uv (https://docs.astral.sh/uv/). If the fixture dataset has
# not been built yet, the deterministic pipeline is run first with --skip-sim so only the
# requested simulation is computed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export VCELL_ARTIFACT_DIR="${VCELL_ARTIFACT_DIR:-${REPO_ROOT}/artifacts}"
export VCELL_RAW_DIR="${VCELL_RAW_DIR:-${REPO_ROOT}/data/raw}"

SEED="${VCELL_SEED:-13}"
SEEDS="${SEEDS:-50}"
BUDGET="${BUDGET:-30}"
BATCH="${BATCH:-6}"
POOL="${POOL:-60}"
DATASET="${DATASET:-fixture-crispr-pilot}"

if ! command -v uv >/dev/null 2>&1; then
  echo "[reproduce-al] error: 'uv' not found on PATH; install from https://docs.astral.sh/uv/" >&2
  exit 127
fi

if [[ ! -f "${VCELL_ARTIFACT_DIR}/datasets/${DATASET}/perturbations.parquet" ]]; then
  if [[ "${DATASET}" == "fixture-crispr-pilot" ]]; then
    echo "[reproduce-al] dataset '${DATASET}' not built yet -> running deterministic pipeline (--skip-sim)"
    uv run python -m virtualcell_ml.cli pipeline --seed "${SEED}" --skip-sim
  else
    echo "[reproduce-al] error: dataset '${DATASET}' is not present under ${VCELL_ARTIFACT_DIR}/datasets" >&2
    echo "[reproduce-al] ingest it first: uv run python -m virtualcell_ml.cli ingest --h5ad <path> --dataset-id ${DATASET}" >&2
    exit 2
  fi
fi

echo "[reproduce-al] al-simulate --seed ${SEED} --seeds ${SEEDS} --budget ${BUDGET} --batch-size ${BATCH} --pool-size ${POOL} --dataset ${DATASET} $*"
uv run python -m virtualcell_ml.cli al-simulate \
  --seed "${SEED}" \
  --seeds "${SEEDS}" \
  --budget "${BUDGET}" \
  --batch-size "${BATCH}" \
  --pool-size "${POOL}" \
  --dataset "${DATASET}" \
  "$@"

echo "[reproduce-al] wrote ${VCELL_ARTIFACT_DIR}/al/simulation.json (served at GET /api/v1/al/simulation)"

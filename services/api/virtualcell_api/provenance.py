"""Provenance helpers: every response carries dataset_version, model_checkpoint_hash, code_commit."""

from __future__ import annotations

import json
from typing import Any

PROVENANCE_HEADER = "X-VCell-Provenance"


def build_provenance(
    *,
    dataset_version: str,
    model_checkpoint_hash: str = "none",
    code_commit: str = "dev",
    seed: int | None = None,
    calibration_status: str | None = None,
) -> dict[str, Any]:
    if not model_checkpoint_hash:
        model_checkpoint_hash = "none"
    return {
        "dataset_version": dataset_version or "none",
        "model_checkpoint_hash": model_checkpoint_hash,
        "code_commit": code_commit or "dev",
        "seed": seed,
        "calibration_status": calibration_status,
    }


def provenance_header_value(provenance: dict[str, Any]) -> str:
    return json.dumps(provenance, sort_keys=True, separators=(",", ":"))

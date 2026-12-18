"""Live blind-oracle endpoint: hidden unseen screen with a fresh seed / cell-line swap.

Every call runs the full 10-round active-learning loop (adaptive vs uniform random vs
ridge-linear) on a deterministic synthetic screen derived from ``(cell_line, blind_seed)``.
Probe perturbations are never acquired, so the score curves measure performance on unseen
perturbations. The oracle is synthetic (see ``virtualcell_ml.oracle``), not real K562/RPE1
measurements.
"""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from virtualcell_ml.oracle import (
    CELL_LINES,
    DEFAULT_BLIND_SEED,
    OracleSpec,
    run_blind_oracle,
)

from ..auth import Principal, get_current_principal
from ..deps import get_store
from ..schemas import BlindOracleResponse
from ..store import ArtifactStore

router = APIRouter(tags=["oracle"])


@router.get("/oracle/blind", response_model=BlindOracleResponse, operation_id="runBlindOracle")
def run_blind_oracle_endpoint(
    cell_line: str = Query(default="K562", description="Synthetic cell-line context: K562 or RPE1"),
    blind_seed: int = Query(
        default=DEFAULT_BLIND_SEED,
        ge=0,
        le=2_000_000_000,
        description="Fresh blind test split seed; each seed defines a new unseen screen",
    ),
    n_seeds: int = Query(default=1, ge=1, le=8, description="Paired blind seeds (replicate k uses seed + 7919k)"),
    rounds: int = Query(default=10, ge=1, le=10),
    batch_size: int = Query(default=20, ge=1, le=20),
    alpha: float = Query(default=3.0, ge=0.05, le=100.0),
    principal: Principal = Depends(get_current_principal),
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    del principal  # read-only synthetic benchmark; any authenticated role may run it
    line = cell_line.strip().upper()
    if line not in CELL_LINES:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "invalid_cell_line",
                "message": f"cell_line must be one of {sorted(CELL_LINES)}",
            },
        )
    spec = OracleSpec(rounds=rounds, batch_size=batch_size, alpha=alpha)
    try:
        spec.validate()
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_oracle_spec", "message": str(exc)},
        ) from exc

    started = time.perf_counter()
    doc = run_blind_oracle(cell_line=line, blind_seed=blind_seed, n_seeds=n_seeds, spec=spec)
    doc["runtime_sec"] = round(time.perf_counter() - started, 3)
    return {"provenance": store.provenance(), **doc}

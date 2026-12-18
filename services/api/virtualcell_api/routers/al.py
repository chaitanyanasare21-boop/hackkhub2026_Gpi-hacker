"""Active-learning endpoints: runs, proposal rounds, observation upload, ledger, simulation."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from .. import al_service
from ..auth import (
    Principal,
    enforce_dataset_access,
    get_current_principal,
    require_role,
)
from ..db import get_session
from ..deps import get_store
from ..schemas import (
    ALLedgerResponse,
    ALObservationsRequest,
    ALObservationsResponse,
    ALRoundResponse,
    ALRunCreate,
    ALRunDetailResponse,
    ALSimulationResponse,
)
from ..store import ArtifactStore

router = APIRouter(tags=["active-learning"])


def _enforce_run_access(store: ArtifactStore, principal: Principal, dataset_id: str) -> None:
    enforce_dataset_access(principal, store.dataset_acl(dataset_id), dataset_id)


@router.get("/al/runs", operation_id="listALRuns")
def list_al_runs(
    dataset: str | None = Query(default=None),
    principal: Principal = Depends(get_current_principal),
    session: Session = Depends(get_session),
    store: ArtifactStore = Depends(get_store),
) -> list[dict[str, Any]]:
    runs = al_service.list_runs(session, dataset_id=dataset)
    visible: list[dict[str, Any]] = []
    for run in runs:
        try:
            _enforce_run_access(store, principal, run["dataset_id"])
        except HTTPException:
            continue
        visible.append(run)
    return visible


@router.post(
    "/al/runs",
    response_model=ALRunDetailResponse,
    status_code=status.HTTP_201_CREATED,
    operation_id="createALRun",
)
def create_al_run(
    payload: ALRunCreate,
    principal: Principal = Depends(require_role("analyst")),
    session: Session = Depends(get_session),
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    _enforce_run_access(store, principal, payload.dataset_id)
    detail = al_service.create_run(session, store, principal, payload)
    return {"provenance": store.provenance(payload.dataset_id), **detail}


@router.get("/al/runs/{run_id}", response_model=ALRunDetailResponse, operation_id="getALRun")
def get_al_run(
    run_id: str,
    principal: Principal = Depends(get_current_principal),
    session: Session = Depends(get_session),
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    detail = al_service.get_run(session, run_id)
    _enforce_run_access(store, principal, detail["run"]["dataset_id"])
    return {"provenance": store.provenance(detail["run"]["dataset_id"]), **detail}


@router.post(
    "/al/runs/{run_id}/rounds",
    response_model=ALRoundResponse,
    status_code=status.HTTP_201_CREATED,
    operation_id="proposeALRound",
)
def propose_al_round(
    run_id: str,
    principal: Principal = Depends(require_role("analyst")),
    session: Session = Depends(get_session),
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    current = al_service.get_run(session, run_id)
    _enforce_run_access(store, principal, current["run"]["dataset_id"])
    result = al_service.propose_round(session, store, principal, run_id)
    return {"provenance": store.provenance(result["run"]["dataset_id"]), **result}


@router.post(
    "/al/runs/{run_id}/rounds/{round_index}/observations",
    response_model=ALObservationsResponse,
    operation_id="submitALObservations",
)
def submit_al_observations(
    run_id: str,
    round_index: int,
    payload: ALObservationsRequest,
    principal: Principal = Depends(require_role("analyst")),
    session: Session = Depends(get_session),
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    current = al_service.get_run(session, run_id)
    _enforce_run_access(store, principal, current["run"]["dataset_id"])
    observations = [o.model_dump() for o in payload.observations]
    result = al_service.submit_observations(
        session,
        principal,
        run_id,
        round_index,
        observations,
        note=payload.note,
    )
    return {"provenance": store.provenance(current["run"]["dataset_id"]), **result}


@router.get("/al/runs/{run_id}/ledger", response_model=ALLedgerResponse, operation_id="getALLedger")
def get_al_ledger(
    run_id: str,
    principal: Principal = Depends(get_current_principal),
    session: Session = Depends(get_session),
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    detail = al_service.get_run(session, run_id)
    _enforce_run_access(store, principal, detail["run"]["dataset_id"])
    ledger = al_service.get_ledger(session, run_id)
    return {"provenance": store.provenance(detail["run"]["dataset_id"]), **ledger}


@router.get("/al/simulation", response_model=ALSimulationResponse, operation_id="getALSimulation")
def get_al_simulation(
    dataset: str | None = Query(default=None),
    principal: Principal = Depends(get_current_principal),
    store: ArtifactStore = Depends(get_store),
) -> dict[str, Any]:
    ds = store.get_dataset(dataset)
    enforce_dataset_access(principal, store.dataset_acl(ds.dataset_id), ds.dataset_id)
    return store.simulation(ds.dataset_id)

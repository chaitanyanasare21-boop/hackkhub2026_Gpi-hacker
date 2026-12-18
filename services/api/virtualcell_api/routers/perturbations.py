"""Perturbation listing and binary prediction bundles."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response
from virtualcell_ml.codec import peek_header

from ..auth import Principal, enforce_dataset_access, get_current_principal
from ..deps import get_store
from ..provenance import provenance_header_value
from ..schemas import PerturbationsResponse
from ..store import ArtifactStore

router = APIRouter(tags=["perturbations"])


@router.get("/perturbations", response_model=PerturbationsResponse, operation_id="listPerturbations")
def list_perturbations(
    query: str | None = Query(default=None),
    split: str | None = Query(default=None, pattern="^(train|val|calib|test|held_out)$"),
    dataset: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    principal: Principal = Depends(get_current_principal),
    store: ArtifactStore = Depends(get_store),
) -> dict:
    ds = store.get_dataset(dataset)
    enforce_dataset_access(principal, store.dataset_acl(ds.dataset_id), ds.dataset_id)
    ds, rows = store.list_perturbations(
        dataset_id=ds.dataset_id, query=query, split=split, limit=limit
    )
    return {
        "provenance": store.provenance(ds.dataset_id, None),
        "dataset_version": ds.meta["dataset_version"],
        "perturbations": rows,
    }


@router.get(
    "/perturbations/{perturbation_id}/prediction",
    operation_id="getPrediction",
    responses={200: {"content": {"application/octet-stream": {}}}},
)
def get_prediction(
    perturbation_id: str,
    dataset: str | None = Query(default=None),
    model: str | None = Query(default=None),
    principal: Principal = Depends(get_current_principal),
    store: ArtifactStore = Depends(get_store),
) -> Response:
    ds = store.get_dataset(dataset)
    enforce_dataset_access(principal, store.dataset_acl(ds.dataset_id), ds.dataset_id)
    model_view = store.get_model(model)
    bundle = store.prediction_bundle(perturbation_id, ds.dataset_id, model_view.model_id)
    header = peek_header(bundle)
    provenance = header.get("provenance") or store.provenance(ds.dataset_id, model_view.model_id)
    return Response(
        content=bundle,
        media_type="application/octet-stream",
        headers={
            "X-VCell-Provenance": provenance_header_value(provenance),
            "Cache-Control": "no-store",
            "Content-Disposition": f'inline; filename="prediction-{perturbation_id}.bin"',
        },
    )

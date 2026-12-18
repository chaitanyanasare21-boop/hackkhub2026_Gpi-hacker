"""GET /api/v1/eval/metrics — backend-computed held-out metrics, baselines, CIs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from ..auth import Principal, enforce_dataset_access, get_current_principal
from ..deps import get_store
from ..schemas import EvalMetricsResponse
from ..store import ArtifactStore

router = APIRouter(tags=["eval"])


@router.get("/eval/metrics", response_model=EvalMetricsResponse, operation_id="getEvalMetrics")
def get_eval_metrics(
    model: str | None = Query(default=None),
    dataset: str | None = Query(default=None),
    principal: Principal = Depends(get_current_principal),
    store: ArtifactStore = Depends(get_store),
) -> dict:
    ds = store.get_dataset(dataset)
    enforce_dataset_access(principal, store.dataset_acl(ds.dataset_id), ds.dataset_id)
    return store.eval_metrics(model_id=model, dataset_id=ds.dataset_id)

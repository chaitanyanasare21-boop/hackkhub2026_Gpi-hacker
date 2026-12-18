"""GET /api/v1/datasets — visible datasets with split counts."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..auth import Principal, can_access_dataset, get_current_principal
from ..deps import get_store
from ..schemas import DatasetsResponse
from ..store import ArtifactStore

router = APIRouter(tags=["datasets"])


@router.get("/datasets", response_model=DatasetsResponse, operation_id="listDatasets")
def list_datasets(
    principal: Principal = Depends(get_current_principal),
    store: ArtifactStore = Depends(get_store),
) -> dict:
    visible = []
    for ds in store.list_datasets():
        acl = store.dataset_acl(ds["dataset_id"])
        if can_access_dataset(principal, acl):
            visible.append(ds)
    return {"provenance": store.provenance(), "datasets": visible}

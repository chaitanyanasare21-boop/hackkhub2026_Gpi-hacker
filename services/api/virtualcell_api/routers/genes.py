"""Gene endpoints: /genes (symbol/annotation table) and /genes/layout (binary layout, ETag/304)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request, Response

from ..auth import Principal, enforce_dataset_access, get_current_principal
from ..deps import get_store
from ..provenance import provenance_header_value
from ..schemas import GenesResponse
from ..store import ArtifactStore

router = APIRouter(tags=["genes"])


@router.get("/genes", response_model=GenesResponse, operation_id="listGenes")
def list_genes(
    dataset: str | None = Query(default=None),
    query: str | None = Query(default=None),
    limit: int = Query(default=2000, ge=1, le=10000),
    principal: Principal = Depends(get_current_principal),
    store: ArtifactStore = Depends(get_store),
) -> dict:
    ds = store.get_dataset(dataset)
    enforce_dataset_access(principal, store.dataset_acl(ds.dataset_id), ds.dataset_id)
    ds, rows = store.list_genes(ds.dataset_id, query=query, limit=limit)
    return {
        "provenance": store.provenance(ds.dataset_id),
        "dataset_version": ds.meta["dataset_version"],
        "genes": rows,
    }


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    if not if_none_match:
        return False
    for token in if_none_match.split(","):
        t = token.strip()
        if t.startswith("W/"):
            t = t[2:].strip()
        if t.strip('"') == etag or t == "*":
            return True
    return False


@router.get(
    "/genes/layout",
    operation_id="getGeneLayout",
    responses={200: {"content": {"application/octet-stream": {}}}, 304: {"description": "Not modified"}},
)
def get_gene_layout(
    request: Request,
    dataset: str | None = Query(default=None),
    version: str | None = Query(default=None),
    principal: Principal = Depends(get_current_principal),
    store: ArtifactStore = Depends(get_store),
) -> Response:
    ds = store.get_dataset(dataset)
    enforce_dataset_access(principal, store.dataset_acl(ds.dataset_id), ds.dataset_id)
    data, etag = store.layout_bundle(ds.dataset_id, version)
    quoted = f'"{etag}"'
    header_prov = ds.layout_header.get("provenance") or store.provenance(ds.dataset_id, None)
    prov_value = provenance_header_value(header_prov)
    if _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(
            status_code=304,
            headers={"ETag": quoted, "Cache-Control": "public, max-age=3600", "X-VCell-Provenance": prov_value},
        )
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={
            "ETag": quoted,
            "Cache-Control": "public, max-age=3600",
            "X-VCell-Provenance": prov_value,
        },
    )

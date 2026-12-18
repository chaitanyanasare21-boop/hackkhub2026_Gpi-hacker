"""GET /api/v1/me — current principal, role, permissions."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..auth import Principal, get_current_principal, permissions_for
from ..deps import get_store
from ..schemas import MeResponse
from ..store import ArtifactStore

router = APIRouter(tags=["meta"])


@router.get("/me", response_model=MeResponse, operation_id="getMe")
def get_me(
    principal: Principal = Depends(get_current_principal),
    store: ArtifactStore = Depends(get_store),
) -> dict:
    return {
        "provenance": store.provenance(),
        "subject": principal.subject,
        "role": principal.role,
        "auth_mode": principal.auth_mode,
        "permissions": permissions_for(principal.role),
    }

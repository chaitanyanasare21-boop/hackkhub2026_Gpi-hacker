"""GET /api/v1/audit — audit log (admin only)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..audit import audit_to_dict
from ..auth import Principal, require_role
from ..db import AuditLog, get_session
from ..deps import get_store
from ..schemas import AuditResponse
from ..store import ArtifactStore

router = APIRouter(tags=["audit"])


@router.get("/audit", response_model=AuditResponse, operation_id="getAuditLog")
def get_audit_log(
    limit: int = Query(default=100, ge=1, le=1000),
    principal: Principal = Depends(require_role("admin")),
    session: Session = Depends(get_session),
    store: ArtifactStore = Depends(get_store),
) -> dict:
    stmt = select(AuditLog).order_by(AuditLog.id.desc()).limit(limit)
    rows = list(session.execute(stmt).scalars().all())
    return {
        "provenance": store.provenance(),
        "entries": [audit_to_dict(r) for r in rows],
    }

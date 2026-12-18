"""Audit log write path + serialization. Every budget decision and observation upload is logged."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from .db import AuditLog


def write_audit(
    session: Session,
    *,
    actor: str,
    role: str,
    action: str,
    resource_type: str,
    resource_id: str,
    detail: dict[str, Any] | None = None,
) -> AuditLog:
    row = AuditLog(
        ts=datetime.now(timezone.utc),
        actor=actor,
        role=role,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        detail=detail or {},
    )
    session.add(row)
    session.flush()
    return row


def isoformat_utc(dt: datetime | None) -> str:
    if dt is None:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def audit_to_dict(row: AuditLog) -> dict[str, Any]:
    return {
        "id": int(row.id),
        "ts": isoformat_utc(row.ts),
        "actor": str(row.actor),
        "role": str(row.role),
        "action": str(row.action),
        "resource_type": str(row.resource_type),
        "resource_id": str(row.resource_id),
        "detail": dict(row.detail or {}),
    }

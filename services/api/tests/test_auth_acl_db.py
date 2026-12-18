"""Auth, RBAC, dataset ACLs, dev-token parsing, audit serialization and append-only DB guards."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy.orm import sessionmaker


def test_dev_token_parsing_and_role_ranking():
    from virtualcell_api.auth import Principal, _parse_dev_token, permissions_for

    p = _parse_dev_token("dev:analyst:alice")
    assert p.role == "analyst" and p.subject == "alice" and p.auth_mode == "dev"
    assert p.has_role("viewer") and p.has_role("analyst") and not p.has_role("admin")

    admin = _parse_dev_token("dev:admin")
    assert admin.subject == "dev-user"
    viewer = Principal(subject="v", role="viewer", auth_mode="dev")
    assert viewer.has_role("viewer") and not viewer.has_role("analyst")
    assert "al:write" in permissions_for("analyst")
    assert "audit:read" in permissions_for("admin")
    assert "audit:read" not in permissions_for("analyst")

    with pytest.raises(HTTPException) as exc:
        _parse_dev_token("dev:superuser:bob")
    assert exc.value.status_code == 401
    with pytest.raises(HTTPException):
        _parse_dev_token("token-without-prefix")


def test_oidc_role_extraction_variants():
    from virtualcell_api.auth import _extract_roles

    assert _extract_roles({"roles": ["Admin", "viewer"]}) == ["admin", "viewer"]
    assert _extract_roles({"role": "analyst"}) == ["analyst"]
    assert _extract_roles({"realm_access": {"roles": ["analyst"]}}) == ["analyst"]
    assert _extract_roles({"resource_access": {"vcell": {"roles": ["admin"]}}}) == ["admin"]
    assert _extract_roles({}) == []


def test_oidc_verification_without_configuration_is_503():
    from virtualcell_api.auth import _verify_oidc_token

    fake_settings = SimpleNamespace(oidc_issuer="", oidc_jwks_url="", oidc_audience="virtualcell3d")
    with pytest.raises(HTTPException) as exc:
        _verify_oidc_token("not-a-real-jwt", fake_settings)
    assert exc.value.status_code == 503


def test_dataset_acl_rules():
    from virtualcell_api.auth import Principal, can_access_dataset, enforce_dataset_access

    viewer = Principal(subject="v", role="viewer", auth_mode="dev")
    analyst = Principal(subject="a", role="analyst", auth_mode="dev")
    admin = Principal(subject="root", role="admin", auth_mode="dev")

    published = {"published": True, "acl_subjects": []}
    assert can_access_dataset(viewer, published)
    assert can_access_dataset(analyst, published)

    private = {"published": False, "acl_subjects": ["a", "collaborator"]}
    assert can_access_dataset(analyst, private)  # subject is listed
    assert not can_access_dataset(viewer, private)
    assert can_access_dataset(admin, private)  # admins bypass ACL

    with pytest.raises(HTTPException) as exc:
        enforce_dataset_access(viewer, private, "secret-screen")
    assert exc.value.status_code == 403
    enforce_dataset_access(analyst, private, "secret-screen")


def test_non_dev_mode_requires_bearer_token(tiny_cfg, tmp_path):
    from fastapi.testclient import TestClient
    from virtualcell_api.config import Settings
    from virtualcell_api.main import create_app

    settings = Settings(
        artifact_dir=tiny_cfg.artifact_dir,
        database_url=f"sqlite:///{(tmp_path / 'auth.db').as_posix()}",
        dev_auth=False,
        code_commit="test-commit",
    )
    app = create_app(settings)
    with TestClient(app) as c:
        r = c.get("/api/v1/me")
        assert r.status_code == 401
        assert r.headers.get("www-authenticate") == "Bearer"
        # a dev token is not accepted when dev auth is disabled (falls through to OIDC -> unconfigured)
        r2 = c.get("/api/v1/me", headers={"Authorization": "Bearer dev:admin:x"})
        assert r2.status_code in (401, 503)
        # read endpoints still require auth
        assert c.get("/api/v1/datasets").status_code == 401
        assert c.get("/healthz").status_code == 200


def test_audit_and_ledger_tables_are_append_only(tmp_path):
    from virtualcell_api import db
    from virtualcell_api.db import ALLedgerRow, ALRunRow, AuditLog, ImmutableRecordError

    url = f"sqlite:///{(tmp_path / 'immutable.db').as_posix()}"
    db.dispose_db()
    db.init_db(url)
    try:
        SessionLocal = sessionmaker(bind=db._engine, autoflush=False, autocommit=False)
        session = SessionLocal()
        now = datetime.now(timezone.utc)

        audit = AuditLog(
            ts=now,
            actor="alice",
            role="analyst",
            action="al.round.proposed",
            resource_type="al_run",
            resource_id="run-x",
            detail={"round_index": 0},
        )
        session.add(audit)
        session.commit()
        assert audit.id is not None

        audit.action = "tampered"
        with pytest.raises(ImmutableRecordError):
            session.commit()
        session.rollback()

        run = ALRunRow(
            id="run-x",
            dataset_id="fixture-tiny",
            name="n",
            objective="find_hits",
            policy="random",
            budget=2,
            batch_size=1,
            turnaround_hours=24.0,
            seed=1,
            status="active",
            budget_spent=0,
            budget_remaining=2,
            created_at=now,
            created_by="alice",
            config={},
        )
        session.add(run)
        session.flush()
        ledger = ALLedgerRow(
            run_id="run-x",
            timestamp=now,
            round_index=0,
            policy="random",
            seed=1,
            event="proposed",
            gene_id=3,
            symbol="GENE003",
            observed_effect_norm=None,
            actor="alice",
        )
        session.add(ledger)
        session.commit()
        assert ledger.seq is not None

        ledger.gene_id = 4
        with pytest.raises(ImmutableRecordError):
            session.commit()
        session.rollback()

        session.delete(session.get(AuditLog, audit.id))
        with pytest.raises(ImmutableRecordError):
            session.commit()
        session.rollback()
        session.close()
    finally:
        db.dispose_db()


def test_audit_helpers():
    from virtualcell_api.audit import audit_to_dict, isoformat_utc

    assert isoformat_utc(None) == ""
    naive = datetime(2026, 1, 2, 3, 4, 5)
    assert isoformat_utc(naive) == "2026-01-02T03:04:05.000Z"
    row = SimpleNamespace(
        id=7,
        ts=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        actor="bot",
        role="admin",
        action="al.run.created",
        resource_type="al_run",
        resource_id="run-1",
        detail={"x": 1},
    )
    d = audit_to_dict(row)
    assert d["id"] == 7 and d["ts"] == "2026-01-02T03:04:05.000Z" and d["detail"] == {"x": 1}

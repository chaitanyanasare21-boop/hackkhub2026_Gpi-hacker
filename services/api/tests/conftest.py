"""API test fixtures: FastAPI TestClient bound to the tiny pipeline artifacts + a temp SQLite DB."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))


@pytest.fixture()
def settings(tiny_cfg, tmp_path):
    from virtualcell_api.config import Settings, reset_settings_cache

    reset_settings_cache()
    s = Settings(
        artifact_dir=tiny_cfg.artifact_dir,
        database_url=f"sqlite:///{(tmp_path / 'api.db').as_posix()}",
        dev_auth=True,
        default_model_id="ensemble-v1",
        code_commit="test-commit",
        cors_origins="http://localhost:5173",
    )
    yield s
    reset_settings_cache()


@pytest.fixture()
def app(tiny_cfg, settings):
    from virtualcell_api.main import create_app

    return create_app(settings)


@pytest.fixture()
def client(app):
    from fastapi.testclient import TestClient

    with TestClient(app) as c:
        yield c

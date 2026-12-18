"""API tests for the static outputs results site and raw outputs file mounts."""

from __future__ import annotations


def _settings(tiny_cfg, tmp_path, outputs_dir):
    from virtualcell_api.config import Settings, reset_settings_cache

    reset_settings_cache()
    return Settings(
        artifact_dir=tiny_cfg.artifact_dir,
        outputs_dir=outputs_dir,
        database_url=f"sqlite:///{(tmp_path / 'api.db').as_posix()}",
        dev_auth=True,
        default_model_id="ensemble-v1",
        code_commit="test-commit",
        cors_origins="http://localhost:5173",
    )


def test_outputs_site_and_files_mounted(tiny_cfg, tmp_path):
    from fastapi.testclient import TestClient
    from virtualcell_api.config import reset_settings_cache
    from virtualcell_api.main import create_app

    outputs = tmp_path / "outputs"
    (outputs / "site" / "assets").mkdir(parents=True)
    (outputs / "site" / "index.html").write_text("<html><body>VCELL-SITE-MARKER</body></html>", encoding="utf-8")
    (outputs / "site" / "assets" / "app.js").write_text("window.VCELL_SITE_DATA = {};\n", encoding="utf-8")
    (outputs / "REPORT.md").write_text("# Report\n", encoding="utf-8")

    settings = _settings(tiny_cfg, tmp_path, outputs)
    try:
        app = create_app(settings)
        with TestClient(app) as client:
            r = client.get("/outputs-site/")
            assert r.status_code == 200
            assert "VCELL-SITE-MARKER" in r.text
            r_js = client.get("/outputs-site/assets/app.js")
            assert r_js.status_code == 200
            r_file = client.get("/outputs-files/REPORT.md")
            assert r_file.status_code == 200
            assert "# Report" in r_file.text
            assert client.get("/outputs-files/missing.txt").status_code == 404
    finally:
        reset_settings_cache()


def test_outputs_site_absent_is_404(tiny_cfg, tmp_path):
    from fastapi.testclient import TestClient
    from virtualcell_api.config import reset_settings_cache
    from virtualcell_api.main import create_app

    outputs = tmp_path / "no-outputs"
    outputs.mkdir()
    settings = _settings(tiny_cfg, tmp_path, outputs)
    try:
        app = create_app(settings)
        with TestClient(app) as client:
            assert client.get("/outputs-site/").status_code == 404
            assert client.get("/outputs-files/REPORT.md").status_code == 404
            assert client.get("/healthz").status_code == 200
    finally:
        reset_settings_cache()

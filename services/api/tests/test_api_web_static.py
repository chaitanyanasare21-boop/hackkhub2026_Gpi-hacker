"""API tests for serving the built web workbench from the FastAPI root (single-port mode)."""

from __future__ import annotations


def _settings(tiny_cfg, tmp_path, outputs_dir, web_dir):
    from virtualcell_api.config import Settings, reset_settings_cache

    reset_settings_cache()
    return Settings(
        artifact_dir=tiny_cfg.artifact_dir,
        outputs_dir=outputs_dir,
        web_dir=web_dir,
        database_url=f"sqlite:///{(tmp_path / 'api.db').as_posix()}",
        dev_auth=True,
        default_model_id="ensemble-v1",
        code_commit="test-commit",
        cors_origins="http://localhost:5173",
    )


def test_built_web_bundle_served_at_root(tiny_cfg, tmp_path):
    from fastapi.testclient import TestClient
    from virtualcell_api.config import reset_settings_cache
    from virtualcell_api.main import create_app

    web = tmp_path / "web"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text(
        '<html><body><div id="root">VCELL-WEB-MARKER</div><script src="/assets/app.js"></script></body></html>',
        encoding="utf-8",
    )
    (web / "assets" / "app.js").write_text('console.log("VCELL-WEB-JS");\n', encoding="utf-8")
    (web / "benchmark.html").write_text("<html><body>VCELL-BENCH-MARKER</body></html>", encoding="utf-8")

    outputs = tmp_path / "outputs"
    (outputs / "site").mkdir(parents=True)
    (outputs / "site" / "index.html").write_text("<html><body>VCELL-SITE-MARKER</body></html>", encoding="utf-8")
    (outputs / "REPORT.md").write_text("# Report\n", encoding="utf-8")

    settings = _settings(tiny_cfg, tmp_path, outputs, web)
    try:
        app = create_app(settings)
        with TestClient(app) as client:
            r = client.get("/")
            assert r.status_code == 200
            assert "VCELL-WEB-MARKER" in r.text

            r_js = client.get("/assets/app.js")
            assert r_js.status_code == 200
            assert "VCELL-WEB-JS" in r_js.text

            r_bench = client.get("/benchmark.html")
            assert r_bench.status_code == 200
            assert "VCELL-BENCH-MARKER" in r_bench.text

            # SPA fallback for extension-less non-API paths
            r_spa = client.get("/some/deep/route")
            assert r_spa.status_code == 200
            assert "VCELL-WEB-MARKER" in r_spa.text

            # missing static asset stays 404 (no HTML fallback)
            assert client.get("/assets/missing.js").status_code == 404

            # API routes still win over the root mount
            assert client.get("/healthz").status_code == 200
            assert client.get("/api/v1/docs").status_code == 200
            r_api_404 = client.get("/api/v1/does-not-exist")
            assert r_api_404.status_code == 404
            assert "VCELL-WEB-MARKER" not in r_api_404.text

            # results site + raw outputs remain reachable
            r_site = client.get("/outputs-site/")
            assert r_site.status_code == 200
            assert "VCELL-SITE-MARKER" in r_site.text
            assert client.get("/outputs-files/REPORT.md").status_code == 200
    finally:
        reset_settings_cache()


def test_web_bundle_absent_is_404_but_api_works(tiny_cfg, tmp_path):
    from fastapi.testclient import TestClient
    from virtualcell_api.config import reset_settings_cache
    from virtualcell_api.main import create_app

    outputs = tmp_path / "no-outputs"
    outputs.mkdir()
    web = tmp_path / "no-web"
    web.mkdir()
    settings = _settings(tiny_cfg, tmp_path, outputs, web)
    try:
        app = create_app(settings)
        with TestClient(app) as client:
            assert client.get("/").status_code == 404
            assert client.get("/healthz").status_code == 200
            assert client.get("/api/v1/docs").status_code == 200
            assert client.get("/outputs-site/").status_code == 404
    finally:
        reset_settings_cache()

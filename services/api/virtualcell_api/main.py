"""FastAPI application factory for VirtualCell3D.

Every HTTP response carries ``X-VCell-Provenance`` (dataset version, model checkpoint hash,
code commit, seed, calibration status). Error responses use ``{"detail": {"code", "message"}}``.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException
from virtualcell_ml.active.ledger import LedgerError

from .al_service import RunNotFound
from .config import Settings, get_settings
from .db import init_db
from .provenance import PROVENANCE_HEADER, build_provenance, provenance_header_value
from .routers import api_router
from .store import (
    ArtifactStore,
    DatasetNotFound,
    LayoutVersionNotFound,
    ModelNotFound,
    PerturbationNotFound,
    StoreNotReady,
)

logger = logging.getLogger("virtualcell.api")

API_PREFIX = "/api/v1"


class _SpaStaticFiles(StaticFiles):
    """StaticFiles for the built web bundle with a single-page-app fallback.

    Extension-less paths that do not resolve to a file return ``index.html`` so the
    workbench loads from any non-API URL. Reserved prefixes (``/api``, ``/healthz``,
    ``/outputs-site``, ``/outputs-files``) and missing assets keep their 404.
    """

    RESERVED_PREFIXES = ("api", "healthz", "outputs-site", "outputs-files")

    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            # StaticFiles hands us an OS-separator path (e.g. "api\\v1\\x" on Windows).
            clean = path.replace("\\", "/").lstrip("/")
            first = clean.split("/", 1)[0]
            if (
                exc.status_code == 404
                and first not in self.RESERVED_PREFIXES
                and "." not in Path(clean).name
            ):
                return await super().get_response("index.html", scope)
            raise


def _error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": {"code": code, "message": message}})


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    store = ArtifactStore(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            init_db(settings.resolved_database_url)
            app.state.db_ready = True
        except Exception as exc:  # keep read-only endpoints usable when the DB is down
            app.state.db_ready = False
            app.state.db_error = str(exc)
            logger.warning("database unavailable at startup: %s", exc)
        try:
            store.refresh_if_changed()
        except Exception as exc:
            logger.warning("artifact store not loaded at startup: %s", exc)
        yield

    app = FastAPI(
        title="VirtualCell3D API",
        version="1.0.0",
        description=(
            "Predicted perturbation responses, held-out evaluation, and active-learning "
            "budget ledger. Every response carries provenance."
        ),
        lifespan=lifespan,
        openapi_url=f"{API_PREFIX}/openapi.json",
        docs_url=f"{API_PREFIX}/docs",
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.store = store
    app.state.db_ready = False

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[PROVENANCE_HEADER, "ETag"],
    )

    @app.middleware("http")
    async def provenance_middleware(request: Request, call_next):
        response = await call_next(request)
        if PROVENANCE_HEADER not in response.headers:
            try:
                prov = store.provenance()
            except Exception:  # pragma: no cover - defensive
                prov = build_provenance(
                    dataset_version="none",
                    model_checkpoint_hash="none",
                    code_commit=settings.code_commit,
                )
            response.headers[PROVENANCE_HEADER] = provenance_header_value(prov)
        return response

    # ------------------------------------------------------ exception map
    @app.exception_handler(StoreNotReady)
    async def _store_not_ready(request: Request, exc: StoreNotReady) -> JSONResponse:  # noqa: ARG001
        return _error(503, "artifacts_not_ready", str(exc))

    @app.exception_handler(DatasetNotFound)
    async def _dataset_not_found(request: Request, exc: DatasetNotFound) -> JSONResponse:  # noqa: ARG001
        return _error(404, "dataset_not_found", str(exc))

    @app.exception_handler(PerturbationNotFound)
    async def _perturbation_not_found(request: Request, exc: PerturbationNotFound) -> JSONResponse:  # noqa: ARG001
        return _error(404, "perturbation_not_found", str(exc))

    @app.exception_handler(ModelNotFound)
    async def _model_not_found(request: Request, exc: ModelNotFound) -> JSONResponse:  # noqa: ARG001
        return _error(404, "model_not_found", str(exc))

    @app.exception_handler(LayoutVersionNotFound)
    async def _layout_not_found(request: Request, exc: LayoutVersionNotFound) -> JSONResponse:  # noqa: ARG001
        return _error(404, "layout_not_found", str(exc))

    @app.exception_handler(RunNotFound)
    async def _run_not_found(request: Request, exc: RunNotFound) -> JSONResponse:  # noqa: ARG001
        return _error(404, "run_not_found", str(exc))

    @app.exception_handler(LedgerError)
    async def _ledger_error(request: Request, exc: LedgerError) -> JSONResponse:  # noqa: ARG001
        return _error(409, exc.code, str(exc))

    @app.exception_handler(SQLAlchemyError)
    async def _db_error(request: Request, exc: SQLAlchemyError) -> JSONResponse:  # noqa: ARG001
        logger.warning("database error: %s", exc)
        return _error(503, "database_unavailable", "database is unavailable; check VCELL_DATABASE_URL")

    # ------------------------------------------------------------- routes
    app.include_router(api_router, prefix=API_PREFIX)

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "artifacts_loaded": bool(store.loaded),
            "db_ready": bool(getattr(app.state, "db_ready", False)),
            "code_commit": settings.code_commit,
        }

    # ------------------------------------------- static outputs site + files
    outputs_dir = settings.resolved_outputs_dir
    site_dir = outputs_dir / "site"
    if site_dir.is_dir():
        app.mount("/outputs-site", StaticFiles(directory=site_dir, html=True), name="outputs-site")
    if outputs_dir.is_dir():
        app.mount("/outputs-files", StaticFiles(directory=outputs_dir, html=False), name="outputs-files")

    # ------------------------------------------ built web workbench at root
    # Mounted last: /api/v1, /healthz, /outputs-site and /outputs-files match first.
    web_dir = settings.resolved_web_dir
    if (web_dir / "index.html").is_file():
        app.mount("/", _SpaStaticFiles(directory=web_dir, html=True), name="web")

    return app


app = create_app()


def run() -> None:
    import uvicorn

    host = os.environ.get("VCELL_HOST", "0.0.0.0")
    port = int(os.environ.get("VCELL_PORT", "8000"))
    reload = os.environ.get("VCELL_ENV", "development") == "development" and os.environ.get(
        "VCELL_RELOAD", "false"
    ).lower() in ("1", "true", "yes")
    uvicorn.run("virtualcell_api.main:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    run()

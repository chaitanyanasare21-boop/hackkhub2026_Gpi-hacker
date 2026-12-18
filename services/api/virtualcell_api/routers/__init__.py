"""API routers. Each route declares an explicit operation_id matching packages/contracts/openapi.json."""

from __future__ import annotations

from fastapi import APIRouter

from . import al, audit, datasets, eval as eval_router, genes, jobs, meta, oracle, perturbations

api_router = APIRouter()
api_router.include_router(meta.router)
api_router.include_router(datasets.router)
api_router.include_router(perturbations.router)
api_router.include_router(genes.router)
api_router.include_router(eval_router.router)
api_router.include_router(al.router)
api_router.include_router(audit.router)
api_router.include_router(jobs.router)
api_router.include_router(oracle.router)

__all__ = ["api_router"]

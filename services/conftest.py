"""Shared pytest fixtures for the ML and API test suites.

A deliberately tiny pipeline (`tiny_cfg`) is generated once per session into a temp
directory so endpoint/regression tests exercise the real artifact formats without the
runtime cost of the default 192-gene / 140-perturbation fixture.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "services" / "ml", REPO_ROOT / "services" / "api"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def tiny_cfg(tmp_path_factory):
    from virtualcell_ml.config import PipelineConfig
    from virtualcell_ml.pipeline import run_all

    tmp = tmp_path_factory.mktemp("vcell-tiny")
    cfg = PipelineConfig(
        seed=7,
        n_genes=40,
        n_perturbations=32,
        n_control_cells=24,
        n_cells_per_perturbation=6,
        n_communities=4,
        ensemble_size=2,
        epochs=2,
        hidden_dim=16,
        batch_size=12,
        top_k_primary=10,
        top_k_secondary=20,
        sign_top_k=8,
        bootstrap_n=40,
        layout_iters=10,
        layout_n_clusters=6,
        al_sim_seeds=3,
        al_sim_budget=8,
        al_sim_batch_size=4,
        al_sim_pool_size=14,
        dataset_id="fixture-tiny",
        artifact_dir=tmp / "artifacts",
        raw_dir=tmp / "raw",
    )
    summary = run_all(cfg, force=True)
    cfg._summary = summary  # type: ignore[attr-defined]
    return cfg

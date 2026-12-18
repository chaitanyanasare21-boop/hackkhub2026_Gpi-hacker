"""End-to-end pipeline orchestration: fixture -> preprocess -> layout -> train/eval -> simulation.

Every stage is deterministic given the seed. The manifest (artifacts/manifest.json) is the
single registry the API reads for datasets, model checkpoints, metrics, and AL simulation.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .active.simulate import simulate_policy_comparison
from .config import PipelineConfig, code_commit as env_code_commit, gene_index_hash
from .evaluate import BASELINE_MODELS
from .fixture import FixtureResult, generate_fixture
from .layout import compute_layout, write_layout_artifacts
from .preprocess import DatasetArtifacts, ingest_h5ad, load_dataset_artifacts
from .train import train_headline_and_baselines, write_model_artifacts


def _read_manifest(cfg: PipelineConfig) -> dict[str, Any]:
    path = cfg.artifact_dir / "manifest.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"schema_version": 1, "datasets": {}, "models": {}, "al_simulation": None}


def _write_manifest(cfg: PipelineConfig, manifest: dict[str, Any]) -> Path:
    cfg.artifact_dir.mkdir(parents=True, exist_ok=True)
    manifest["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path = cfg.artifact_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def run_fixture_stage(cfg: PipelineConfig, force: bool = False) -> tuple[FixtureResult, bool]:
    raw_path = cfg.raw_dir / f"{cfg.dataset_id}.h5ad"
    if raw_path.exists() and not force:
        # Reuse existing fixture; metadata helpers are recomputed deterministically.
        meta = json.loads(raw_path.with_suffix(".truth.json").read_text(encoding="utf-8"))
        result = FixtureResult(
            h5ad_path=raw_path,
            n_cells=int(meta["n_cells"]),
            n_genes=int(meta["n_genes"]),
            n_perturbations=len(meta["target_gene_ids"]),
            content_digest=meta["content_digest"],
            target_gene_ids=list(meta["target_gene_ids"]),
            truth={},
        )
        return result, False
    result = generate_fixture(cfg, raw_path)
    return result, True


def run_dataset_stage(
    cfg: PipelineConfig,
    h5ad_path: Path | None = None,
    content_digest: str | None = None,
    fixture: bool = False,
) -> DatasetArtifacts:
    path = Path(h5ad_path) if h5ad_path else cfg.raw_dir / f"{cfg.dataset_id}.h5ad"
    dataset = ingest_h5ad(path, cfg, content_digest=content_digest, fixture=fixture)
    manifest = _read_manifest(cfg)
    manifest["datasets"][dataset.dataset_id] = {
        "dataset_dir": f"datasets/{dataset.dataset_id}",
        "dataset_version": dataset.dataset_version,
        "dataset_json": f"datasets/{dataset.dataset_id}/dataset.json",
        "created_at": dataset.meta["created_at"],
        "is_fixture": bool(fixture),
    }
    _write_manifest(cfg, manifest)
    return dataset


def run_layout_stage(dataset: DatasetArtifacts, cfg: PipelineConfig, code_commit: str | None = None) -> dict[str, Any]:
    genes = dataset.genes.sort_values("gene_id")
    positions, clusters, centroids = compute_layout(
        dataset.adjacency,
        genes["community"].to_numpy(dtype=int),
        seed=cfg.seed,
        n_clusters=cfg.layout_n_clusters,
        iters=cfg.layout_iters,
        cell_radius=cfg.cell_radius,
        nucleus_radius=cfg.nucleus_radius,
    )
    info = write_layout_artifacts(
        dataset.dataset_dir,
        positions,
        clusters,
        centroids,
        dataset_version=dataset.dataset_version,
        layout_version=cfg.layout_version,
        gene_index_hash=gene_index_hash(cfg.n_genes),
        code_commit=code_commit or env_code_commit(),
        seed=cfg.seed,
    )
    manifest = _read_manifest(cfg)
    ds_entry = manifest["datasets"].setdefault(dataset.dataset_id, {})
    ds_entry["layout_etag"] = info["etag"]
    ds_entry["layout_version"] = info["layout_version"]
    _write_manifest(cfg, manifest)
    return info


def run_model_stage(dataset: DatasetArtifacts, cfg: PipelineConfig, code_commit: str | None = None) -> dict[str, Any]:
    commit = code_commit or env_code_commit()
    outcome = train_headline_and_baselines(dataset, cfg)
    info = write_model_artifacts(dataset, outcome, cfg, commit)
    manifest = _read_manifest(cfg)
    manifest["models"][cfg.model_id] = {
        "model_id": cfg.model_id,
        "dir": f"models/{cfg.model_id}",
        "dataset_id": dataset.dataset_id,
        "dataset_version": dataset.dataset_version,
        "checkpoint_hash": outcome.checkpoint_hash,
        "calibration_status": outcome.calibration.status_string(),
        "calibration": outcome.calibration.to_dict(),
        "seed": int(cfg.seed),
        "code_commit": commit,
        "baselines": list(BASELINE_MODELS),
        "mlflow_run_id": info.get("mlflow_run_id"),
    }
    _write_manifest(cfg, manifest)
    return manifest["models"][cfg.model_id]


def run_simulation_stage(
    dataset: DatasetArtifacts,
    cfg: PipelineConfig,
    n_seeds: int | None = None,
    budget: int | None = None,
    batch_size: int | None = None,
    pool_size: int | None = None,
) -> dict[str, Any]:
    result = simulate_policy_comparison(
        dataset,
        cfg,
        n_seeds=n_seeds,
        budget=budget,
        batch_size=batch_size,
        pool_size=pool_size,
    )
    result["code_commit"] = env_code_commit()
    sim_dir = cfg.artifact_dir / "al"
    sim_dir.mkdir(parents=True, exist_ok=True)
    path = sim_dir / "simulation.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    manifest = _read_manifest(cfg)
    manifest["al_simulation"] = {
        "path": "al/simulation.json",
        "dataset_id": dataset.dataset_id,
        "dataset_version": dataset.dataset_version,
        "n_seeds": result["n_seeds"],
        "budget": result["budget"],
        "batch_size": result["batch_size"],
    }
    _write_manifest(cfg, manifest)
    return result


def run_all(cfg: PipelineConfig, force: bool = False, skip_sim: bool = False) -> dict[str, Any]:
    fixture, regenerated = run_fixture_stage(cfg, force=force)
    dataset = run_dataset_stage(cfg, fixture.h5ad_path, content_digest=fixture.content_digest, fixture=True)
    layout_info = run_layout_stage(dataset, cfg)
    model_info = run_model_stage(dataset, cfg)
    sim_info = None
    if not skip_sim:
        sim = run_simulation_stage(dataset, cfg)
        sim_info = {
            "n_seeds": sim["n_seeds"],
            "budget": sim["budget"],
            "policies": [c["policy"] for c in sim["curves"]],
        }
    manifest = _read_manifest(cfg)
    return {
        "artifact_dir": str(cfg.artifact_dir),
        "fixture_regenerated": regenerated,
        "dataset_id": dataset.dataset_id,
        "dataset_version": dataset.dataset_version,
        "layout": layout_info,
        "model": model_info,
        "simulation": sim_info,
        "manifest": str(cfg.artifact_dir / "manifest.json"),
        "beats_baselines": model_info.get("beats_baselines"),
    }


def load_written_dataset(cfg: PipelineConfig, dataset_id: str | None = None) -> DatasetArtifacts:
    dataset_id = dataset_id or cfg.dataset_id
    return load_dataset_artifacts(cfg.artifact_dir / "datasets" / dataset_id, cfg)

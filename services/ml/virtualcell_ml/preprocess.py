"""Deterministic, versioned preprocessing of a Perturb-seq .h5ad into Parquet tables.

Steps (fixed order, all parameters recorded in dataset.json):
  1. library-size normalization to ``target_sum`` (scanpy normalize_total)
  2. log1p
  3. per-gene control mean / SD (ddof=1) over control cells
  4. HVG selection: top-``hvg_fraction`` genes by control-cell variance, union all target genes
  5. pseudo-bulk deltas per perturbation: mean(perturbed cells) - mean(control cells),
     standardized by the per-gene control SD
  6. split assignment by perturbation (stratified by network community)
  7. writes Parquet tables + dataset.json
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import PIPELINE_CODE_VERSION, PipelineConfig, gene_index_hash, gene_symbol, perturbation_id_for
from .network import NetworkMetadata, build_network, clustering_coefficient
from .splits import assign_splits, assert_no_split_leakage


@dataclass
class DatasetArtifacts:
    dataset_dir: Path
    dataset_id: str
    dataset_version: str
    meta: dict[str, Any]
    genes: pd.DataFrame
    gene_ids: np.ndarray
    annotations: pd.DataFrame
    edges: pd.DataFrame
    perturbations: pd.DataFrame
    deltas: pd.DataFrame  # long: perturbation_id, gene_id, observed_delta
    adjacency: np.ndarray
    delta_matrix: np.ndarray  # (n_pert, n_genes) at float64, ordered like perturbations
    control_mean: np.ndarray
    control_sd: np.ndarray


def _dense(x: Any) -> np.ndarray:
    if hasattr(x, "toarray"):
        return np.asarray(x.toarray(), dtype=np.float32)
    return np.asarray(x, dtype=np.float32)


def load_h5ad_cells(h5ad_path: Path, cfg: PipelineConfig) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Read .h5ad, normalize_total + log1p, return (X_log [cells x genes], obs, var) with gene order by gene_id."""
    import anndata as ad
    import scanpy as sc

    adata = ad.read_h5ad(h5ad_path)
    var = adata.var.copy()
    if "gene_id" not in var.columns:
        var["gene_id"] = np.arange(adata.n_vars, dtype=np.int64)
    order = np.argsort(var["gene_id"].to_numpy(dtype=np.int64), kind="stable")
    var = var.iloc[order].copy()
    obs = adata.obs.copy().reset_index(drop=True)
    x = _dense(adata.X)[:, order]
    # gene symbols: prefer var["symbol"], else var index, else canonical fixture symbols
    if "symbol" in var.columns:
        symbols = var["symbol"].astype(str).tolist()
    elif var.index.name == "symbol" or not isinstance(var.index[0], (int, np.integer)):
        symbols = var.index.astype(str).tolist()
    else:
        symbols = [gene_symbol(i) for i in var["gene_id"].astype(int)]
    var["symbol"] = symbols
    var["gene_id"] = var["gene_id"].astype(np.int64)

    work = ad.AnnData(X=x.astype(np.float32))
    sc.pp.normalize_total(work, target_sum=cfg.target_sum)
    sc.pp.log1p(work)
    x_log = np.asarray(work.X, dtype=np.float64)

    obs_cols = obs.columns.tolist()
    if "perturbation" not in obs_cols:
        raise ValueError("obs must contain a 'perturbation' column with 'control' for control cells")
    obs["perturbation"] = obs["perturbation"].astype(str)
    return x_log, obs.reset_index(drop=True), var.reset_index(drop=True)


def ingest_h5ad(
    h5ad_path: Path,
    cfg: PipelineConfig,
    content_digest: str | None = None,
    network: NetworkMetadata | None = None,
    fixture: bool = False,
    write: bool = True,
    dataset_name: str | None = None,
    organism: str | None = None,
) -> DatasetArtifacts:
    h5ad_path = Path(h5ad_path)
    if content_digest is None:
        content_digest = hashlib.sha256(h5ad_path.read_bytes()).hexdigest()

    x_log, obs, var = load_h5ad_cells(h5ad_path, cfg)
    n_cells, n_genes = x_log.shape
    gene_ids = var["gene_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(gene_ids, np.arange(n_genes)):
        raise ValueError("gene_id must be contiguous 0..n_genes-1 in ascending order")

    is_control = obs["perturbation"].to_numpy() == "control"
    if is_control.sum() < 2:
        raise ValueError("need at least 2 control cells to estimate control mean/SD")
    control_cells = x_log[is_control]
    control_mean = control_cells.mean(axis=0)
    control_sd = control_cells.std(axis=0, ddof=1)
    # Quantize to float32 (the dtype persisted in genes.parquet) so the in-memory dataset
    # is bit-identical to the Parquet round-trip; retraining from written artifacts then
    # reproduces the stored checkpoint hash exactly.
    control_mean = control_mean.astype(np.float32).astype(np.float64)
    control_sd = control_sd.astype(np.float32).astype(np.float64)
    control_var = control_cells.var(axis=0, ddof=1)
    sd_safe = np.maximum(control_sd, 1e-6)

    # ---- perturbations ----
    pert_obs = obs.loc[~is_control].copy()
    pert_ids = sorted(pert_obs["perturbation"].unique().tolist())
    target_by_pert: dict[str, int] = {}
    for pid in pert_ids:
        sub = pert_obs[pert_obs["perturbation"] == pid]
        if "target_gene_id" in sub.columns and (sub["target_gene_id"].to_numpy(dtype=int) >= 0).any():
            t = int(sub["target_gene_id"].iloc[0])
        else:
            # convention: perturbation id is "PERT_<target symbol>"
            token = pid[5:] if pid.startswith("PERT_") else pid
            matches = np.where(var["symbol"].to_numpy() == token)[0]
            if matches.size != 1:
                raise ValueError(f"cannot resolve target gene for perturbation {pid!r}")
            t = int(matches[0])
        target_by_pert[pid] = t

    target_genes = sorted(set(target_by_pert.values()))
    is_target_candidate = np.zeros(n_genes, dtype=bool)
    is_target_candidate[target_genes] = True

    # ---- HVG: top-variance over control cells ∪ all target genes ----
    n_hvg = max(1, int(np.ceil(cfg.hvg_fraction * n_genes)))
    hvg = np.zeros(n_genes, dtype=bool)
    top_idx = np.argsort(-control_var, kind="stable")[:n_hvg]
    hvg[top_idx] = True
    hvg |= is_target_candidate

    # ---- pseudo-bulk standardized deltas ----
    n_pert = len(pert_ids)
    delta_matrix = np.zeros((n_pert, n_genes), dtype=np.float64)
    for row, pid in enumerate(pert_ids):
        cells = x_log[(obs["perturbation"].to_numpy() == pid)]
        pb = cells.mean(axis=0)
        delta_matrix[row] = (pb - control_mean) / sd_safe

    # ---- network + annotations ----
    if network is None:
        network = build_network(n_genes, cfg.n_communities, cfg.seed)
    # Rebuild the dense adjacency from the persisted float32 edge table (same code path as
    # load_dataset_artifacts) so in-memory and reloaded datasets are identical.
    adjacency = np.zeros((n_genes, n_genes), dtype=np.float64)
    src_e = network.edges["src"].to_numpy(dtype=int)
    dst_e = network.edges["dst"].to_numpy(dtype=int)
    w_e = network.edges["weight"].to_numpy(dtype=np.float64)
    adjacency[src_e, dst_e] = w_e
    adjacency[dst_e, src_e] = w_e
    degree = (adjacency > 0).sum(axis=1)
    clustering = clustering_coefficient(adjacency)

    genes = pd.DataFrame(
        {
            "gene_id": np.arange(n_genes, dtype=np.int32),
            "symbol": var["symbol"].astype(str).to_numpy(),
            "community": network.community.astype(np.int16),
            "is_target_candidate": is_target_candidate,
            "is_hvg": hvg,
            "control_mean": control_mean.astype(np.float32),
            "control_sd": control_sd.astype(np.float32),
            "expression_mean": control_mean.astype(np.float32),
            "degree": degree.astype(np.int16),
            "clustering": clustering.astype(np.float32),
        }
    )
    annotations = pd.DataFrame(
        {
            "gene_id": np.arange(n_genes, dtype=np.int32),
            "go_cc": pd.Series(network.go_cc, dtype=object),
            "go_bp": pd.Series(network.go_bp, dtype=object),
        }
    )

    # ---- perturbations table + splits ----
    perturb_rows = []
    for row, pid in enumerate(pert_ids):
        t = target_by_pert[pid]
        perturb_rows.append(
            {
                "perturbation_id": pid,
                "target_gene_id": int(t),
                "target_symbol": str(genes.loc[t, "symbol"]),
                "community": int(genes.loc[t, "community"]),
                "effect_norm": float(np.linalg.norm(delta_matrix[row])),
                "target_observed_delta": float(delta_matrix[row, t]),
                "n_cells": int((obs["perturbation"].to_numpy() == pid).sum()),
            }
        )
    perturbations = pd.DataFrame(perturb_rows)
    perturbations = assign_splits(perturbations, cfg.split_fractions, cfg.seed)
    # deterministic row order: by perturbation_id (delta_matrix rows already sorted by pert_ids)
    perturbations = perturbations.sort_values("perturbation_id").reset_index(drop=True)
    assert perturbations["perturbation_id"].tolist() == pert_ids
    hit_threshold = float(np.quantile(perturbations["effect_norm"].to_numpy(), cfg.al_hit_quantile))
    perturbations["is_hit"] = perturbations["effect_norm"] >= hit_threshold
    perturbations["is_target_candidate"] = True

    deltas = pd.DataFrame(
        {
            "perturbation_id": np.repeat(np.array(pert_ids, dtype=object), n_genes),
            "gene_id": np.tile(np.arange(n_genes, dtype=np.int32), n_pert),
            "observed_delta": delta_matrix.reshape(-1),
        }
    )

    # ---- version ----
    prep_params = {
        "normalization": "normalize_total",
        "target_sum": cfg.target_sum,
        "log1p": True,
        "hvg_rule": "top-variance-control union targets",
        "hvg_fraction": cfg.hvg_fraction,
        "standardization": "delta / control_sd(ddof=1)",
        "pseudobulk": "mean(perturbed) - mean(control)",
        "pipeline_code_version": PIPELINE_CODE_VERSION,
    }
    g_hash = gene_index_hash(n_genes)
    version_material = json.dumps(
        {"content_digest": content_digest, "gene_index_hash": g_hash, "prep": prep_params, "seed": cfg.seed},
        sort_keys=True,
    ).encode("utf-8")
    dataset_version = f"{cfg.dataset_id}@v1-{hashlib.sha256(version_material).hexdigest()[:12]}"

    splits_count = {s: int((perturbations["split"] == s).sum()) for s in ("train", "val", "calib", "test")}
    meta: dict[str, Any] = {
        "dataset_id": cfg.dataset_id,
        "dataset_version": dataset_version,
        "name": dataset_name or ("Fixture CRISPRi pilot screen (synthetic)" if fixture else cfg.dataset_id),
        "organism": organism or ("synthetic" if fixture else "Homo sapiens"),
        "description": (
            "Synthetic CRISPRi Perturb-seq fixture generated by virtualcell_ml.fixture"
            if fixture
            else "Ingested Perturb-seq screen"
        ),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_genes": int(n_genes),
        "n_perturbations": int(n_pert),
        "n_control_cells": int(is_control.sum()),
        "n_cells": int(n_cells),
        "splits": splits_count,
        "split_unit": "perturbation",
        "split_rule": "stratified by target network community",
        "gene_index_hash": g_hash,
        "preprocessing": prep_params,
        "source_content_digest": content_digest,
        "published": True,
        "is_fixture": bool(fixture),
        "is_target_candidate": True,
        "hit_definition": f"effect_norm >= quantile({cfg.al_hit_quantile}) = {hit_threshold:.6f}",
        "hit_threshold": hit_threshold,
        "seed": int(cfg.seed),
        "pipeline_code_version": PIPELINE_CODE_VERSION,
        "gene_count": int(n_genes),
    }

    dataset_dir = cfg.artifact_dir / "datasets" / cfg.dataset_id
    if write:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        genes.to_parquet(dataset_dir / "genes.parquet", index=False)
        annotations.to_parquet(dataset_dir / "annotations.parquet", index=False)
        network.edges.to_parquet(dataset_dir / "network_edges.parquet", index=False)
        perturbations.to_parquet(dataset_dir / "perturbations.parquet", index=False)
        deltas.to_parquet(dataset_dir / "deltas.parquet", index=False)
        (dataset_dir / "dataset.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return DatasetArtifacts(
        dataset_dir=dataset_dir,
        dataset_id=cfg.dataset_id,
        dataset_version=dataset_version,
        meta=meta,
        genes=genes,
        gene_ids=genes["gene_id"].to_numpy(dtype=np.int64),
        annotations=annotations,
        edges=network.edges,
        perturbations=perturbations,
        deltas=deltas,
        adjacency=adjacency,
        delta_matrix=delta_matrix,
        control_mean=control_mean,
        control_sd=control_sd,
    )


def load_dataset_artifacts(dataset_dir: Path, cfg: PipelineConfig | None = None) -> DatasetArtifacts:
    """Re-load a written dataset directory into memory (used by training/simulation/tests)."""
    dataset_dir = Path(dataset_dir)
    meta = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    genes = pd.read_parquet(dataset_dir / "genes.parquet")
    annotations = pd.read_parquet(dataset_dir / "annotations.parquet")
    edges = pd.read_parquet(dataset_dir / "network_edges.parquet")
    perturbations = pd.read_parquet(dataset_dir / "perturbations.parquet")
    deltas = pd.read_parquet(dataset_dir / "deltas.parquet")
    n_genes = int(meta["n_genes"])
    n_pert = len(perturbations)
    pivot = deltas.pivot(index="perturbation_id", columns="gene_id", values="observed_delta")
    pivot = pivot.loc[perturbations["perturbation_id"].tolist(), np.arange(n_genes)]
    delta_matrix = pivot.to_numpy(dtype=np.float64)
    adjacency = np.zeros((n_genes, n_genes), dtype=np.float64)
    src = edges["src"].to_numpy(dtype=int)
    dst = edges["dst"].to_numpy(dtype=int)
    w = edges["weight"].to_numpy(dtype=np.float64)
    adjacency[src, dst] = w
    adjacency[dst, src] = w
    control_mean = genes.sort_values("gene_id")["control_mean"].to_numpy(dtype=np.float64)
    control_sd = genes.sort_values("gene_id")["control_sd"].to_numpy(dtype=np.float64)
    return DatasetArtifacts(
        dataset_dir=dataset_dir,
        dataset_id=meta["dataset_id"],
        dataset_version=meta["dataset_version"],
        meta=meta,
        genes=genes,
        gene_ids=genes.sort_values("gene_id")["gene_id"].to_numpy(dtype=np.int64),
        annotations=annotations,
        edges=edges,
        perturbations=perturbations,
        deltas=deltas,
        adjacency=adjacency,
        delta_matrix=delta_matrix,
        control_mean=control_mean,
        control_sd=control_sd,
    )

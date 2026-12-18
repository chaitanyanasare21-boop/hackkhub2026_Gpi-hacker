"""Deterministic synthetic CRISPRi Perturb-seq screen generator.

Writes an AnnData (.h5ad) with:
  - X: raw counts (cells x genes)
  - obs: perturbation ("control" or PERT_GENE###), target_gene_id, is_control
  - var: gene_id, symbol, is_target_candidate, community

The generative process is intentionally non-linear (saturating network diffusion
modulated by pathway signs and GO overlap) so a pairwise non-linear model can
beat linear baselines while the perturbation-agnostic mean baseline remains a
meaningful floor. See data/README.md for the data card.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

from .config import PipelineConfig, gene_symbol, perturbation_id_for
from .network import NetworkMetadata, build_network, symmetric_normalized_adjacency


@dataclass
class FixtureResult:
    h5ad_path: Path
    n_cells: int
    n_genes: int
    n_perturbations: int
    content_digest: str
    target_gene_ids: list[int]
    truth: dict[str, Any]


def _sample_counts(
    rng: np.random.Generator,
    log_mean: np.ndarray,
    n_cells: int,
    dispersion: float,
    mean_lib: float,
) -> np.ndarray:
    """Gamma-Poisson counts for one condition. Returns (n_cells, n_genes) int32."""
    n_genes = log_mean.shape[0]
    p = np.exp(log_mean - log_mean.max())
    p = p / p.sum()
    lib = rng.lognormal(mean=np.log(mean_lib), sigma=0.22, size=(n_cells, 1))
    gamma = rng.gamma(shape=1.0 / dispersion, scale=dispersion, size=(n_cells, n_genes))
    lam = lib * p[None, :] * gamma
    return rng.poisson(lam).astype(np.int32)


def compute_go_overlap_matrix(terms_per_gene: list[list[str]]) -> np.ndarray:
    sets = [set(t) for t in terms_per_gene]
    n = len(sets)
    out = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i, n):
            u = len(sets[i] | sets[j])
            val = len(sets[i] & sets[j]) / u if u > 0 else 0.0
            out[i, j] = out[j, i] = val
    return out


def compute_truth_deltas(
    cfg: PipelineConfig,
    network: NetworkMetadata,
    target_gene_ids: list[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Log-scale truth deltas (n_perturbations, n_genes), standardized *not* yet applied."""
    n_genes = cfg.n_genes
    n_comm = cfg.n_communities
    adj = network.adjacency
    s = symmetric_normalized_adjacency(adj)
    s2 = s @ s
    s3 = s2 @ s
    go_bp_overlap = compute_go_overlap_matrix(network.go_bp)

    gene_sensitivity = rng.lognormal(mean=0.0, sigma=0.35, size=n_genes)
    pathway_sign = np.where(rng.random((n_comm, n_comm)) < 0.28, -1.0, 1.0)
    np.fill_diagonal(pathway_sign, np.where(rng.random(n_comm) < 0.2, -1.0, 1.0))
    amplitudes = rng.lognormal(mean=-0.15, sigma=0.45, size=len(target_gene_ids))

    out = np.zeros((len(target_gene_ids), n_genes), dtype=np.float64)
    for row, t in enumerate(target_gene_ids):
        c_t = int(network.community[t])
        comm_signs = pathway_sign[c_t, network.community]
        linear = 0.55 * s[t] + 0.30 * s2[t] + 0.15 * s3[t]
        nonlinear = 0.90 * np.tanh(2.2 * s[t]) * comm_signs
        go_boost = 0.35 * go_bp_overlap[t] * np.where(linear >= 0, 1.0, -1.0)
        delta = amplitudes[row] * gene_sensitivity * (linear + nonlinear + go_boost)
        delta = np.clip(delta, -3.5, 3.5)
        # direct on-target CRISPRi knockdown
        delta[t] = -(1.7 + 0.4 * amplitudes[row])
        out[row] = delta * 0.42  # log-fold scale
    return out.astype(np.float64)


def target_genes_for_fixture(cfg: PipelineConfig) -> list[int]:
    rng = np.random.default_rng(cfg.seed + 7)
    perm = rng.permutation(cfg.n_genes)
    return sorted(int(g) for g in perm[: cfg.n_perturbations])


def generate_fixture(cfg: PipelineConfig, out_path: Path | None = None) -> FixtureResult:
    import anndata as ad

    rng = np.random.default_rng(cfg.seed)
    n_genes = cfg.n_genes
    network = build_network(n_genes, cfg.n_communities, cfg.seed)
    target_genes = target_genes_for_fixture(cfg)
    truth_delta = compute_truth_deltas(cfg, network, target_genes, rng)

    base_log_mean = rng.normal(loc=-0.3, scale=0.85, size=n_genes)
    mean_lib = 6000.0
    dispersion = 0.18

    # --- control cells ---
    control_counts = _sample_counts(rng, base_log_mean, cfg.n_control_cells, dispersion, mean_lib)

    # --- perturbed cells ---
    blocks = [control_counts]
    obs_rows: list[dict[str, Any]] = [
        {"perturbation": "control", "target_gene_id": -1, "is_control": True}
        for _ in range(cfg.n_control_cells)
    ]
    for row, t in enumerate(target_genes):
        pert_id = perturbation_id_for(gene_symbol(t))
        log_mean = base_log_mean + truth_delta[row]
        counts = _sample_counts(rng, log_mean, cfg.n_cells_per_perturbation, dispersion, mean_lib)
        blocks.append(counts)
        for _ in range(cfg.n_cells_per_perturbation):
            obs_rows.append({"perturbation": pert_id, "target_gene_id": int(t), "is_control": False})

    counts_all = np.vstack(blocks).astype(np.float32)
    obs = pd.DataFrame(obs_rows, index=[f"cell_{i:06d}" for i in range(counts_all.shape[0])])
    obs["perturbation"] = obs["perturbation"].astype("category")
    obs["target_gene_id"] = obs["target_gene_id"].astype("int32")
    obs["is_control"] = obs["is_control"].astype(bool)

    var = pd.DataFrame(
        {
            "gene_id": np.arange(n_genes, dtype=np.int32),
            "symbol": [gene_symbol(g) for g in range(n_genes)],
            "is_target_candidate": np.isin(np.arange(n_genes), target_genes),
            "community": network.community.astype(np.int32),
        },
        index=[gene_symbol(g) for g in range(n_genes)],
    )

    adata = ad.AnnData(X=sp.csr_matrix(counts_all), obs=obs, var=var)
    adata.uns["fixture"] = {
        "seed": int(cfg.seed),
        "generator": "virtualcell_ml.fixture.generate_fixture",
        "n_communities": int(cfg.n_communities),
        "dispersion": dispersion,
    }

    out_path = out_path or (cfg.raw_dir / f"{cfg.dataset_id}.h5ad")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path)

    # Content digest over deterministic arrays (independent of h5 file metadata).
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(counts_all, dtype="<f4").tobytes())
    h.update(json.dumps(obs_rows, sort_keys=True).encode("utf-8"))
    h.update(json.dumps([gene_symbol(g) for g in range(n_genes)]).encode("utf-8"))
    digest = h.hexdigest()

    # Persist truth for auditing (not used by training).
    truth_path = out_path.with_suffix(".truth.json")
    truth_meta = {
        "seed": int(cfg.seed),
        "target_gene_ids": target_genes,
        "content_digest": digest,
        "n_cells": int(counts_all.shape[0]),
        "n_genes": n_genes,
    }
    truth_path.write_text(json.dumps(truth_meta, indent=2), encoding="utf-8")
    np.save(out_path.with_suffix(".truth_delta.npy"), truth_delta.astype(np.float32))

    return FixtureResult(
        h5ad_path=out_path,
        n_cells=int(counts_all.shape[0]),
        n_genes=n_genes,
        n_perturbations=len(target_genes),
        content_digest=digest,
        target_gene_ids=target_genes,
        truth={
            "baseline_log_mean": base_log_mean.tolist(),
            "network_edges": int(network.edges.shape[0]),
        },
    )


def all_pairs_shortest_path(adjacency: np.ndarray) -> np.ndarray:
    """Unweighted-ish hop distances (edges treated as unit length)."""
    a = (adjacency > 0).astype(np.float64)
    dist = shortest_path(sp.csr_matrix(a), directed=False, unweighted=True)
    return dist

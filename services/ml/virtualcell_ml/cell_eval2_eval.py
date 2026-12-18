"""cell-eval2 (v2) bridge: score predicted standardized deltas as raw-count AnnData.

Protocol (deterministic, paired across models)
  - Held-out perturbations = ``split == "test"``; the real AnnData subset contains the
    observed control cells and the observed held-out perturbation cells from the raw .h5ad.
  - Each model's predicted standardized delta vector is mapped back to the control log-scale
    (``control_mean + predicted_delta * control_sd``), clipped at 0, and converted to relative
    expression with ``expm1`` (inverse of log1p). Cell-level raw counts are then drawn from a
    Gamma-Poisson model with the SAME library-size mean (6000), log-SD (0.22), dispersion
    (0.18) and per-perturbation cell count as the screen's generative process.
  - Common random numbers: library sizes, Gamma dispersion draws and the Poisson RNG stream
    for each perturbation are derived only from ``common_seed`` + perturbation ordinal, so
    every model is scored on the same simulated cell-level noise.
  - cell-eval2 metrics: ``pds_l1`` / ``pds_l2`` / ``pds_cosine`` (PDS), ``de_wilcoxon_overlap``
    (DES overlap), ``de_wilcoxon_precision``, ``expr_mae`` (pseudobulk MAE) and delta
    correlations. DE uses the scanpy Wilcoxon backend with cell-eval2 defaults (BH p_adj <
    0.05). ``target_gene_map`` maps perturbation ids ("PERT_GENE###") to gene symbols so PDS
    excludes the perturbed target gene from the ranking panel.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .metrics import paired_bootstrap_ci
from .preprocess import DatasetArtifacts

CELL_EVAL2_METRICS = (
    "expr_mae",
    "pds_l1",
    "pds_l2",
    "pds_cosine",
    "de_wilcoxon_overlap",
    "de_wilcoxon_precision",
    "delta_mae",
    "delta_pearson",
)
# Metrics reported in the verdict (cell-eval2 `vcc` profile metrics + DES trio).
HIGHER_IS_BETTER = {"pds_l1", "pds_l2", "pds_cosine", "de_wilcoxon_overlap", "de_wilcoxon_precision", "delta_pearson"}
CELL_LINE_NOISE = {"lib_mean": 6000.0, "lib_log_sigma": 0.22, "dispersion": 0.18}
DEFAULT_COMMON_SEED = 20261218


@dataclass
class CellEval2Outcome:
    document: dict[str, Any]
    per_perturbation: pd.DataFrame  # long: model_id, perturbation, metric, value


def _group_counts(
    pvec: np.ndarray,
    n_cells: int,
    group_ordinal: int,
    common_seed: int,
) -> np.ndarray:
    """Gamma-Poisson raw counts (n_cells, n_genes) with common random numbers."""
    expm1 = np.maximum(np.expm1(np.clip(pvec, 0.0, None)), 0.0)
    total = float(expm1.sum())
    if total <= 0:
        expm1 = np.ones_like(expm1)
        total = float(expm1.sum())
    p = expm1 / total
    lat_rng = np.random.default_rng([int(common_seed), int(group_ordinal)])
    n_genes = p.shape[0]
    lib = lat_rng.lognormal(
        mean=np.log(CELL_LINE_NOISE["lib_mean"]), sigma=CELL_LINE_NOISE["lib_log_sigma"], size=(n_cells, 1)
    )
    disp = CELL_LINE_NOISE["dispersion"]
    gamma = lat_rng.gamma(shape=1.0 / disp, scale=disp, size=(n_cells, n_genes))
    pois_rng = np.random.default_rng([int(common_seed), int(group_ordinal), 1])
    return pois_rng.poisson(lib * p[None, :] * gamma).astype(np.float32)


def build_predicted_adata(
    raw_adata: Any,
    dataset: DatasetArtifacts,
    pred_std: np.ndarray,
    pert_ids: list[str],
    common_seed: int,
) -> Any:
    """Return an AnnData of raw counts where control cells are real and perturbed cells are
    synthesized from ``pred_std`` (aligned with ``dataset.perturbations`` rows)."""
    import anndata as ad
    import scipy.sparse as sp

    obs = raw_adata.obs.copy()
    raw_pert = obs["perturbation"].astype(str).to_numpy()
    obs_order = pd.unique(raw_pert)
    n_obs = raw_adata.n_obs
    n_genes = raw_adata.n_vars
    x_out = np.zeros((n_obs, n_genes), dtype=np.float32)

    pert = dataset.perturbations.reset_index(drop=True)
    row_of = {str(pid): i for i, pid in enumerate(pert["perturbation_id"].tolist())}
    target_map = {str(pid): str(sym) for pid, sym in zip(pert["perturbation_id"], pert["target_symbol"])}
    raw_x = raw_adata.X
    raw_dense = raw_x.toarray() if hasattr(raw_x, "toarray") else np.asarray(raw_x)

    for ordinal, pid in enumerate(obs_order):
        idx = np.where(raw_pert == pid)[0]
        pid_s = str(pid)
        if pid_s == "control":
            x_out[idx] = raw_dense[idx].astype(np.float32)
            continue
        if pid_s not in row_of or pid_s not in set(pert_ids):
            # keep cells only for requested perturbation ids; others are dropped by caller
            continue
        row = row_of[pid_s]
        p_log = dataset.control_mean + pred_std[row] * dataset.control_sd
        x_out[idx] = _group_counts(p_log, len(idx), ordinal, common_seed)

    del target_map  # used by caller for EvalConfig
    return ad.AnnData(X=sp.csr_matrix(x_out), obs=raw_adata.obs.copy(), var=raw_adata.var.copy())


def evaluate_with_cell_eval2(
    dataset: DatasetArtifacts,
    predictions: dict[str, np.ndarray],
    raw_h5ad_path: Path,
    *,
    headline_model: str = "ensemble-v1",
    baseline_models: tuple[str, ...] = ("baseline_mean", "baseline_ridge", "baseline_knn"),
    split: str = "test",
    common_seed: int = DEFAULT_COMMON_SEED,
    de_backend: str = "scanpy",
    metrics: tuple[str, ...] = CELL_EVAL2_METRICS,
    n_boot: int = 1000,
    cfg_seed: int = 13,
) -> CellEval2Outcome:
    """Score every model in ``predictions`` with cell-eval2 on the held-out split.

    ``predictions[model_id]`` is the (n_perturbations, n_genes) standardized-delta matrix
    aligned with ``dataset.perturbations`` row order.
    """
    import anndata as ad
    import cell_eval2 as ce
    from cell_eval2.config import DEParams

    pert = dataset.perturbations.reset_index(drop=True)
    eval_mask = (pert["split"] == split).to_numpy()
    eval_ids = pert.loc[eval_mask, "perturbation_id"].astype(str).tolist()
    if not eval_ids:
        raise ValueError(f"no perturbations in split {split!r}")
    n_genes_all = int(dataset.meta["n_genes"])

    raw = ad.read_h5ad(raw_h5ad_path)
    if "symbol" in raw.var.columns:
        raw.var_names = raw.var["symbol"].astype(str).to_numpy()
    raw_obs_pert = raw.obs["perturbation"].astype(str).to_numpy()
    keep = (raw_obs_pert == "control") | np.isin(raw_obs_pert, eval_ids)
    real_all = raw[keep].copy()

    target_map = {
        str(pid): str(sym)
        for pid, sym in zip(pert["perturbation_id"], pert["target_symbol"])
    }
    eval_cfg = ce.EvalConfig(
        metrics=list(metrics),
        pert_col="perturbation",
        control="control",
        input_type="counts",
        target_gene_map=target_map,
        de=DEParams(backend=de_backend),
    )

    model_order = [m for m in (headline_model, *baseline_models) if m in predictions]
    model_order += sorted(m for m in predictions if m not in model_order)
    frames: list[pd.DataFrame] = []
    aggregate: dict[str, dict[str, float]] = {}

    for model_id in model_order:
        pred_std = np.asarray(predictions[model_id], dtype=np.float64)
        if pred_std.shape[1] != n_genes_all:
            raise ValueError(f"{model_id}: expected {n_genes_all} genes, got {pred_std.shape[1]}")
        pred_ad = build_predicted_adata(real_all, dataset, pred_std, eval_ids, common_seed)
        df = ce.compute_metrics(pred_ad, real_all, config=eval_cfg)
        pdf = df.to_pandas()
        pdf["model_id"] = model_id
        frames.append(pdf[["model_id", "perturbation", "metric", "value"]])
        agg = ce.aggregate_metrics(df)
        aggregate[model_id] = {
            str(m): (None if pd.isna(v) else float(v))
            for m, v in zip(agg["metric"].to_list(), agg["mean"].to_list())
        }

    per_pert = pd.concat(frames, ignore_index=True)
    per_pert = per_pert[per_pert["perturbation"].isin(eval_ids)].reset_index(drop=True)

    def _series(model_id: str, metric: str) -> pd.Series:
        sub = per_pert[(per_pert["model_id"] == model_id) & (per_pert["metric"] == metric)]
        return sub.set_index("perturbation")["value"].reindex(eval_ids)

    comparisons: list[dict[str, Any]] = []
    verdict: dict[str, Any] = {"engine": "cell-eval2", "split": split, "metrics": list(metrics)}
    checks: dict[str, bool] = {}
    if headline_model in aggregate:
        for baseline_id in baseline_models:
            if baseline_id not in aggregate:
                continue
            for m_idx, metric in enumerate(("pds_l1", "de_wilcoxon_overlap", "expr_mae", "pds_l2", "pds_cosine")):
                if metric not in metrics:
                    continue
                a = _series(headline_model, metric).to_numpy(dtype=float)
                b = _series(baseline_id, metric).to_numpy(dtype=float)
                mask = np.isfinite(a) & np.isfinite(b)
                if not mask.any():
                    continue
                ci = paired_bootstrap_ci(a[mask], b[mask], n_boot=n_boot, seed=cfg_seed + 900 + m_idx)
                higher_better = metric in HIGHER_IS_BETTER
                improved = bool(
                    (ci["ci_low"] > 0) if higher_better else (ci["ci_high"] < 0)
                )
                comparisons.append(
                    {
                        "headline": headline_model,
                        "baseline": baseline_id,
                        "metric": metric,
                        "headline_mean": float(np.mean(a[mask])),
                        "baseline_mean": float(np.mean(b[mask])),
                        "delta": float(ci["mean"]),
                        "ci_low": float(ci["ci_low"]),
                        "ci_high": float(ci["ci_high"]),
                        "higher_is_better": higher_better,
                        "improved_with_95ci": improved,
                        "strictly_better_mean": bool(
                            (float(np.mean(a[mask])) > float(np.mean(b[mask])))
                            if higher_better
                            else (float(np.mean(a[mask])) < float(np.mean(b[mask])))
                        ),
                    }
                )
        hm = aggregate[headline_model]
        bm = aggregate.get("baseline_mean", {})
        br = aggregate.get("baseline_ridge", {})
        verdict["headline"] = {m: hm.get(m) for m in ("pds_l1", "de_wilcoxon_overlap", "expr_mae")}
        verdict["baseline_mean"] = {m: bm.get(m) for m in ("pds_l1", "de_wilcoxon_overlap", "expr_mae")}
        verdict["baseline_ridge"] = {m: br.get(m) for m in ("pds_l1", "de_wilcoxon_overlap", "expr_mae")}
        checks["pds_strictly_beats_mean"] = bool(
            hm.get("pds_l1") is not None and bm.get("pds_l1") is not None and hm["pds_l1"] > bm["pds_l1"]
        )
        checks["pds_beats_ridge"] = bool(hm.get("pds_l1") is not None and br.get("pds_l1") is not None and hm["pds_l1"] > br["pds_l1"])
        checks["des_beats_ridge"] = bool(
            hm.get("de_wilcoxon_overlap") is not None
            and br.get("de_wilcoxon_overlap") is not None
            and hm["de_wilcoxon_overlap"] > br["de_wilcoxon_overlap"]
        )
        checks["mae_beats_ridge"] = bool(
            hm.get("expr_mae") is not None and br.get("expr_mae") is not None and hm["expr_mae"] < br["expr_mae"]
        )
        checks["mae_beats_mean"] = bool(
            hm.get("expr_mae") is not None and bm.get("expr_mae") is not None and hm["expr_mae"] < bm["expr_mae"]
        )
        checks["des_beats_mean"] = bool(
            hm.get("de_wilcoxon_overlap") is not None
            and bm.get("de_wilcoxon_overlap") is not None
            and hm["de_wilcoxon_overlap"] > bm["de_wilcoxon_overlap"]
        )
    verdict["checks"] = checks
    verdict["stage1_pass"] = bool(
        checks.get("pds_strictly_beats_mean", False)
        and checks.get("pds_beats_ridge", False)
        and checks.get("des_beats_ridge", False)
        and checks.get("mae_beats_ridge", False)
    )
    failed = [k for k, v in checks.items() if not v]
    verdict["failed_checks"] = failed
    verdict["pass"] = bool(verdict["stage1_pass"])

    doc: dict[str, Any] = {
        "engine": {
            "name": "cell-eval2",
            "version": getattr(ce, "__version__", "unknown"),
            "config_version": "v2",
            "input_type": "counts",
            "de_backend": de_backend,
            "target_gene_map": "perturbation_id -> target_symbol",
            "metrics": list(metrics),
            "common_seed": int(common_seed),
        },
        "protocol": {
            "split": split,
            "n_eval_perturbations": len(eval_ids),
            "n_real_control_cells": int((raw_obs_pert == "control").sum()),
            "prediction_to_counts": (
                "control_mean + predicted_std_delta * control_sd -> clip>=0 -> expm1 -> normalize; "
                "Gamma-Poisson counts with screen-matched library/dispersion; common random numbers across models"
            ),
            "noise_model": dict(CELL_LINE_NOISE),
        },
        "models": model_order,
        "headline_model": headline_model,
        "aggregate": aggregate,
        "comparisons": comparisons,
        "verdict": verdict,
        "perturbations": eval_ids,
    }
    return CellEval2Outcome(document=doc, per_perturbation=per_pert)


def predictions_matrix_from_parquet(predictions_parquet: Path, dataset: DatasetArtifacts) -> dict[str, np.ndarray]:
    """Load predictions.parquet into {model_id: (n_pert, n_genes)} aligned to perturbations rows."""
    pred = pd.read_parquet(predictions_parquet)
    pert = dataset.perturbations.reset_index(drop=True)
    pert_ids = pert["perturbation_id"].astype(str).tolist()
    n_genes = int(dataset.meta["n_genes"])
    out: dict[str, np.ndarray] = {}
    for mid, sub in pred.groupby("model_id", sort=False):
        piv = sub.pivot(index="perturbation_id", columns="gene_id", values="predicted_mean")
        piv = piv.reindex(index=pert_ids, columns=np.arange(n_genes))
        out[str(mid)] = piv.to_numpy(dtype=np.float64)
    return out


def run_cell_eval2_for_artifacts(
    dataset: DatasetArtifacts,
    cfg: PipelineConfig,
    raw_h5ad_path: Path | None = None,
    *,
    headline_model: str | None = None,
    common_seed: int = DEFAULT_COMMON_SEED,
) -> CellEval2Outcome:
    parquet = cfg.artifact_dir / "models" / cfg.model_id / "predictions.parquet"
    preds = predictions_matrix_from_parquet(parquet, dataset)
    raw_path = Path(raw_h5ad_path) if raw_h5ad_path else cfg.raw_dir / f"{cfg.dataset_id}.h5ad"
    return evaluate_with_cell_eval2(
        dataset,
        preds,
        raw_path,
        headline_model=headline_model or cfg.model_id,
        common_seed=common_seed,
        cfg_seed=cfg.seed,
    )

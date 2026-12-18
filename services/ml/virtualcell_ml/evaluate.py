"""Held-out evaluation driver: evaluates headline model + every baseline on the test split.

Predictions must be aligned with ``dataset.perturbations`` row order (all perturbations).
Only the test split is scored; val/calib are never included in reported metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import PipelineConfig
from .metrics import (
    aggregate_metrics,
    compute_per_perturbation,
    paired_bootstrap_ci,
    pearson,
)
from .preprocess import DatasetArtifacts

BASELINE_MODELS = ("baseline_mean", "baseline_ridge", "baseline_knn")
COMPARED_METRICS = ("pearson_top100", "pearson_top500", "recall_at_5", "direction_concordance")


def _empty_model_metrics(model_id: str, label: str, n_heldout: int) -> dict[str, Any]:
    zero = {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    return {
        "model_id": model_id,
        "label": label,
        "available": False,
        "n_heldout": n_heldout,
        "pearson_top100": dict(zero),
        "pearson_top500": dict(zero),
        "recall_at_1": dict(zero),
        "recall_at_5": dict(zero),
        "chance_recall_at_1": 0.0,
        "chance_recall_at_5": 0.0,
        "direction_concordance": dict(zero),
        "target_check": dict(zero),
        "target_reduction_pred_mean": 0.0,
        "target_reduction_obs_mean": 0.0,
        "coverage_90_raw": dict(zero),
        "coverage_90_calibrated": dict(zero),
        "by_effect_quartile": {
            q: {"n": 0, "pearson_top100": dict(zero), "direction_concordance": dict(zero)}
            for q in ("Q1", "Q2", "Q3", "Q4")
        },
        "per_perturbation": [],
        "retrieval_histogram": [],
    }


def evaluate_predictions(
    dataset: DatasetArtifacts,
    predictions: dict[str, dict[str, Any]],
    cfg: PipelineConfig,
    headline_model: str | None = None,
) -> dict[str, Any]:
    """Compute the complete metrics document for all models present in ``predictions``.

    ``predictions[model_id]``: {
        "label": str, "available": bool,
        "mean": (M_all, G), "sd_raw": (M_all, G), "sd_calibrated": (M_all, G),
    }
    """
    headline_model = headline_model or cfg.model_id
    pert = dataset.perturbations.reset_index(drop=True)
    test_mask = (pert["split"] == "test").to_numpy()
    test_idx = np.where(test_mask)[0]
    if test_idx.size == 0:
        raise ValueError("test split is empty; cannot evaluate")
    obs_all = dataset.delta_matrix
    obs_test = obs_all[test_idx]
    test_meta = pert.iloc[test_idx].reset_index(drop=True)
    target_gene_ids = test_meta["target_gene_id"].to_numpy(dtype=int)
    effect_norms = test_meta["effect_norm"].to_numpy(dtype=np.float64)
    # Retrieval ranks the true delta among the held-out (test-split) deltas only, so the
    # uniform-chance reference is 1 / n_heldout (and 5 / n_heldout for Recall@5).
    n_candidates = int(test_idx.size)

    per_pert_by_model: dict[str, dict[str, np.ndarray]] = {}
    metrics: dict[str, Any] = {}

    for model_id, payload in predictions.items():
        label = payload.get("label", model_id)
        if not payload.get("available", True):
            metrics[model_id] = _empty_model_metrics(model_id, label, int(test_idx.size))
            continue
        mean = np.asarray(payload["mean"], dtype=np.float64)[test_idx]
        sd_raw = np.asarray(payload["sd_raw"], dtype=np.float64)[test_idx]
        sd_cal = np.asarray(payload["sd_calibrated"], dtype=np.float64)[test_idx]
        target_pred = np.array([mean[i, target_gene_ids[i]] for i in range(len(test_idx))])
        target_obs = np.array([obs_test[i, target_gene_ids[i]] for i in range(len(test_idx))])
        per_pert = compute_per_perturbation(
            mean,
            sd_raw,
            sd_cal,
            obs_test,
            target_pred,
            target_obs,
            target_gene_ids,
            z90=cfg.z_value,
            top_k_primary=cfg.top_k_primary,
            top_k_secondary=cfg.top_k_secondary,
        )
        per_pert_by_model[model_id] = per_pert
        agg = aggregate_metrics(
            per_pert,
            effect_norms,
            n_candidates=n_candidates,
            n_boot=cfg.bootstrap_n,
            seed=cfg.seed,
        )
        per_pert_rows = []
        for i in range(len(test_idx)):
            per_pert_rows.append(
                {
                    "perturbation_id": str(test_meta.loc[i, "perturbation_id"]),
                    "target_symbol": str(test_meta.loc[i, "target_symbol"]),
                    "effect_norm": float(effect_norms[i]),
                    "pearson_top100": float(per_pert["pearson_top100"][i]),
                    "pearson_top500": float(per_pert["pearson_top500"][i]),
                    "retrieval_rank": int(per_pert["retrieval_rank"][i]),
                    "direction_concordance": float(per_pert["direction_concordance"][i]),
                    "target_pred": float(per_pert["target_pred"][i]),
                    "target_obs": float(per_pert["target_obs"][i]),
                    "coverage_90": float(per_pert["coverage_90_calibrated"][i]),
                }
            )
        metrics[model_id] = {
            "model_id": model_id,
            "label": label,
            "available": True,
            "n_heldout": agg["n_heldout"],
            "pearson_top100": agg["pearson_top100"],
            "pearson_top500": agg["pearson_top500"],
            "recall_at_1": agg["recall_at_1"],
            "recall_at_5": agg["recall_at_5"],
            "chance_recall_at_1": agg["chance_recall_at_1"],
            "chance_recall_at_5": agg["chance_recall_at_5"],
            "direction_concordance": agg["direction_concordance"],
            "target_check": agg["target_check"],
            "target_reduction_pred_mean": agg["target_reduction_pred_mean"],
            "target_reduction_obs_mean": agg["target_reduction_obs_mean"],
            "coverage_90_raw": agg["coverage_90_raw"],
            "coverage_90_calibrated": agg["coverage_90_calibrated"],
            "by_effect_quartile": agg["by_effect_quartile"],
            "per_perturbation": per_pert_rows,
            "retrieval_histogram": agg["retrieval_histogram"],
        }

    # ---- paired comparisons: headline vs baselines ----
    comparisons: list[dict[str, Any]] = []
    failing: list[str] = []
    beat_flags: dict[str, bool] = {}
    for baseline_id in BASELINE_MODELS:
        if baseline_id not in metrics or not metrics[baseline_id]["available"]:
            continue
        if headline_model not in per_pert_by_model:
            beat_flags[baseline_id] = False
            failing.append(baseline_id)
            continue
        beat = False
        for m_idx, metric_name in enumerate(COMPARED_METRICS):
            a = per_pert_by_model[headline_model][metric_name]
            b = per_pert_by_model[baseline_id][metric_name]
            ci = paired_bootstrap_ci(a, b, n_boot=cfg.bootstrap_n, seed=cfg.seed + 500 + m_idx)
            improved = bool(ci["mean"] > 0 and ci["ci_low"] > 0)
            comparisons.append(
                {
                    "model_id": headline_model,
                    "baseline_id": baseline_id,
                    "metric": metric_name,
                    "delta": ci["mean"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "improved": improved,
                }
            )
            if metric_name == "pearson_top100":
                beat = improved
        beat_flags[baseline_id] = beat
        if not beat:
            failing.append(baseline_id)

    beat_mean = beat_flags.get("baseline_mean", False)
    beat_ridge = beat_flags.get("baseline_ridge", False)
    beats_baselines = bool(beat_mean and beat_ridge)
    if not beat_mean:
        failing_note = "Headline model does not beat the perturbation-agnostic mean baseline on held-out Pearson@top100."
    elif not beat_ridge:
        failing_note = "Headline model does not beat the ridge baseline on held-out Pearson@top100."
    else:
        failing_note = ""

    return {
        "headline_model": headline_model,
        "beats_baselines": beats_baselines,
        "beat_mean": beat_mean,
        "beat_ridge": beat_ridge,
        "failing_baselines": failing,
        "failing_note": failing_note,
        "metrics": metrics,
        "comparisons": comparisons,
    }

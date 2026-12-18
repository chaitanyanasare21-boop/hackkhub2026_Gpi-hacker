"""Held-out evaluation metrics, computed in the backend only.

Per held-out (test-split) perturbation, aggregated over perturbations with
bootstrap 95% CIs:
  - Pearson correlation of predicted vs observed deltas on top-100 / top-500 observed DEGs
  - Retrieval rank of the true delta among all held-out deltas -> Recall@1, Recall@5, chance
  - Direction concordance on top observed DEGs
  - Target check: predicted vs observed on-target transcript reduction
  - Effect-size stratification (quartiles of observed delta norm)
  - 90% interval coverage (raw and calibrated)
"""

from __future__ import annotations

from typing import Any

import numpy as np

CI_KEYS = ("mean", "ci_low", "ci_high")


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size < 2:
        return 0.0
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def top_k_indices(obs_row: np.ndarray, k: int) -> np.ndarray:
    k = min(k, obs_row.shape[0])
    return np.argsort(-np.abs(obs_row), kind="stable")[:k]


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return an @ bn.T


def retrieval_ranks(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """For each held-out perturbation i: rank of observed delta i among all observed deltas,
    scored by cosine similarity to predicted delta i (1 = top, pessimistic on ties)."""
    sims = cosine_similarity_matrix(pred, obs)
    n = sims.shape[0]
    ranks = np.empty(n, dtype=np.int64)
    for i in range(n):
        true_sim = sims[i, i]
        ranks[i] = 1 + int(np.sum(sims[i] > true_sim + 1e-12))
    return ranks


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Bootstrap CI over perturbations for the mean of ``values``."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    n = v.size
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean = float(v.mean())
    if n == 1:
        return {"mean": mean, "ci_low": mean, "ci_high": mean}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = v[idx].mean(axis=1)
    # Widen to include the point estimate so mean is always inside [ci_low, ci_high]
    # (percentile bootstrap intervals can exclude it for small n / skewed statistics).
    lo = float(min(np.quantile(boot_means, alpha / 2), mean))
    hi = float(max(np.quantile(boot_means, 1 - alpha / 2), mean))
    return {"mean": mean, "ci_low": lo, "ci_high": hi}


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap CI for mean(a - b) with the same perturbation resample."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("paired bootstrap needs equal-length arrays")
    return bootstrap_ci(a - b, n_boot=n_boot, seed=seed, alpha=alpha)


def pearson_bootstrap_ci(
    pred: np.ndarray,
    obs: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Bootstrap CI for the Pearson correlation between predicted and observed vectors.

    Resamples perturbations with replacement and uses the bootstrap standard error:
    mean +/- z * SE (clipped to [-1, 1]), so mean is always inside [ci_low, ci_high].
    """
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    obs = np.asarray(obs, dtype=np.float64).reshape(-1)
    point = pearson(pred, obs)
    if pred.size < 3:
        return {"mean": point, "ci_low": point, "ci_high": point}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, pred.size, size=(n_boot, pred.size))
    boots = np.array([pearson(pred[i], obs[i]) for i in idx])
    se = float(boots.std(ddof=1))
    z = 1.959963984540054  # two-sided 95% normal quantile
    return {
        "mean": point,
        "ci_low": float(max(-1.0, point - z * se)),
        "ci_high": float(min(1.0, point + z * se)),
    }


def quartile_labels(effect_norms: np.ndarray) -> np.ndarray:
    """Rank-based quartiles Q1 (weakest) .. Q4 (strongest); robust to ties."""
    n = len(effect_norms)
    order = np.argsort(effect_norms, kind="stable")
    labels = np.empty(n, dtype=object)
    for q, chunk in enumerate(np.array_split(order, 4)):
        labels[chunk] = f"Q{q + 1}"
    return labels


def compute_per_perturbation(
    pred_mean: np.ndarray,  # (M, G)
    sd_raw: np.ndarray,  # (M, G)
    sd_calibrated: np.ndarray,  # (M, G)
    obs: np.ndarray,  # (M, G)
    target_pred: np.ndarray,  # (M,)
    target_obs: np.ndarray,  # (M,)
    target_gene_indices: np.ndarray,  # (M,) gene column of the target
    z90: float,
    top_k_primary: int = 100,
    top_k_secondary: int = 500,
) -> dict[str, np.ndarray]:
    m, g = obs.shape
    k1 = min(top_k_primary, g)
    k2 = min(top_k_secondary, g)
    pearson_100 = np.zeros(m)
    pearson_500 = np.zeros(m)
    dir_conc = np.zeros(m)
    cov_raw = np.zeros(m)
    cov_cal = np.zeros(m)
    for i in range(m):
        idx1 = top_k_indices(obs[i], k1)
        idx2 = top_k_indices(obs[i], k2)
        pearson_100[i] = pearson(pred_mean[i, idx1], obs[i, idx1])
        pearson_500[i] = pearson(pred_mean[i, idx2], obs[i, idx2])
        s_obs = np.sign(obs[i, idx1])
        s_pred = np.sign(pred_mean[i, idx1])
        dir_conc[i] = float((s_obs == s_pred).mean())
        cov_raw[i] = float((np.abs(obs[i] - pred_mean[i]) <= z90 * sd_raw[i]).mean())
        cov_cal[i] = float((np.abs(obs[i] - pred_mean[i]) <= z90 * sd_calibrated[i]).mean())
    ranks = retrieval_ranks(pred_mean, obs)
    return {
        "pearson_top100": pearson_100,
        "pearson_top500": pearson_500,
        "direction_concordance": dir_conc,
        "coverage_90_raw": cov_raw,
        "coverage_90_calibrated": cov_cal,
        "retrieval_rank": ranks,
        "recall_at_1": (ranks == 1).astype(np.float64),
        "recall_at_5": (ranks <= 5).astype(np.float64),
        "target_pred": np.asarray(target_pred, dtype=np.float64),
        "target_obs": np.asarray(target_obs, dtype=np.float64),
    }


def aggregate_metrics(
    per_pert: dict[str, np.ndarray],
    effect_norms: np.ndarray,
    n_candidates: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Aggregate per-perturbation arrays into the ModelMetrics payload (contract shape)."""

    def ci(name: str, s: int = 0) -> dict[str, float]:
        return bootstrap_ci(per_pert[name], n_boot=n_boot, seed=seed + s)

    m = int(len(effect_norms))
    ranks = per_pert["retrieval_rank"]
    # On-target check: Pearson correlation between predicted and observed on-target
    # deltas across held-out perturbations, with a perturbation-bootstrap CI.
    target_check = pearson_bootstrap_ci(
        per_pert["target_pred"], per_pert["target_obs"], n_boot=n_boot, seed=seed + 21
    )

    labels = quartile_labels(effect_norms)
    by_q: dict[str, Any] = {}
    for q in ("Q1", "Q2", "Q3", "Q4"):
        mask = labels == q
        if mask.sum() == 0:
            by_q[q] = {
                "n": 0,
                "pearson_top100": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0},
                "direction_concordance": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0},
            }
            continue
        by_q[q] = {
            "n": int(mask.sum()),
            "pearson_top100": bootstrap_ci(per_pert["pearson_top100"][mask], n_boot=n_boot, seed=seed + 31),
            "direction_concordance": bootstrap_ci(
                per_pert["direction_concordance"][mask], n_boot=n_boot, seed=seed + 32
            ),
        }

    # Retrieval-rank histogram
    rank_max = max(int(ranks.max()) if m else 1, 1)
    n_bins = min(20, max(1, rank_max))
    edges = np.linspace(0.5, rank_max + 0.5, n_bins + 1)
    counts, _ = np.histogram(ranks, bins=edges)
    histogram = [
        {
            "bin_start": int(np.ceil(edges[i])),
            "bin_end": int(np.floor(edges[i + 1])),
            "count": int(counts[i]),
        }
        for i in range(n_bins)
    ]

    n = max(int(n_candidates), 1)
    return {
        "n_heldout": m,
        "pearson_top100": ci("pearson_top100", 0),
        "pearson_top500": ci("pearson_top500", 1),
        "recall_at_1": ci("recall_at_1", 2),
        "recall_at_5": ci("recall_at_5", 3),
        "chance_recall_at_1": 1.0 / n,
        "chance_recall_at_5": min(5.0, float(n)) / n,
        "direction_concordance": ci("direction_concordance", 4),
        "target_check": target_check,
        "target_reduction_pred_mean": float(np.mean(per_pert["target_pred"])) if m else 0.0,
        "target_reduction_obs_mean": float(np.mean(per_pert["target_obs"])) if m else 0.0,
        "coverage_90_raw": ci("coverage_90_raw", 5),
        "coverage_90_calibrated": ci("coverage_90_calibrated", 6),
        "by_effect_quartile": by_q,
        "retrieval_histogram": histogram,
    }

"""Policy-comparison simulation on the fully observed dataset.

Protocol
  - For each seed: draw a hidden pool of perturbations, reveal an initial 30% as observed,
    hide the rest. All policies share the identical pool, initial set and seeds.
  - Each policy spends the same fixed budget in batches; after each batch the labels of
    the selected genes are revealed and the surrogate learner is REFIT deterministically.
  - Curves: hit recovery (fraction of pool hits observed) and held-out Recall@1 among the
    still-unobserved candidates, recorded against spent budget. AUC = trapezoidal mean over
    the budget axis. Paired-seed bootstrap CIs compare each policy against pure random.

Surrogate learner: closed-form ridge regression per responder gene over the exact same
pair+target feature tensor as the headline model (deterministic, no gradient steps). See
METHODS.md for why the simulation uses this fast surrogate instead of refitting the deep
ensemble at every simulated round.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import KMeans

from ..config import PipelineConfig
from ..features import FeatureBundle, build_features, feature_inputs_for_targets
from ..metrics import retrieval_ranks
from ..preprocess import DatasetArtifacts
from .policies import POLICIES, CandidatePool, propose_batch

DEFAULT_SIM_POLICIES = list(POLICIES)


class RidgeSurrogate:
    """Per-gene ridge regression on pair features; closed form; deterministic."""

    def __init__(self, alpha: float = 5.0):
        self.alpha = float(alpha)
        self.W: np.ndarray | None = None  # (G, D)
        self.inv_mats: np.ndarray | None = None  # (G, D, D)
        self.sigma2: np.ndarray | None = None  # (G,)

    def fit(self, inputs: np.ndarray, deltas: np.ndarray) -> "RidgeSurrogate":
        # inputs: (T, G, D); deltas: (T, G)
        t, g, d = inputs.shape
        eye = np.eye(d, dtype=np.float64) * self.alpha
        w = np.zeros((g, d), dtype=np.float64)
        inv_mats = np.zeros((g, d, d), dtype=np.float64)
        sigma2 = np.zeros(g, dtype=np.float64)
        for j in range(g):
            xj = inputs[:, j, :].astype(np.float64)
            yj = deltas[:, j].astype(np.float64)
            a = xj.T @ xj + eye
            inv_a = np.linalg.inv(a)
            wj = inv_a @ (xj.T @ yj)
            resid = yj - xj @ wj
            w[j] = wj
            inv_mats[j] = inv_a
            sigma2[j] = max(float(np.mean(resid**2)), 1e-6)
        self.W = w
        self.inv_mats = inv_mats
        self.sigma2 = sigma2
        return self

    def predict(self, inputs_for_targets: np.ndarray) -> dict[str, np.ndarray]:
        """inputs_for_targets: (B, G, D). Returns mean (B,G), sd (B,G), effect_sigma (B,)."""
        assert self.W is not None and self.inv_mats is not None and self.sigma2 is not None
        x = inputs_for_targets.astype(np.float64)
        mean = np.einsum("bgd,gd->bg", x, self.W)
        # predictive variance: sigma2_j * x_j^T inv_j x_j
        tmp = np.einsum("gij,bgj->bgi", self.inv_mats, x)
        quad = np.einsum("bgi,bgi->bg", x, tmp)
        var = np.maximum(quad, 0.0) * self.sigma2[None, :]
        sd = np.sqrt(var)
        effect_sigma = np.sqrt(var.sum(axis=1))
        return {"mean": mean, "sd": sd, "effect_sigma": effect_sigma}


def _trapezoid_auc(points_x: np.ndarray, values: np.ndarray) -> float:
    x = np.asarray(points_x, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        return float(y[0]) if y.size else 0.0
    area = np.trapezoid(y, x) if hasattr(np, "trapezoid") else float(np.trapz(y, x))
    span = float(x[-1] - x[0])
    return float(area / span) if span > 0 else float(y.mean())


def _bootstrap_over_seeds(
    per_seed: np.ndarray, n_boot: int, seed: int
) -> dict[str, float]:
    """CI for the mean over seeds (per_seed: (S,) or (S, P))."""
    arr = np.asarray(per_seed, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = arr.shape[0]
    if n == 1:
        m = arr.mean(axis=0)
        return {"mean": m if arr.ndim == 1 else m, "ci_low": m, "ci_high": m}
    idx = rng.integers(0, n, size=(n_boot, n))
    if arr.ndim == 1:
        boots = arr[idx].mean(axis=1)
        m = float(arr.mean())
        # Widen to include the point estimate so mean is always inside [ci_low, ci_high].
        return {
            "mean": m,
            "ci_low": float(min(np.quantile(boots, 0.025), m)),
            "ci_high": float(max(np.quantile(boots, 0.975), m)),
        }
    boots = arr[idx].mean(axis=1)  # (n_boot, P)
    means = arr.mean(axis=0)
    return {
        "mean": means,
        "ci_low": np.minimum(np.quantile(boots, 0.025, axis=0), means),
        "ci_high": np.maximum(np.quantile(boots, 0.975, axis=0), means),
    }


def _paired_auc_ci(diff: np.ndarray, n_boot: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = diff.shape[0]
    if n == 1:
        v = float(diff[0])
        return {"mean": v, "ci_low": v, "ci_high": v}
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    m = float(diff.mean())
    return {
        "mean": m,
        "ci_low": float(min(np.quantile(boots, 0.025), m)),
        "ci_high": float(max(np.quantile(boots, 0.975), m)),
    }


def embedding_clusters_for_dataset(bundle: FeatureBundle, seed: int, n_clusters: int = 16) -> np.ndarray:
    n = bundle.spec.n_genes
    k = min(n_clusters, n)
    km = KMeans(n_clusters=k, random_state=int(seed), n_init=5)
    return km.fit_predict(bundle.diffusion).astype(np.int64)


def simulate_policy_comparison(
    dataset: DatasetArtifacts,
    cfg: PipelineConfig,
    policies: list[str] | None = None,
    n_seeds: int | None = None,
    budget: int | None = None,
    batch_size: int | None = None,
    pool_size: int | None = None,
    objective: str = "find_hits",
) -> dict[str, Any]:
    policies = policies or DEFAULT_SIM_POLICIES
    n_seeds = int(n_seeds or cfg.al_sim_seeds)
    budget = int(budget or cfg.al_sim_budget)
    batch_size = int(batch_size or cfg.al_sim_batch_size)
    pool_size = int(pool_size or cfg.al_sim_pool_size)

    pert = dataset.perturbations.reset_index(drop=True)
    n_pert = len(pert)
    pool_size = min(pool_size, n_pert)
    if pool_size <= batch_size:
        raise ValueError("pool_size must exceed batch_size")
    n_init = max(1, int(round(0.30 * pool_size)))
    if budget > pool_size - n_init:
        raise ValueError("budget cannot exceed the number of hidden candidates in the pool")

    bundle = build_features(dataset.genes, dataset.annotations, dataset.edges)
    n_genes = bundle.spec.n_genes
    inputs_all = feature_inputs_for_targets(bundle, np.arange(n_genes))  # (N, G, D)
    gene_symbols = dataset.genes.sort_values("gene_id")["symbol"].astype(str).tolist()
    gene_community = dataset.genes.sort_values("gene_id")["community"].to_numpy(dtype=np.int64)
    clusters = embedding_clusters_for_dataset(bundle, cfg.seed)

    delta_all = dataset.delta_matrix  # (M, G) aligned to pert rows
    target_all = pert["target_gene_id"].to_numpy(dtype=int)
    hit_all = pert["is_hit"].to_numpy(dtype=bool)
    effect_all = pert["effect_norm"].to_numpy(dtype=np.float64)

    # deterministic checkpoint schedule shared by all policies/seeds
    schedule: list[int] = [0]
    spent = 0
    while spent < budget:
        step = min(batch_size, budget - spent)
        spent += step
        schedule.append(spent)
    n_points = len(schedule)

    curves: dict[str, dict[str, np.ndarray]] = {
        pol: {
            "hit_recovery": np.zeros((n_seeds, n_points)),
            "recall_at_1": np.zeros((n_seeds, n_points)),
            "auc_hit": np.zeros(n_seeds),
            "auc_recall": np.zeros(n_seeds),
        }
        for pol in policies
    }

    for s in range(n_seeds):
        seed_s = cfg.seed + 7919 * s
        pool_rng = np.random.default_rng(seed_s)
        pool_rows = pool_rng.permutation(n_pert)[:pool_size]
        init_rows = pool_rows[:n_init]
        hidden_rows = pool_rows[n_init:]
        pool_hits = int(hit_all[pool_rows].sum())

        for policy in policies:
            rng = np.random.default_rng(seed_s + 17)
            observed_rows: list[int] = init_rows.tolist()
            unselected: list[int] = hidden_rows.tolist()
            spent_now = 0
            point_idx = 1
            hit_curve = np.zeros(n_points)
            recall_curve = np.zeros(n_points)
            last_recall = 0.0

            init_hits = int(hit_all[init_rows].sum())
            hit_curve[0] = init_hits / pool_hits if pool_hits > 0 else 0.0
            # recall@1 at budget 0
            surrogate = RidgeSurrogate(alpha=5.0).fit(
                inputs_all[target_all[observed_rows]], delta_all[observed_rows]
            )
            last_recall = _recall_at_1(surrogate, inputs_all, target_all, delta_all, unselected)
            recall_curve[0] = last_recall

            while spent_now < budget and unselected:
                obs_targets = target_all[observed_rows]
                pred_obs = surrogate.predict(inputs_all[obs_targets]) if len(observed_rows) else None
                observed_embeddings = None
                if pred_obs is not None:
                    observed_embeddings = np.concatenate([pred_obs["mean"], pred_obs["sd"]], axis=1)

                cand_rows = np.asarray(unselected, dtype=int)
                cand_targets = target_all[cand_rows]
                pred = surrogate.predict(inputs_all[cand_targets])
                cand_effect = np.linalg.norm(pred["mean"], axis=1)
                cand_unc = pred["sd"].mean(axis=1)
                cand_emb = np.concatenate([pred["mean"], pred["sd"]], axis=1)
                pool = CandidatePool(
                    gene_ids=cand_targets,
                    symbols=[gene_symbols[t] for t in cand_targets],
                    communities=gene_community[cand_targets],
                    clusters=clusters[cand_targets],
                    effect_norm=cand_effect,
                    uncertainty=cand_unc,
                    embeddings=cand_emb,
                    effect_sigma=pred["effect_sigma"],
                    observed_embeddings=observed_embeddings,
                )
                k = min(batch_size, budget - spent_now, len(unselected))
                proposals = propose_batch(policy, objective, pool, k, len(observed_rows) - n_init, rng)
                picked = [int(p.candidate_index) for p in proposals]
                picked_rows = [int(cand_rows[i]) for i in picked]
                picked_set = set(picked_rows)
                unselected = [r for r in unselected if r not in picked_set]
                observed_rows = observed_rows + picked_rows
                spent_now += len(picked_rows)

                # refit surrogate deterministically on revealed labels
                surrogate = RidgeSurrogate(alpha=5.0).fit(
                    inputs_all[target_all[observed_rows]], delta_all[observed_rows]
                )
                last_recall = _recall_at_1(surrogate, inputs_all, target_all, delta_all, unselected)
                hits_now = int(hit_all[observed_rows].sum())
                hit_curve[point_idx] = hits_now / pool_hits if pool_hits > 0 else 0.0
                recall_curve[point_idx] = last_recall
                point_idx += 1

            while point_idx < n_points:  # pool exhausted early
                hit_curve[point_idx] = hit_curve[point_idx - 1]
                recall_curve[point_idx] = recall_curve[point_idx - 1]
                point_idx += 1

            x = np.asarray(schedule[:n_points], dtype=np.float64)
            curves[policy]["hit_recovery"][s] = hit_curve
            curves[policy]["recall_at_1"][s] = recall_curve
            curves[policy]["auc_hit"][s] = _trapezoid_auc(x, hit_curve)
            curves[policy]["auc_recall"][s] = _trapezoid_auc(x, recall_curve)

    n_boot = min(1000, max(200, 20 * n_seeds))
    policy_labels = {
        "default_hybrid": "Default hybrid (exploit + random, never zero random)",
        "random": "Pure random (baseline)",
        "uncertainty": "Pure uncertainty sampling (baseline)",
        "greedy_expected_effect": "Pure greedy expected effect (baseline)",
    }
    results: list[dict[str, Any]] = []
    for pol in policies:
        hr = _bootstrap_over_seeds(curves[pol]["hit_recovery"], n_boot, cfg.seed + 11)
        rc = _bootstrap_over_seeds(curves[pol]["recall_at_1"], n_boot, cfg.seed + 12)
        auc_h = _bootstrap_over_seeds(curves[pol]["auc_hit"], n_boot, cfg.seed + 13)
        auc_r = _bootstrap_over_seeds(curves[pol]["auc_recall"], n_boot, cfg.seed + 14)

        def _point_list(res: dict[str, Any]) -> list[dict[str, float]]:
            return [
                {"mean": float(res["mean"][i]), "ci_low": float(res["ci_low"][i]), "ci_high": float(res["ci_high"][i])}
                for i in range(len(schedule))
            ]

        def _scalar_ci(res: dict[str, Any]) -> dict[str, float]:
            return {"mean": float(res["mean"]), "ci_low": float(res["ci_low"]), "ci_high": float(res["ci_high"])}

        entry: dict[str, Any] = {
            "policy": pol,
            "policy_label": policy_labels.get(pol, pol),
            "seeds": n_seeds,
            "budget_points": list(schedule),
            "hit_recovery": _point_list(hr),
            "recall_at_1": _point_list(rc),
            "auc_hit_recovery": _scalar_ci(auc_h),
            "auc_recall_at_1": _scalar_ci(auc_r),
        }
        results.append(entry)

    # paired-seed bootstrap comparisons vs random
    comparisons: list[dict[str, Any]] = []
    if "random" in policies:
        base_hit = curves["random"]["auc_hit"]
        base_rec = curves["random"]["auc_recall"]
        for idx, pol in enumerate(policies):
            if pol == "random":
                continue
            for metric, arr, base in (
                ("auc_hit_recovery", curves[pol]["auc_hit"], base_hit),
                ("auc_recall_at_1", curves[pol]["auc_recall"], base_rec),
            ):
                ci = _paired_auc_ci(arr - base, n_boot, cfg.seed + 31 + idx)
                comparisons.append(
                    {
                        "policy": pol,
                        "baseline": "random",
                        "metric": metric,
                        "delta": ci["mean"],
                        "ci_low": ci["ci_low"],
                        "ci_high": ci["ci_high"],
                        "improved": bool(ci["ci_low"] > 0),
                    }
                )

    return {
        "dataset_version": dataset.dataset_version,
        "n_seeds": n_seeds,
        "budget": budget,
        "batch_size": batch_size,
        "pool_size": pool_size,
        "objective": objective,
        "seed_base": int(cfg.seed),
        "surrogate": {
            "type": "ridge-per-gene",
            "alpha": 5.0,
            "features": "pair+target feature tensor (identical to headline model)",
            "refit": "after every revealed batch, deterministic given seed",
        },
        "curves": results,
        "comparisons": comparisons,
        "config": {
            "policies": policies,
            "n_seeds": n_seeds,
            "budget": budget,
            "batch_size": batch_size,
            "pool_size": pool_size,
            "objective": objective,
            "seed_base": int(cfg.seed),
        },
    }


def _recall_at_1(
    surrogate: RidgeSurrogate,
    inputs_all: np.ndarray,
    target_all: np.ndarray,
    delta_all: np.ndarray,
    unobserved_rows: list[int],
) -> float:
    if len(unobserved_rows) == 0:
        return 0.0
    if len(unobserved_rows) == 1:
        return 1.0
    rows = np.asarray(unobserved_rows, dtype=int)
    pred = surrogate.predict(inputs_all[target_all[rows]])["mean"]
    obs = delta_all[rows]
    ranks = retrieval_ranks(pred, obs)
    return float((ranks == 1).mean())

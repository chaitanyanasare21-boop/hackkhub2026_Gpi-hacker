"""Acquisition functions and batch policies (pure numpy, unit-tested).

Objectives
  - "find_hits": expected improvement on effect strength
  - "learn_model": coverage via BADGE-style embeddings / k-means++ seeding

Policies
  - "random": pure uniform random baseline
  - "uncertainty": pure uncertainty sampling baseline
  - "greedy_expected_effect": pure greedy expected effect baseline
  - "default_hybrid": round 0 = 30% stratified random + 70% objective acquisition;
    later rounds = 50% exploit (ensemble disagreement x expected effect, de-duplicated
    by embedding cluster) + 50% random within clusters. The random share never drops to 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

POLICIES = ("default_hybrid", "random", "uncertainty", "greedy_expected_effect")
OBJECTIVES = ("find_hits", "learn_model")


@dataclass
class CandidatePool:
    gene_ids: np.ndarray  # (C,) int
    symbols: list[str]
    communities: np.ndarray  # (C,) int
    clusters: np.ndarray  # (C,) int  (embedding clusters)
    effect_norm: np.ndarray  # (C,) expected effect strength (e.g. ||predicted delta||)
    uncertainty: np.ndarray  # (C,) ensemble disagreement (e.g. mean calibrated SD)
    embeddings: np.ndarray  # (C, D) gradient/embedding vectors for coverage acquisition
    effect_sigma: np.ndarray | None = None  # (C,) uncertainty on effect strength (EI scale)
    observed_embeddings: np.ndarray | None = None  # (C_obs, D) embeddings of already-observed genes

    def __post_init__(self) -> None:
        c = len(self.gene_ids)
        self.gene_ids = np.asarray(self.gene_ids, dtype=np.int64)
        self.communities = np.asarray(self.communities, dtype=np.int64)
        self.clusters = np.asarray(self.clusters, dtype=np.int64)
        self.effect_norm = np.asarray(self.effect_norm, dtype=np.float64)
        self.uncertainty = np.asarray(self.uncertainty, dtype=np.float64)
        self.embeddings = np.asarray(self.embeddings, dtype=np.float64)
        if self.effect_sigma is None:
            self.effect_sigma = np.maximum(0.1 * self.effect_norm, 1e-3)
        else:
            self.effect_sigma = np.asarray(self.effect_sigma, dtype=np.float64)
        if len(self.symbols) != c:
            raise ValueError("symbols length mismatch")


@dataclass
class Proposal:
    candidate_index: int  # index into CandidatePool arrays (NOT gene_id)
    gene_id: int
    symbol: str
    component: str  # exploit | random | uncertainty | expected_effect
    score: float


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.ones_like(x)
    return (x - lo) / (hi - lo)


# --------------------------------------------------------------- acquisitions


def score_uncertainty(uncertainty: np.ndarray) -> np.ndarray:
    return np.asarray(uncertainty, dtype=np.float64)


def score_greedy_expected_effect(effect_norm: np.ndarray) -> np.ndarray:
    return np.asarray(effect_norm, dtype=np.float64)


def expected_improvement(
    mu: np.ndarray,
    sigma: np.ndarray,
    best_observed: float,
    xi: float = 0.01,
) -> np.ndarray:
    """EI for maximizing a scalar objective ~ N(mu, sigma^2) with incumbent ``best_observed``."""
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-9)
    imp = mu - float(best_observed) - xi
    z = imp / sigma
    from scipy.stats import norm

    cdf = norm.cdf(z)
    pdf = norm.pdf(z)
    return np.maximum(imp * cdf + sigma * pdf, 0.0)


def _pairwise_distances(points: np.ndarray) -> np.ndarray:
    sq = np.sum(points * points, axis=1, keepdims=True)
    d2 = sq + sq.T - 2.0 * (points @ points.T)
    return np.maximum(d2, 0.0)


def kmeans_pp_select(
    points: np.ndarray,
    k: int,
    rng: np.random.Generator,
    initial_points: np.ndarray | None = None,
) -> list[int]:
    """k-means++ seeding: returns k indices into ``points`` (no replacement, deterministic given rng)."""
    n = points.shape[0]
    k = min(int(k), n)
    if k <= 0:
        return []
    points = np.asarray(points, dtype=np.float64)
    chosen: list[int] = []
    available = np.ones(n, dtype=bool)

    if initial_points is not None and len(initial_points) > 0:
        d2 = _pairwise_distances(points).min(axis=1) * 0.0
        init = np.asarray(initial_points, dtype=np.float64)
        d2 = ((points[:, None, :] - init[None, :, :]) ** 2).sum(axis=2).min(axis=1)
    else:
        first = int(rng.integers(0, n))
        chosen.append(first)
        available[first] = False
        d2 = _pairwise_distances(points)[first].copy()
        if k == 1:
            return chosen

    for _ in range(len(chosen), k):
        weights = np.where(available, d2, 0.0)
        total = float(weights.sum())
        if total <= 1e-15:
            remaining = np.where(available)[0]
            pick = int(remaining[rng.integers(0, len(remaining))])
        else:
            probs = weights / total
            pick = int(rng.choice(n, p=probs))
            if not available[pick]:  # numerical guard
                remaining = np.where(available)[0]
                pick = int(remaining[rng.integers(0, len(remaining))])
        chosen.append(pick)
        available[pick] = False
        d2 = np.minimum(d2, _pairwise_distances(points)[pick])
    return chosen


def badge_scores(
    embeddings: np.ndarray,
    uncertainty: np.ndarray,
    observed_embeddings: np.ndarray | None = None,
) -> np.ndarray:
    """BADGE-style acquisition score: gradient-norm (uncertainty proxy) times distance to the
    already-covered embedding set. Without observed embeddings, distance is taken to the
    centroid of the candidate pool."""
    emb = np.asarray(embeddings, dtype=np.float64)
    unc = np.maximum(np.asarray(uncertainty, dtype=np.float64), 0.0)
    if observed_embeddings is not None and len(observed_embeddings) > 0:
        obs = np.asarray(observed_embeddings, dtype=np.float64)
        d2 = ((emb[:, None, :] - obs[None, :, :]) ** 2).sum(axis=2).min(axis=1)
    else:
        center = emb.mean(axis=0, keepdims=True)
        d2 = ((emb - center) ** 2).sum(axis=1)
    dist = np.sqrt(np.maximum(d2, 0.0))
    if dist.max() > 1e-12:
        dist = dist / dist.max()
    if unc.max() > 1e-12:
        unc = unc / unc.max()
    return unc * (0.25 + dist)


def _score_for_objective(
    objective: str,
    pool: CandidatePool,
    best_observed: float,
) -> tuple[np.ndarray, str]:
    if objective == "find_hits":
        scores = expected_improvement(pool.effect_norm, pool.effect_sigma, best_observed)
        return scores, "expected_effect"
    scores = badge_scores(pool.embeddings, pool.uncertainty, pool.observed_embeddings)
    return scores, "uncertainty"


def _stratified_random(
    available: np.ndarray,
    strata: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> list[int]:
    """Proportional random allocation across strata (round-robin over shuffled strata)."""
    k = min(int(k), len(available))
    if k <= 0:
        return []
    buckets: dict[int, list[int]] = {}
    for idx in available:
        buckets.setdefault(int(strata[idx]), []).append(int(idx))
    keys = sorted(buckets.keys())
    for key in keys:
        arr = buckets[key]
        rng.shuffle(arr)
    chosen: list[int] = []
    cursor = 0
    while len(chosen) < k:
        key = keys[cursor % len(keys)]
        bucket = buckets[key]
        if bucket:
            chosen.append(bucket.pop())
        cursor += 1
        if all(len(b) == 0 for b in buckets.values()):
            break
    return chosen


def _greedy_topk_cluster_dedup(
    scores: np.ndarray,
    available: np.ndarray,
    k: int,
    clusters: np.ndarray,
) -> list[int]:
    """Pick highest-score candidates; at most one per embedding cluster, then fill from leftovers."""
    k = min(int(k), len(available))
    if k <= 0:
        return []
    order = sorted(available.tolist(), key=lambda i: (-float(scores[i]), int(i)))
    chosen: list[int] = []
    used_clusters: set[int] = set()
    leftover: list[int] = []
    for idx in order:
        cl = int(clusters[idx])
        if cl not in used_clusters:
            used_clusters.add(cl)
            chosen.append(idx)
            if len(chosen) == k:
                return chosen
        else:
            leftover.append(idx)
    for idx in leftover:
        chosen.append(idx)
        if len(chosen) == k:
            break
    return chosen


def _topk(scores: np.ndarray, available: np.ndarray, k: int) -> list[int]:
    order = sorted(available.tolist(), key=lambda i: (-float(scores[i]), int(i)))
    return order[: min(k, len(order))]


# --------------------------------------------------------------------- policy


def propose_batch(
    policy: str,
    objective: str,
    pool: CandidatePool,
    k: int,
    round_index: int,
    rng: np.random.Generator,
    available_mask: np.ndarray | None = None,
    best_observed: float | None = None,
) -> list[Proposal]:
    """Propose up to ``k`` candidates from ``pool`` according to policy/objective.

    ``available_mask``: boolean mask over pool entries still eligible (not yet in ledger).
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}")
    n = len(pool.gene_ids)
    if available_mask is None:
        available_mask = np.ones(n, dtype=bool)
    available = np.where(available_mask)[0]
    k_eff = min(int(k), len(available))
    if k_eff <= 0:
        return []
    if best_observed is None:
        best_observed = float(np.quantile(pool.effect_norm[available], 0.9)) if len(available) else 0.0

    def make(idx: int, component: str, score: float) -> Proposal:
        return Proposal(
            candidate_index=int(idx),
            gene_id=int(pool.gene_ids[idx]),
            symbol=pool.symbols[idx],
            component=component,
            score=float(score),
        )

    if policy == "random":
        picked = list(rng.choice(available, size=k_eff, replace=False))
        return [make(i, "random", 1.0) for i in picked]

    if policy == "uncertainty":
        scores = score_uncertainty(pool.uncertainty)
        return [make(i, "uncertainty", scores[i]) for i in _topk(scores, available, k_eff)]

    if policy == "greedy_expected_effect":
        scores = score_greedy_expected_effect(pool.effect_norm)
        return [make(i, "expected_effect", scores[i]) for i in _topk(scores, available, k_eff)]

    # ---------------- default_hybrid ----------------
    scores, exploit_component = _score_for_objective(objective, pool, best_observed)

    if round_index == 0:
        k_rand = min(k_eff, max(1, int(round(0.30 * k_eff)))) if k_eff >= 2 else k_eff
        rand_idx = _stratified_random(available, pool.communities, k_rand, rng)
        remaining = np.array([i for i in available if i not in set(rand_idx)], dtype=np.int64)
        proposals = [make(i, "random", 0.0) for i in rand_idx]
        k_rest = k_eff - len(rand_idx)
        if k_rest > 0 and len(remaining) > 0:
            if objective == "learn_model":
                local = kmeans_pp_select(pool.embeddings[remaining], k_rest, rng)
                picks = [int(remaining[j]) for j in local]
                proposals += [make(i, "uncertainty", float(scores[i])) for i in picks]
            else:
                picks = _greedy_topk_cluster_dedup(scores, remaining, k_rest, pool.clusters)
                proposals += [make(i, exploit_component, float(scores[i])) for i in picks]
        return proposals

    # later rounds: 50% exploit + 50% random within clusters; random share never 0
    k_exploit = min(k_eff, max(1, int(round(0.50 * k_eff))))
    k_rand = k_eff - k_exploit
    if k_eff >= 2 and k_rand == 0:
        k_exploit -= 1
        k_rand = 1
    if objective == "learn_model" and pool.observed_embeddings is not None:
        # coverage-style exploit: combine uncertainty x expected effect with BADGE distance
        base = badge_scores(pool.embeddings, pool.uncertainty, pool.observed_embeddings)
        strong = _normalize(pool.effect_norm)
        scores = base * (0.3 + 0.7 * strong)
    elif objective == "find_hits":
        # disagreement x expected effect: EI already scales with sigma; weight by uncertainty
        scores = scores * (0.25 + 0.75 * _normalize(pool.uncertainty))
    exploit_idx = _greedy_topk_cluster_dedup(scores, available, k_exploit, pool.clusters)
    remaining = np.array([i for i in available if i not in set(exploit_idx)], dtype=np.int64)
    rand_idx = _stratified_random(remaining, pool.clusters, k_rand, rng)  # random within clusters
    proposals = [make(i, exploit_component, float(scores[i])) for i in exploit_idx]
    proposals += [make(i, "random", 0.0) for i in rand_idx]
    return proposals

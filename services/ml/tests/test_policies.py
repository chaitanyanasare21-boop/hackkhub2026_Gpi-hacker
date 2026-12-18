"""Acquisition functions and batch-policy behaviour."""

from __future__ import annotations

import numpy as np
import pytest
from virtualcell_ml.active.policies import (
    POLICIES,
    CandidatePool,
    Proposal,
    badge_scores,
    expected_improvement,
    kmeans_pp_select,
    propose_batch,
)


def _pool(n: int = 30, d: int = 6, seed: int = 0) -> CandidatePool:
    rng = np.random.default_rng(seed)
    return CandidatePool(
        gene_ids=np.arange(100, 100 + n, dtype=np.int64),
        symbols=[f"GENE{100 + i:03d}" for i in range(n)],
        communities=np.arange(n) % 4,
        clusters=np.arange(n) % 5,
        effect_norm=rng.random(n),
        uncertainty=rng.random(n),
        embeddings=rng.normal(size=(n, d)),
    )


def test_expected_improvement_nonnegative_and_monotone():
    mu = np.array([0.0, 0.5, 1.0, 2.0])
    sigma = np.full(4, 0.2)
    ei = expected_improvement(mu, sigma, best_observed=0.6)
    assert np.all(ei >= 0.0)
    assert ei[3] > ei[2] > ei[0]
    # zero sigma is guarded (finite result)
    assert np.all(np.isfinite(expected_improvement(mu, np.zeros(4), best_observed=0.1)))


def test_badge_scores_prefer_uncertain_far_points():
    emb = np.array([[0.0, 0.0], [10.0, 0.0], [0.1, 0.0]])
    unc = np.array([0.0, 1.0, 1.0])
    scores = badge_scores(emb, unc, observed_embeddings=np.array([[0.0, 0.0]]))
    assert scores[1] == pytest.approx(scores.max())
    assert scores[0] == pytest.approx(0.0)


def test_kmeans_pp_select_returns_unique_indices():
    points = np.random.default_rng(3).normal(size=(25, 4))
    rng = np.random.default_rng(11)
    idx = kmeans_pp_select(points, 6, rng)
    assert len(idx) == 6 and len(set(idx)) == 6
    assert all(0 <= i < 25 for i in idx)
    # k >= n returns all points once
    all_idx = kmeans_pp_select(points[:4], 10, np.random.default_rng(1))
    assert sorted(all_idx) == [0, 1, 2, 3]
    # deterministic given the same rng seed
    assert kmeans_pp_select(points, 6, np.random.default_rng(11)) == idx


@pytest.mark.parametrize("policy", POLICIES)
def test_every_policy_respects_batch_size_uniqueness_and_availability(policy: str):
    pool = _pool()
    available = np.ones(len(pool.gene_ids), dtype=bool)
    available[:10] = False
    for k in (1, 3, 6):
        rng = np.random.default_rng(42 + k)
        props = propose_batch(policy, "find_hits", pool, k, 0, rng, available_mask=available)
        assert 1 <= len(props) <= k
        ids = [p.gene_id for p in props]
        assert len(set(ids)) == len(ids)
        assert all(int(p.candidate_index) >= 10 for p in props)
        assert all(isinstance(p, Proposal) for p in props)


def test_random_policy_is_deterministic_given_rng():
    pool = _pool()
    a = propose_batch("random", "find_hits", pool, 5, 0, np.random.default_rng(9))
    b = propose_batch("random", "find_hits", pool, 5, 0, np.random.default_rng(9))
    assert [p.gene_id for p in a] == [p.gene_id for p in b]
    c = propose_batch("random", "find_hits", pool, 5, 0, np.random.default_rng(10))
    assert [p.gene_id for p in a] != [p.gene_id for p in c]


def test_uncertainty_and_greedy_pick_top_scores():
    pool = _pool()
    unc = propose_batch("uncertainty", "find_hits", pool, 5, 0, np.random.default_rng(1))
    top_unc = set(np.argsort(-pool.uncertainty, kind="stable")[:5].tolist())
    assert {p.candidate_index for p in unc} == top_unc
    assert all(p.component == "uncertainty" for p in unc)

    greedy = propose_batch("greedy_expected_effect", "find_hits", pool, 5, 0, np.random.default_rng(1))
    top_eff = set(np.argsort(-pool.effect_norm, kind="stable")[:5].tolist())
    assert {p.candidate_index for p in greedy} == top_eff
    assert all(p.component == "expected_effect" for p in greedy)


def test_hybrid_round0_has_stratified_random_share():
    pool = _pool(n=30)
    props = propose_batch("default_hybrid", "find_hits", pool, 10, 0, np.random.default_rng(5))
    assert len(props) == 10
    n_random = sum(1 for p in props if p.component == "random")
    assert n_random == 3  # 30% of 10
    rand_communities = {int(pool.communities[p.candidate_index]) for p in props if p.component == "random"}
    assert len(rand_communities) >= 2  # stratified across communities


def test_hybrid_later_rounds_never_drop_random_to_zero():
    pool = _pool(n=30)
    for objective in ("find_hits", "learn_model"):
        for k in (2, 3, 5, 8, 11):
            props = propose_batch(
                "default_hybrid", objective, pool, k, 1, np.random.default_rng(77 + k)
            )
            assert len(props) == k
            n_random = sum(1 for p in props if p.component == "random")
            assert n_random >= 1, f"random share dropped to zero for k={k}, objective={objective}"
            assert len({p.gene_id for p in props}) == k


def test_hybrid_exploit_is_cluster_deduplicated_when_possible():
    pool = _pool(n=30)
    props = propose_batch("default_hybrid", "find_hits", pool, 6, 1, np.random.default_rng(3))
    exploit = [p for p in props if p.component != "random"]
    assert len(exploit) == 3
    clusters = [int(pool.clusters[p.candidate_index]) for p in exploit]
    assert len(set(clusters)) == len(clusters)


def test_learn_model_round0_uses_kmeans_seeding_without_crash():
    pool = _pool(n=24)
    props = propose_batch("default_hybrid", "learn_model", pool, 7, 0, np.random.default_rng(8))
    assert len(props) == 7
    assert sum(1 for p in props if p.component == "random") >= 1
    # observed embeddings path in later rounds
    pool.observed_embeddings = pool.embeddings[:3]
    later = propose_batch("default_hybrid", "learn_model", pool, 7, 2, np.random.default_rng(8))
    assert len(later) == 7
    assert sum(1 for p in later if p.component == "random") >= 1


def test_unknown_policy_or_objective_raises():
    pool = _pool(n=5)
    with pytest.raises(ValueError):
        propose_batch("nope", "find_hits", pool, 2, 0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        propose_batch("random", "nope", pool, 2, 0, np.random.default_rng(0))

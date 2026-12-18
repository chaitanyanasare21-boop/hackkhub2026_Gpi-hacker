"""Blind-oracle active-learning benchmark with a live cell-line / blind-seed swap.

The oracle is a deterministic synthetic Perturb-seq screen generated from
``(cell_line, blind_seed)``. It is independent from the production fixture: every
blind seed defines a fresh screen (network, gene sensitivities, pathway signs,
baseline expression, Gamma-Poisson cell counts) and a fresh perturbation split.

Split protocol (zero leakage):
  - ``probe``  : held-out perturbations never shown to any policy; used only to score
                 the learning curve (unseen/OOD perturbations).
  - ``init``   : initially observed perturbations (labels revealed before round 1).
  - ``candidates``: hidden pool; each round acquires ``batch_size`` (default 20)
                 perturbations whose labels are revealed only after the whole batch
                 is proposed. The acquisition policy never sees probe labels nor
                 candidate labels before they are selected.
  - 24 init + 10 rounds x 20 = 224 observed perturbations; the 32 probe
    perturbations stay unseen throughout (288 genes / 256 perturbations).

Policies compared on the identical oracle split:
  - ``adaptive``      : effect-weighted transductive V-optimal design. Sequentially
                        (within a batch) picks the candidate that maximally reduces
                        the surrogate's posterior predictive variance on the probe
                        features, summed over genes and weighted by residual variance
                        times predicted probe-response energy. Rank-1 Sherman-Morrison
                        updates make the batch greedy but diverse. Uses feature
                        geometry and already-fitted predictions only (probe labels
                        are never touched).
  - ``random``        : uniform random acquisition without replacement (baseline).
  - ``linear``        : ridge-linear greedy expected effect: picks the candidates
                        with the largest predicted response norm under the
                        per-gene ridge surrogate fitted on observed labels (baseline).

Surrogate: per-gene Bayesian linear regression (ridge with intercept) on the compact
21-dim relational feature tensor used by the headline model. Posterior mean,
posterior covariance and residual variance are computed in closed form and refit
after every revealed batch. All randomness is derived deterministically from
``(cell_line, blind_seed)``.

Cell lines: ``K562`` and ``RPE1`` parameterize distinct synthetic screens (different
response gain, sensitivity, noise dispersion, library size, baseline expression and
generative seed). These are synthetic cell-line-context oracles, NOT real K562/RPE1
measurements; the swap exercises the live unseen-input workflow honestly.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

from .config import PipelineConfig, gene_symbol, perturbation_id_for
from .features import build_features, headline_inputs_for_targets, headline_pair_features
from .fixture import compute_go_overlap_matrix
from .metrics import pearson, retrieval_ranks, top_k_indices
from .network import build_network, clustering_coefficient, symmetric_normalized_adjacency

# ---------------------------------------------------------------------------
# Cell-line parameterizations (synthetic; see module docstring)
# ---------------------------------------------------------------------------
CELL_LINE_SPECS: dict[str, dict[str, float | int]] = {
    "K562": {
        "offset": 101,
        "response_gain": 1.00,
        "base_mean": -0.30,
        "base_sigma": 0.85,
        "dispersion": 0.18,
        "lib_mean": 6000.0,
        "n_cells": 16,
    },
    "RPE1": {
        "offset": 211,
        "response_gain": 0.86,
        "base_mean": -0.22,
        "base_sigma": 0.95,
        "dispersion": 0.22,
        "lib_mean": 5200.0,
        "n_cells": 14,
    },
}
CELL_LINES = tuple(CELL_LINE_SPECS.keys())
DEFAULT_BLIND_SEED = 2026
POLICIES = ("adaptive", "random", "linear")
POLICY_LABELS = {
    "adaptive": "Adaptive V-optimal (probe-variance reduction)",
    "random": "Uniform random acquisition",
    "linear": "Ridge-linear greedy expected effect",
}
Z90 = 1.6448536269514722


@dataclass(frozen=True)
class OracleSpec:
    n_genes: int = 288
    n_perturbations: int = 256
    n_communities: int = 10
    n_probe: int = 32
    n_init: int = 24
    n_control_cells: int = 96
    rounds: int = 10
    batch_size: int = 20
    alpha: float = 3.0
    top_k_primary: int = 100
    n_boot: int = 1000

    def validate(self) -> None:
        hidden = self.n_perturbations - self.n_probe - self.n_init
        if hidden < self.rounds * self.batch_size:
            raise ValueError(
                f"candidate pool {hidden} smaller than rounds*batch_size "
                f"{self.rounds * self.batch_size}"
            )
        if self.n_perturbations > self.n_genes:
            raise ValueError("n_perturbations cannot exceed n_genes")


@dataclass
class OracleDataset:
    cell_line: str
    blind_seed: int
    spec: OracleSpec
    gene_symbols: list[str]
    target_symbols: list[str]
    perturb_ids: list[str]
    target_gene_ids: np.ndarray  # (n_pert,) responder column index of the target
    X: np.ndarray  # (n_pert, n_genes, D) standardized compact features
    delta: np.ndarray  # (n_pert, n_genes) observed standardized deltas from counts
    probe_idx: np.ndarray
    init_idx: np.ndarray
    cand_idx: np.ndarray
    meta: dict[str, Any]


def _derive_seed(*parts: Any) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31 - 1)


def _oracle_truth(
    network: Any,
    target_genes: list[int],
    base_log_mean: np.ndarray,
    rng: np.random.Generator,
    n_communities: int,
    response_gain: float,
) -> np.ndarray:
    """Oracle log-scale truth deltas (n_perturbations, n_genes).

    The relational response is dominated by network diffusion (S, S^2, S^3, saturating
    tanh(S)), GO biological-process overlap, shared community and a target-centrality
    shift, plus a smaller pathway-sign interaction and mild perturbation-level
    amplitude variation. This keeps the response learnable from the compact relational
    features while retaining realistic unmodeled structure and cell-level noise.
    """
    adj = network.adjacency
    n_genes = adj.shape[0]
    s = symmetric_normalized_adjacency(adj)
    s2 = s @ s
    s3 = s2 @ s
    go_bp = compute_go_overlap_matrix(network.go_bp)
    comm = network.community.astype(np.int64)

    gene_sens = rng.lognormal(mean=0.0, sigma=0.22, size=n_genes)
    pathway_sign = np.where(rng.random((n_communities, n_communities)) < 0.28, -1.0, 1.0)
    np.fill_diagonal(pathway_sign, np.where(rng.random(n_communities) < 0.2, -1.0, 1.0))
    degree = (adj > 0).sum(axis=1).astype(np.float64)
    degree_norm = degree / max(n_genes - 1, 1)
    cm = (base_log_mean - base_log_mean.mean()) / max(float(base_log_mean.std()), 1e-6)
    same_comm = (comm[:, None] == comm[None, :]).astype(np.float64)
    amp = rng.lognormal(mean=0.0, sigma=0.10, size=len(target_genes))

    out = np.zeros((len(target_genes), n_genes), dtype=np.float64)
    for row, t in enumerate(target_genes):
        c_t = int(comm[t])
        linear = 0.55 * s[t] + 0.30 * s2[t] + 0.15 * s3[t]
        satur = 0.70 * np.tanh(2.2 * s[t])
        go_boost = 0.30 * go_bp[t]
        path = 0.24 * pathway_sign[c_t, comm] * np.tanh(2.2 * s[t])
        comm_bonus = 0.18 * same_comm[t]
        t_shift = 0.34 * degree_norm[t] + 0.20 * cm[t] + 0.12 * float(degree_norm[t] * cm[t])
        delta = gene_sens * (linear + satur + go_boost + path + comm_bonus + 0.32 * t_shift)
        delta = np.tanh(0.85 * delta)
        delta[t] = -(1.55 + 0.20 * amp[row])
        out[row] = delta * 0.45 * float(response_gain) * amp[row]
    return out


def _sample_counts(
    rng: np.random.Generator,
    log_mean: np.ndarray,
    n_cells: int,
    dispersion: float,
    mean_lib: float,
) -> np.ndarray:
    """Gamma-Poisson raw counts for one condition; mirrors the screen generative model."""
    p = np.exp(log_mean - log_mean.max())
    p = p / p.sum()
    lib = rng.lognormal(mean=np.log(mean_lib), sigma=0.22, size=(n_cells, 1))
    gamma = rng.gamma(shape=1.0 / dispersion, scale=dispersion, size=(n_cells, log_mean.shape[0]))
    return rng.poisson(lib * p[None, :] * gamma).astype(np.float32)


def _log_normalize(counts: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    x = counts.astype(np.float64)
    rs = x.sum(axis=1, keepdims=True)
    rs = np.where(rs <= 0, 1.0, rs)
    return np.log1p(x / rs * target_sum)


def build_oracle_dataset(
    cell_line: str = "K562",
    blind_seed: int = DEFAULT_BLIND_SEED,
    spec: OracleSpec | None = None,
) -> OracleDataset:
    """Deterministically build the blind synthetic screen for (cell_line, blind_seed)."""
    spec = spec or OracleSpec()
    spec.validate()
    cell_line = str(cell_line)
    if cell_line not in CELL_LINE_SPECS:
        raise ValueError(f"unknown cell_line {cell_line!r}; expected one of {CELL_LINES}")
    cl = CELL_LINE_SPECS[cell_line]
    blind_seed = int(blind_seed)

    gen_seed = _derive_seed("virtualcell-oracle:v1", cell_line, blind_seed)
    rng = np.random.default_rng(gen_seed)
    net_seed = _derive_seed("virtualcell-oracle-net:v1", cell_line, blind_seed)
    network = build_network(spec.n_genes, spec.n_communities, net_seed)

    target_genes = sorted(int(g) for g in rng.permutation(spec.n_genes)[: spec.n_perturbations])
    base_log_mean = rng.normal(float(cl["base_mean"]), float(cl["base_sigma"]), spec.n_genes)
    truth = _oracle_truth(
        network,
        target_genes,
        base_log_mean,
        rng,
        spec.n_communities,
        float(cl["response_gain"]),
    )
    control_counts = _sample_counts(
        rng, base_log_mean, spec.n_control_cells, float(cl["dispersion"]), float(cl["lib_mean"])
    )
    n_cells = int(cl["n_cells"])
    pert_counts = np.empty((len(target_genes), n_cells, spec.n_genes), dtype=np.float32)
    for row in range(len(target_genes)):
        pert_counts[row] = _sample_counts(
            rng, base_log_mean + truth[row], n_cells, float(cl["dispersion"]), float(cl["lib_mean"])
        )

    x_control = _log_normalize(control_counts)
    control_mean = x_control.mean(axis=0)
    control_sd = x_control.std(axis=0, ddof=1)
    sd_safe = np.maximum(control_sd, 1e-6)
    delta = np.zeros((len(target_genes), spec.n_genes), dtype=np.float64)
    for row in range(len(target_genes)):
        pb = _log_normalize(pert_counts[row]).mean(axis=0)
        delta[row] = (pb - control_mean) / sd_safe

    # ---- gene metadata tables for the shared feature builder ----
    symbols = [gene_symbol(g) for g in range(spec.n_genes)]
    clustering = clustering_coefficient(network.adjacency)
    genes = pd.DataFrame(
        {
            "gene_id": np.arange(spec.n_genes, dtype=np.int32),
            "symbol": symbols,
            "community": network.community.astype(np.int16),
            "is_target_candidate": np.isin(np.arange(spec.n_genes), target_genes),
            "control_mean": control_mean.astype(np.float32),
            "control_sd": control_sd.astype(np.float32),
            "clustering": clustering.astype(np.float32),
        }
    )
    annotations = pd.DataFrame(
        {
            "gene_id": np.arange(spec.n_genes, dtype=np.int32),
            "go_cc": pd.Series(network.go_cc, dtype=object),
            "go_bp": pd.Series(network.go_bp, dtype=object),
        }
    )
    bundle = build_features(genes, annotations, network.edges, n_communities=spec.n_communities)
    hp = headline_pair_features(bundle)
    x_all = headline_inputs_for_targets(bundle, hp, np.arange(spec.n_genes, dtype=int))
    pert_inputs = x_all[target_genes].astype(np.float32)  # (n_pert, G, D)

    # ---- deterministic split ----
    split_rng = np.random.default_rng(
        _derive_seed("virtualcell-oracle-split:v1", cell_line, blind_seed)
    )
    perm = split_rng.permutation(spec.n_perturbations)
    probe_idx = np.sort(perm[: spec.n_probe])
    init_idx = np.sort(perm[spec.n_probe : spec.n_probe + spec.n_init])
    cand_idx = np.sort(perm[spec.n_probe + spec.n_init :])

    # Feature standardization uses ONLY hidden/observed features (never probe labels;
    # neither labels are used here, but excluding probe keeps the protocol strict).
    avail = np.concatenate([init_idx, cand_idx])
    f_mu = pert_inputs[avail].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    f_sd = pert_inputs[avail].std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    f_sd = np.where(f_sd < 1e-6, 1.0, f_sd).astype(np.float32)
    x_std = ((pert_inputs - f_mu) / f_sd).astype(np.float32)

    pert_ids = [perturbation_id_for(gene_symbol(int(t))) for t in target_genes]
    target_symbols = [gene_symbol(int(t)) for t in target_genes]
    meta = {
        "cell_line": cell_line,
        "blind_seed": blind_seed,
        "synthetic": True,
        "note": "Synthetic cell-line-context oracle; not real K562/RPE1 measurements.",
        "cell_line_parameters": {k: cl[k] for k in ("response_gain", "base_mean", "base_sigma", "dispersion", "lib_mean", "n_cells")},
        "generative_seed": int(gen_seed),
        "network_seed": int(net_seed),
        "n_genes": spec.n_genes,
        "n_perturbations": spec.n_perturbations,
        "n_communities": spec.n_communities,
        "n_probe": int(len(probe_idx)),
        "n_init": int(len(init_idx)),
        "n_candidates": int(len(cand_idx)),
        "rounds": spec.rounds,
        "batch_size": spec.batch_size,
        "alpha": spec.alpha,
        "n_edges": int(len(network.edges)),
        "control_cells": int(spec.n_control_cells),
        "perturbation_cells": int(n_cells),
        "preprocessing": "normalize_total(1e4) -> log1p -> delta/control_sd(ddof=1) (matches pipeline)",
    }
    return OracleDataset(
        cell_line=cell_line,
        blind_seed=blind_seed,
        spec=spec,
        gene_symbols=symbols,
        target_symbols=target_symbols,
        perturb_ids=pert_ids,
        target_gene_ids=np.asarray(target_genes, dtype=np.int64),
        X=x_std,
        delta=delta,
        probe_idx=probe_idx,
        init_idx=init_idx,
        cand_idx=cand_idx,
        meta=meta,
    )


_DATASET_CACHE: "OrderedDict[tuple[Any, ...], OracleDataset]" = OrderedDict()
_DATASET_CACHE_MAX = 6


def get_oracle_dataset(
    cell_line: str = "K562",
    blind_seed: int = DEFAULT_BLIND_SEED,
    spec: OracleSpec | None = None,
    cache: bool = True,
) -> OracleDataset:
    spec = spec or OracleSpec()
    key = (
        str(cell_line),
        int(blind_seed),
        spec.n_genes,
        spec.n_perturbations,
        spec.n_communities,
        spec.n_probe,
        spec.n_init,
        spec.n_control_cells,
    )
    if cache and key in _DATASET_CACHE:
        _DATASET_CACHE.move_to_end(key)
        return _DATASET_CACHE[key]
    od = build_oracle_dataset(cell_line, blind_seed, spec)
    if cache:
        _DATASET_CACHE[key] = od
        _DATASET_CACHE.move_to_end(key)
        while len(_DATASET_CACHE) > _DATASET_CACHE_MAX:
            _DATASET_CACHE.popitem(last=False)
    return od


# ---------------------------------------------------------------------------
# Surrogate: per-gene Bayesian ridge with intercept
# ---------------------------------------------------------------------------
class PosteriorRidge:
    """Closed-form per-gene ridge regression with posterior covariance.

    y_{t,g} = [x_{t,g}, 1] w_g + eps,  w_g ~ N(0, alpha^-1 I) on feature coeffs,
    flat prior on the intercept. Returns posterior mean, posterior covariance
    A_g^{-1}, and residual variance sigma_g^2 (dof-corrected).
    """

    def __init__(self, alpha: float = 3.0):
        self.alpha = float(alpha)
        self.W: np.ndarray | None = None  # (G, D2)
        self.A_inv: np.ndarray | None = None  # (G, D2, D2)
        self.sigma2: np.ndarray | None = None  # (G,)

    def fit(self, X_aug: np.ndarray, Y: np.ndarray) -> "PosteriorRidge":
        # X_aug: (T, G, D2), Y: (T, G)
        t, g, d2 = X_aug.shape
        xg = np.ascontiguousarray(X_aug.transpose(1, 0, 2).astype(np.float64))  # (G, T, D2)
        yg = np.ascontiguousarray(Y.T.astype(np.float64))  # (G, T)
        reg = np.full(d2, self.alpha, dtype=np.float64)
        reg[-1] = 1e-6  # intercept: effectively unpenalized
        xtx_raw = np.matmul(xg.transpose(0, 2, 1), xg)  # (G, D2, D2)
        a = xtx_raw + reg[None, :, None] * np.eye(d2)[None, :, :]
        a_inv = np.linalg.inv(a)
        xty = np.einsum("gtd,gt->gd", xg, yg, optimize=True)  # (G, D2)
        w = np.einsum("gde,ge->gd", a_inv, xty, optimize=True)  # (G, D2)
        pred = np.einsum("gtd,gd->tg", xg, w, optimize=True)  # (T, G)
        resid = Y.astype(np.float64) - pred
        dof = np.einsum("gde,gde->g", a_inv, xtx_raw, optimize=True)
        denom = np.maximum(t - dof, 1.0)
        sigma2 = np.maximum((resid**2).sum(axis=0) / denom, 1e-6)
        self.W = w.astype(np.float32)
        self.A_inv = a_inv.astype(np.float32)
        self.sigma2 = sigma2.astype(np.float32)
        return self

    def predict(self, X_aug: np.ndarray) -> dict[str, np.ndarray]:
        assert self.W is not None and self.A_inv is not None and self.sigma2 is not None
        # X_aug: (B, G, D2)
        x = X_aug.astype(np.float32)
        mean = np.einsum("bgd,gd->bg", x, self.W, optimize=True)
        xg = x.transpose(1, 0, 2)  # (G, B, D2)
        tmp = np.matmul(xg, self.A_inv)  # (G, B, D2)
        quad = np.einsum("gbd,gbd->gb", tmp, xg, optimize=True).T  # (B, G)
        quad = np.maximum(quad, 0.0)
        var_epi = quad * self.sigma2[None, :]
        var_total = var_epi + self.sigma2[None, :]
        return {
            "mean": mean.astype(np.float64),
            "var_epistemic": var_epi.astype(np.float64),
            "var_total": var_total.astype(np.float64),
            "sd_epistemic": np.sqrt(var_epi).astype(np.float64),
            "sd_total": np.sqrt(var_total).astype(np.float64),
        }


# ---------------------------------------------------------------------------
# Acquisition policies
# ---------------------------------------------------------------------------
def _select_adaptive(
    surrogate: PosteriorRidge,
    X_aug: np.ndarray,
    cand_idx: np.ndarray,
    probe_idx: np.ndarray,
    k: int,
    probe_pred_mean: np.ndarray | None = None,
) -> list[int]:
    """Greedy transductive V-optimal batch selection (feature geometry only).

    Score of candidate c = sum over probe perturbations i and genes g of
    ``w_g * (x_i,g^T A_g^{-1} x_c,g)^2 / (1 + x_c,g^T A_g^{-1} x_c,g)``, which is the
    reduction in probe posterior predictive variance if c were added. Gene weights
    are ``sigma2_g * (0.2 + predicted_probe_response_energy_g / mean_energy)`` so the
    design focuses on responsive genes while retaining residual-variance weighting.
    """
    assert surrogate.A_inv is not None and surrogate.sigma2 is not None
    A = surrogate.A_inv.astype(np.float32, copy=True)  # (G, D2, D2)
    sig2 = surrogate.sigma2.astype(np.float32)  # (G,)
    if probe_pred_mean is not None:
        energy = (
            (np.asarray(probe_pred_mean, dtype=np.float64) ** 2)
            .mean(axis=0)
            .astype(np.float32)
        )
        wg = sig2 * (0.2 + energy / (float(energy.mean()) + 1e-9))
    else:
        wg = sig2
    wg = np.ascontiguousarray(wg, dtype=np.float32)
    xp = np.ascontiguousarray(X_aug[probe_idx].transpose(1, 0, 2).astype(np.float32))  # (G, P, D2)
    xp_t = np.ascontiguousarray(xp.transpose(0, 2, 1))  # (G, D2, P)
    cand_list = [int(c) for c in cand_idx]
    xc = np.ascontiguousarray(X_aug[cand_idx].transpose(1, 0, 2).astype(np.float32))  # (G, C, D2)
    picked: list[int] = []
    for _ in range(min(k, len(cand_list))):
        tmp = np.matmul(xc, A)  # (G, C, D2)
        v = np.einsum("gcd,gcd->gc", xc, tmp, optimize=True)  # (G, C)
        u = np.matmul(tmp, xp_t)  # (G, C, P)
        w = wg[:, None] / (1.0 + v)  # (G, C)
        score = np.einsum("gcp,gc->c", u * u, w, optimize=True)  # (C,)
        best = int(np.argmax(score))
        picked.append(cand_list[best])
        t = np.ascontiguousarray(tmp[:, best, :])  # (G, D2)
        vb = v[:, best]  # (G,)
        A -= np.einsum("gd,ge->gde", t, t, optimize=True) / (1.0 + vb)[:, None, None]
        del cand_list[best]
        xc = np.delete(xc, best, axis=1)
    return picked


def _select_linear(
    surrogate: PosteriorRidge, X_aug: np.ndarray, cand_idx: np.ndarray, k: int
) -> list[int]:
    """Ridge-linear greedy expected effect: top predicted response norms."""
    pred = surrogate.predict(X_aug[cand_idx])["mean"]
    effect = np.sqrt((pred**2).sum(axis=1))
    order = np.argsort(-effect, kind="stable")[: min(k, len(cand_idx))]
    return [int(cand_idx[i]) for i in order]


def _select_random(cand_idx: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
    k = min(k, len(cand_idx))
    pos = rng.choice(len(cand_idx), size=k, replace=False)
    return [int(cand_idx[i]) for i in pos]


# ---------------------------------------------------------------------------
# Metrics & statistics helpers
# ---------------------------------------------------------------------------
def _curve_ci(arr: np.ndarray, n_boot: int, seed: int) -> dict[str, list[float]]:
    """CI over seeds for a curve array (S, R); widens to include the mean."""
    a = np.asarray(arr, dtype=np.float64)
    s = a.shape[0]
    mean = a.mean(axis=0)
    if s <= 1:
        return {"mean": mean.tolist(), "ci_low": mean.tolist(), "ci_high": mean.tolist()}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, s, size=(n_boot, s))
    boots = a[idx].mean(axis=1)
    lo = np.minimum(np.quantile(boots, 0.025, axis=0), mean)
    hi = np.maximum(np.quantile(boots, 0.975, axis=0), mean)
    return {"mean": mean.tolist(), "ci_low": lo.tolist(), "ci_high": hi.tolist()}


def _scalar_ci(arr: np.ndarray, n_boot: int, seed: int) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    res = _curve_ci(a[:, None], n_boot, seed)
    return {
        "mean": float(res["mean"][0]),
        "ci_low": float(res["ci_low"][0]),
        "ci_high": float(res["ci_high"][0]),
    }


def _paired_ci(diff: np.ndarray, n_boot: int, seed: int) -> dict[str, float]:
    return _scalar_ci(diff, n_boot, seed)


def _corr_with_ci(
    x: np.ndarray, y: np.ndarray, n_boot: int, seed: int
) -> dict[str, Any]:
    """Pearson & Spearman correlation with bootstrap CI over paired observations."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = x.size
    out: dict[str, Any] = {"n": int(n)}
    if n < 3 or x.std() < 1e-12 or y.std() < 1e-12:
        out.update(
            {
                "pearson": 0.0,
                "pearson_ci_low": 0.0,
                "pearson_ci_high": 0.0,
                "spearman": 0.0,
                "spearman_ci_low": 0.0,
                "spearman_ci_high": 0.0,
                "pearson_p": 1.0,
                "spearman_p": 1.0,
            }
        )
        return out
    rp = float(pearsonr(x, y).statistic)
    rs = float(spearmanr(x, y).statistic)
    out["pearson"] = rp
    out["spearman"] = rs
    out["pearson_p"] = float(pearsonr(x, y).pvalue)
    out["spearman_p"] = float(spearmanr(x, y).pvalue)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    pb = np.empty(n_boot, dtype=np.float64)
    sb = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        xs, ys = x[idx[b]], y[idx[b]]
        pb[b] = pearson(xs, ys)
        sb[b] = pearson(rankdata(xs), rankdata(ys))
    out["pearson_ci_low"] = float(min(np.quantile(pb, 0.025), rp))
    out["pearson_ci_high"] = float(max(np.quantile(pb, 0.975), rp))
    out["spearman_ci_low"] = float(min(np.quantile(sb, 0.025), rs))
    out["spearman_ci_high"] = float(max(np.quantile(sb, 0.975), rs))
    return out


def _probe_eval(
    pred: dict[str, np.ndarray],
    obs: np.ndarray,
    target_cols: np.ndarray,
    top_k: int,
    z90: float = Z90,
) -> dict[str, Any]:
    """Per-probe evaluation metrics + uncertainty calibration slices."""
    p = obs.shape[0]
    k = min(top_k, obs.shape[1])
    mean = pred["mean"]
    sd_epi = pred["sd_epistemic"]
    sd_tot = pred["sd_total"]
    p100 = np.zeros(p)
    mae = np.zeros(p)
    rmse = np.zeros(p)
    dirc = np.zeros(p)
    cov_tot = np.zeros(p)
    cov_epi = np.zeros(p)
    for i in range(p):
        idx = top_k_indices(obs[i], k)
        p100[i] = pearson(mean[i, idx], obs[i, idx])
        diff = mean[i] - obs[i]
        mae[i] = float(np.abs(diff).mean())
        rmse[i] = float(np.sqrt(np.mean(diff**2)))
        dirc[i] = float((np.sign(mean[i, idx]) == np.sign(obs[i, idx])).mean())
        cov_tot[i] = float((np.abs(diff) <= z90 * sd_tot[i]).mean())
        cov_epi[i] = float((np.abs(diff) <= z90 * sd_epi[i]).mean())
    ranks = retrieval_ranks(mean, obs)
    t_idx = np.arange(p)
    target_pred = mean[t_idx, target_cols]
    target_obs = obs[t_idx, target_cols]
    target_check = pearson(target_pred, target_obs)
    # per-probe aggregate posterior SD (RMS over genes)
    unc_epi = np.sqrt(np.mean(sd_epi**2, axis=1))
    unc_tot = np.sqrt(np.mean(sd_tot**2, axis=1))
    return {
        "pearson_top100_mean": float(p100.mean()),
        "mae_mean": float(mae.mean()),
        "rmse_mean": float(rmse.mean()),
        "direction_concordance_mean": float(dirc.mean()),
        "recall_at_1": float((ranks == 1).mean()),
        "target_check": float(target_check),
        "coverage_90_total": float(cov_tot.mean()),
        "coverage_90_epistemic": float(cov_epi.mean()),
        "unc_epistemic_per_probe": unc_epi.tolist(),
        "unc_total_per_probe": unc_tot.tolist(),
        "rmse_per_probe": rmse.tolist(),
        "pearson_top100_per_probe": p100.tolist(),
    }


# ---------------------------------------------------------------------------
# 10-round loop
# ---------------------------------------------------------------------------
_ROUND_METRICS = (
    "pearson_top100",
    "mae",
    "rmse",
    "direction_concordance",
    "recall_at_1",
    "target_check",
)


def run_blind_oracle(
    cell_line: str = "K562",
    blind_seed: int = DEFAULT_BLIND_SEED,
    n_seeds: int = 1,
    spec: OracleSpec | None = None,
    batch_size: int | None = None,
    rounds: int | None = None,
    alpha: float | None = None,
    cache: bool = True,
) -> dict[str, Any]:
    """Run the full 10-round loop for adaptive / random / linear policies.

    ``blind_seed`` defines replicate 0 exactly; replicate k>0 uses
    ``blind_seed + 7919*k`` so every replicate is a fresh oracle split.
    """
    t0 = time.perf_counter()
    spec = spec or OracleSpec()
    if batch_size is not None:
        spec = replace(spec, batch_size=int(batch_size))
    if rounds is not None:
        spec = replace(spec, rounds=int(rounds))
    if alpha is not None:
        spec = replace(spec, alpha=float(alpha))
    spec.validate()
    cell_line = str(cell_line)
    if cell_line not in CELL_LINE_SPECS:
        raise ValueError(f"unknown cell_line {cell_line!r}; expected one of {CELL_LINES}")
    n_seeds = max(1, int(n_seeds))
    blind_seed = int(blind_seed)
    seed_list = [int(blind_seed + 7919 * k) for k in range(n_seeds)]
    R = spec.rounds
    B = spec.batch_size

    curves: dict[str, dict[str, np.ndarray]] = {
        pol: {m: np.zeros((n_seeds, R + 1), dtype=np.float64) for m in _ROUND_METRICS}
        for pol in POLICIES
    }
    alc_pearson: dict[str, np.ndarray] = {pol: np.zeros(n_seeds) for pol in POLICIES}
    alc_mae: dict[str, np.ndarray] = {pol: np.zeros(n_seeds) for pol in POLICIES}
    # uncertainty calibration records per seed/policy at final round
    unc_records: dict[str, dict[str, list[np.ndarray]]] = {
        pol: {"unc_epi": [], "unc_tot": [], "rmse": [], "p100": []} for pol in POLICIES
    }
    unc_by_round: dict[str, np.ndarray] = {
        pol: np.zeros((n_seeds, R + 1), dtype=np.float64) for pol in POLICIES
    }
    unc_by_round_spearman: dict[str, np.ndarray] = {
        pol: np.zeros((n_seeds, R + 1), dtype=np.float64) for pol in POLICIES
    }
    coverage_by_round: dict[str, np.ndarray] = {
        pol: np.zeros((n_seeds, R + 1), dtype=np.float64) for pol in POLICIES
    }
    picked_counts: dict[str, np.ndarray] = {
        pol: np.zeros((n_seeds, R), dtype=np.int64) for pol in POLICIES
    }

    for si in range(n_seeds):
        seed_k = seed_list[si]
        od = get_oracle_dataset(cell_line, seed_k, spec, cache=cache)
        n_pert, n_genes, d = od.X.shape
        x_aug = np.concatenate(
            [od.X, np.ones((n_pert, n_genes, 1), dtype=np.float32)], axis=-1
        )
        probe_idx = od.probe_idx
        probe_obs = od.delta[probe_idx]
        probe_targets = od.target_gene_ids[probe_idx]

        for pol in POLICIES:
            rng_pol = np.random.default_rng(
                _derive_seed("virtualcell-oracle-policy:v1", pol, cell_line, seed_k)
            )
            observed = [int(i) for i in od.init_idx]
            cand = np.asarray(od.cand_idx, dtype=np.int64)
            for r in range(R + 1):
                surrogate = PosteriorRidge(alpha=spec.alpha).fit(
                    x_aug[observed], od.delta[observed]
                )
                pred = surrogate.predict(x_aug[probe_idx])
                ev = _probe_eval(pred, probe_obs, probe_targets, spec.top_k_primary)
                curves[pol]["pearson_top100"][si, r] = ev["pearson_top100_mean"]
                curves[pol]["mae"][si, r] = ev["mae_mean"]
                curves[pol]["rmse"][si, r] = ev["rmse_mean"]
                curves[pol]["direction_concordance"][si, r] = ev["direction_concordance_mean"]
                curves[pol]["recall_at_1"][si, r] = ev["recall_at_1"]
                curves[pol]["target_check"][si, r] = ev["target_check"]
                coverage_by_round[pol][si, r] = ev["coverage_90_total"]

                unc_epi = np.asarray(ev["unc_epistemic_per_probe"])
                rmse_p = np.asarray(ev["rmse_per_probe"])
                p100_p = np.asarray(ev["pearson_top100_per_probe"])
                if unc_epi.std() > 1e-12 and rmse_p.std() > 1e-12:
                    unc_by_round[pol][si, r] = float(pearsonr(unc_epi, rmse_p).statistic)
                    unc_by_round_spearman[pol][si, r] = float(
                        spearmanr(unc_epi, rmse_p).statistic
                    )
                if r == R:
                    unc_records[pol]["unc_epi"].append(unc_epi)
                    unc_records[pol]["unc_tot"].append(np.asarray(ev["unc_total_per_probe"]))
                    unc_records[pol]["rmse"].append(rmse_p)
                    unc_records[pol]["p100"].append(p100_p)

                if r == R:
                    break
                k = min(B, len(cand))
                if k == 0:
                    picked: list[int] = []
                elif pol == "adaptive":
                    picked = _select_adaptive(
                        surrogate, x_aug, cand, probe_idx, k, probe_pred_mean=pred["mean"]
                    )
                elif pol == "random":
                    picked = _select_random(cand, k, rng_pol)
                else:
                    picked = _select_linear(surrogate, x_aug, cand, k)
                picked_counts[pol][si, r] = len(picked)
                picked_set = set(picked)
                observed = observed + picked
                cand = np.asarray([int(c) for c in cand if int(c) not in picked_set], dtype=np.int64)

            # ALC-AUC over rounds 1..R (normalized area = mean height over rounds 1..R)
            alc_pearson[pol][si] = float(curves[pol]["pearson_top100"][si, 1:].mean())
            alc_mae[pol][si] = float(curves[pol]["mae"][si, 1:].mean())

    # ---- aggregate curves across seeds ----
    policy_entries: dict[str, dict[str, Any]] = {}
    for pi, pol in enumerate(POLICIES):
        entry: dict[str, Any] = {
            "policy": pol,
            "label": POLICY_LABELS[pol],
            "rounds": list(range(R + 1)),
            "budget": [int(r * B) for r in range(R + 1)],
            "n_seeds": n_seeds,
        }
        for mi, m in enumerate(_ROUND_METRICS):
            entry[m] = _curve_ci(curves[pol][m], spec.n_boot, 1000 + 37 * pi + mi)
        entry["alc_auc_pearson_top100"] = _scalar_ci(
            alc_pearson[pol], spec.n_boot, 2000 + pi
        )
        entry["alc_auc_mae"] = _scalar_ci(alc_mae[pol], spec.n_boot, 2100 + pi)
        entry["uncertainty_error_pearson_by_round"] = _curve_ci(
            unc_by_round[pol], spec.n_boot, 2200 + pi
        )
        entry["uncertainty_error_spearman_by_round"] = _curve_ci(
            unc_by_round_spearman[pol], spec.n_boot, 2300 + pi
        )
        entry["coverage_90_total_by_round"] = _curve_ci(
            coverage_by_round[pol], spec.n_boot, 2400 + pi
        )
        entry["picked_per_round"] = picked_counts[pol].tolist()
        # final-round uncertainty vs OOD error correlation across probes (pooled + per seed)
        unc_pool = np.concatenate(unc_records[pol]["unc_epi"])
        err_pool = np.concatenate(unc_records[pol]["rmse"])
        p100_pool = np.concatenate(unc_records[pol]["p100"])
        corr_final = _corr_with_ci(unc_pool, err_pool, spec.n_boot, 2500 + pi)
        corr_final["per_seed_pearson"] = []
        corr_final["per_seed_spearman"] = []
        for si in range(n_seeds):
            u = unc_records[pol]["unc_epi"][si]
            e = unc_records[pol]["rmse"][si]
            c = _corr_with_ci(u, e, min(400, spec.n_boot), 2600 + 17 * pi + si)
            corr_final["per_seed_pearson"].append(c["pearson"])
            corr_final["per_seed_spearman"].append(c["spearman"])
        # alternative: uncertainty vs top-100 Pearson error (1 - r) at final round
        corr_alt = _corr_with_ci(unc_pool, 1.0 - p100_pool, spec.n_boot, 2550 + pi)
        entry["uncertainty_final"] = {
            "primary": "spearman(per-probe RMS posterior SD, per-probe RMSE) at round " + str(R),
            "unc_vs_rmse": corr_final,
            "unc_vs_top100_error": {
                "pearson": corr_alt["pearson"],
                "spearman": corr_alt["spearman"],
                "spearman_ci_low": corr_alt["spearman_ci_low"],
                "spearman_ci_high": corr_alt["spearman_ci_high"],
                "spearman_p": corr_alt["spearman_p"],
            },
            "per_seed_final_unc": [u.tolist() for u in unc_records[pol]["unc_epi"]],
            "per_seed_final_rmse": [e.tolist() for e in unc_records[pol]["rmse"]],
        }
        policy_entries[pol] = entry

    # ---- paired comparisons (across seeds) ----
    comparisons: list[dict[str, Any]] = []
    for pi, (pol, base) in enumerate(
        (("adaptive", "random"), ("adaptive", "linear"), ("random", "linear"))
    ):
        diff_alc = alc_pearson[pol] - alc_pearson[base]
        ci = _paired_ci(diff_alc, spec.n_boot, 3000 + pi)
        comparisons.append(
            {
                "policy": pol,
                "baseline": base,
                "metric": "alc_auc_pearson_top100",
                "delta": ci["mean"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "improved": bool(ci["ci_low"] > 0 and ci["mean"] > 0),
                "strictly_greater": bool(ci["mean"] > 0),
                "per_seed_delta": diff_alc.tolist(),
            }
        )
        # per-round paired delta CI
        diff_curve = curves[pol]["pearson_top100"] - curves[base]["pearson_top100"]
        curve_res = _curve_ci(diff_curve, spec.n_boot, 3100 + pi)
        comparisons.append(
            {
                "policy": pol,
                "baseline": base,
                "metric": "pearson_top100_by_round",
                "rounds": list(range(R + 1)),
                "delta_mean": curve_res["mean"],
                "delta_ci_low": curve_res["ci_low"],
                "delta_ci_high": curve_res["ci_high"],
            }
        )

    adapt_alc = policy_entries["adaptive"]["alc_auc_pearson_top100"]
    rand_alc = policy_entries["random"]["alc_auc_pearson_top100"]
    lin_alc = policy_entries["linear"]["alc_auc_pearson_top100"]
    vr = next(
        c
        for c in comparisons
        if c["policy"] == "adaptive" and c["baseline"] == "random" and c["metric"] == "alc_auc_pearson_top100"
    )
    vl = next(
        c
        for c in comparisons
        if c["policy"] == "adaptive" and c["baseline"] == "linear" and c["metric"] == "alc_auc_pearson_top100"
    )
    adapt_curve = curves["adaptive"]["pearson_top100"].mean(axis=0)
    rand_curve = curves["random"]["pearson_top100"].mean(axis=0)
    round_wins = [
        int(r)
        for r in range(1, R + 1)
        if adapt_curve[r] > rand_curve[r] + 1e-12
    ]
    unc_primary = policy_entries["adaptive"]["uncertainty_final"]["unc_vs_rmse"]
    checks = {
        "alc_auc_strictly_beats_random": bool(vr["strictly_greater"]),
        "alc_auc_beats_random_ci95": bool(vr["ci_low"] > 0 and vr["delta"] > 0),
        "alc_auc_strictly_beats_linear": bool(vl["strictly_greater"]),
        "beats_random_rounds": round_wins,
        "uncertainty_tracks_error_positive": bool(unc_primary["spearman"] > 0),
        "uncertainty_tracks_error_ci95": bool(
            unc_primary["spearman_ci_low"] > 0 and unc_primary["spearman"] > 0
        ),
    }
    verdict = {
        "checks": checks,
        "stage2_pass": bool(checks["alc_auc_strictly_beats_random"] and checks["alc_auc_beats_random_ci95"]),
        "uncertainty_pass": bool(checks["uncertainty_tracks_error_ci95"]),
        "adaptive_alc": float(adapt_alc["mean"]),
        "random_alc": float(rand_alc["mean"]),
        "linear_alc": float(lin_alc["mean"]),
        "adaptive_minus_random": float(vr["delta"]),
        "adaptive_minus_random_ci": [float(vr["ci_low"]), float(vr["ci_high"])],
        "adaptive_minus_linear": float(vl["delta"]),
        "adaptive_minus_linear_ci": [float(vl["ci_low"]), float(vl["ci_high"])],
    }
    verdict["pass"] = bool(verdict["stage2_pass"] and verdict["uncertainty_pass"])

    runtime = time.perf_counter() - t0
    oracle_meta = get_oracle_dataset(cell_line, seed_list[0], spec, cache=cache).meta
    return {
        "oracle": {
            **oracle_meta,
            "blind_seeds": seed_list,
            "n_seeds": n_seeds,
            "protocol": (
                "probe perturbations are never acquired and score every round; "
                "init observed before round 1; each round proposes a batch from hidden "
                "candidates using only observed labels, then reveals the batch; "
                "ALC-AUC = mean of probe Pearson@top100 over rounds 1.."
                + str(R)
            ),
            "metric": f"mean per-probe Pearson correlation on top-{min(spec.top_k_primary, spec.n_genes)} |observed delta| genes",
        },
        "curves": policy_entries,
        "comparisons": comparisons,
        "verdict": verdict,
        "runtime_sec": round(runtime, 3),
    }

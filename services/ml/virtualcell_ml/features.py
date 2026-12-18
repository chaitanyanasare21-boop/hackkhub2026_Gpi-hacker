"""Target/responder pair features for unseen perturbations.

Unseen targets have no learned per-target embedding. A target t is represented by:
  - target-level descriptors (network degree, clustering, community one-hot,
    control expression mean/SD) -> F_t dims
  - responder-level relational features for every gene j: direct STRING edge,
    1/2/3-step normalized diffusion S, S^2, S^3, shortest-path bucket,
    same-community flag, GO CC/BP Jaccard overlap, normalized expression, self flag

The model input for (t, j) is concat(pair_features[t, j], target_features[t]).
Everything here is deterministic given the dataset tables.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .fixture import all_pairs_shortest_path, compute_go_overlap_matrix
from .network import NetworkMetadata, symmetric_normalized_adjacency


@dataclass
class FeatureSpec:
    n_pair: int
    n_target: int
    n_genes: int
    n_communities: int
    pair_names: list[str]
    target_names: list[str]

    @property
    def input_dim(self) -> int:
        return self.n_pair + self.n_target

    def to_dict(self) -> dict:
        return {
            "n_pair": self.n_pair,
            "n_target": self.n_target,
            "n_genes": self.n_genes,
            "n_communities": self.n_communities,
            "pair_names": self.pair_names,
            "target_names": self.target_names,
            "input_dim": self.input_dim,
        }


@dataclass
class FeatureBundle:
    spec: FeatureSpec
    pair_features: np.ndarray  # (N, N, Fp) float32 — [target, responder, :]
    target_features: np.ndarray  # (N, Ft) float32
    diffusion: np.ndarray  # (N, N) = S
    diffusion2: np.ndarray
    diffusion3: np.ndarray
    shortest_path: np.ndarray  # (N, N) float, inf when unreachable
    adjacency: np.ndarray  # (N, N) float64


def _network_from_tables(genes: pd.DataFrame, annotations: pd.DataFrame, edges: pd.DataFrame) -> NetworkMetadata:
    n = len(genes)
    adj = np.zeros((n, n), dtype=np.float64)
    src = edges["src"].to_numpy(dtype=int)
    dst = edges["dst"].to_numpy(dtype=int)
    w = edges["weight"].to_numpy(dtype=np.float64)
    adj[src, dst] = w
    adj[dst, src] = w
    g = genes.sort_values("gene_id")
    a = annotations.sort_values("gene_id")
    return NetworkMetadata(
        adjacency=adj,
        edges=edges,
        community=g["community"].to_numpy(),
        go_cc=[list(x) for x in a["go_cc"].tolist()],
        go_bp=[list(x) for x in a["go_bp"].tolist()],
        cc_terms=[],
        bp_terms=[],
    )


def build_features(
    genes: pd.DataFrame,
    annotations: pd.DataFrame,
    edges: pd.DataFrame,
    n_communities: int | None = None,
) -> FeatureBundle:
    genes = genes.sort_values("gene_id").reset_index(drop=True)
    annotations = annotations.sort_values("gene_id").reset_index(drop=True)
    n = len(genes)
    net = _network_from_tables(genes, annotations, edges)
    adj = net.adjacency
    if n_communities is None:
        n_communities = int(genes["community"].max()) + 1

    s = symmetric_normalized_adjacency(adj)
    s2 = s @ s
    s3 = s2 @ s
    dist = all_pairs_shortest_path(adj)
    finite = np.isfinite(dist)
    path_feature = np.zeros((n, n), dtype=np.float64)
    path_feature[finite] = 1.0 / (1.0 + dist[finite])

    go_cc_overlap = compute_go_overlap_matrix(net.go_cc)
    go_bp_overlap = compute_go_overlap_matrix(net.go_bp)

    community = genes["community"].to_numpy(dtype=int)
    same_community = (community[:, None] == community[None, :]).astype(np.float64)

    control_mean = genes["control_mean"].to_numpy(dtype=np.float64)
    control_sd = genes["control_sd"].to_numpy(dtype=np.float64)
    cm_std = max(float(control_mean.std()), 1e-6)
    sd_std = max(float(control_sd.std()), 1e-6)
    cm_norm = (control_mean - control_mean.mean()) / cm_std
    sd_norm = (control_sd - control_sd.mean()) / sd_std

    self_eye = np.eye(n, dtype=np.float64)
    expr_col = np.broadcast_to(cm_norm[None, :], (n, n))

    pair_stack = np.stack(
        [adj, s, s2, s3, path_feature, same_community, go_cc_overlap, go_bp_overlap, expr_col, self_eye],
        axis=-1,
    )
    pair_names = [
        "adjacency_weight",
        "diffusion_1",
        "diffusion_2",
        "diffusion_3",
        "shortest_path_bucket",
        "same_community",
        "go_cc_jaccard",
        "go_bp_jaccard",
        "responder_expression_norm",
        "self_indicator",
    ]
    pair_features = pair_stack.astype(np.float32)

    degree = (adj > 0).sum(axis=1).astype(np.float64)
    degree_norm = degree / max(n - 1, 1)
    log_degree = np.log1p(degree)
    log_degree = log_degree / max(float(log_degree.max()), 1e-6)
    clustering = genes["clustering"].to_numpy(dtype=np.float64)
    community_oh = np.zeros((n, n_communities), dtype=np.float64)
    community_oh[np.arange(n), np.clip(community, 0, n_communities - 1)] = 1.0

    target_cols = [degree_norm[:, None], log_degree[:, None], clustering[:, None], community_oh, cm_norm[:, None], sd_norm[:, None]]
    target_features = np.concatenate(target_cols, axis=1).astype(np.float32)
    target_names = ["degree_norm", "log_degree_norm", "clustering"] + [
        f"community_{c}" for c in range(n_communities)
    ] + ["control_mean_norm", "control_sd_norm"]

    spec = FeatureSpec(
        n_pair=pair_features.shape[-1],
        n_target=target_features.shape[1],
        n_genes=n,
        n_communities=int(n_communities),
        pair_names=pair_names,
        target_names=target_names,
    )
    return FeatureBundle(
        spec=spec,
        pair_features=pair_features,
        target_features=target_features,
        diffusion=s,
        diffusion2=s2,
        diffusion3=s3,
        shortest_path=dist,
        adjacency=adj,
    )


def feature_inputs_for_targets(bundle: FeatureBundle, target_gene_ids: np.ndarray | list[int]) -> np.ndarray:
    """Return input tensor (n_targets, N_genes, Fp + Ft) float32."""
    t = np.asarray(target_gene_ids, dtype=int)
    n = bundle.spec.n_genes
    ft = bundle.spec.n_target
    pair = bundle.pair_features[t]  # (B, N, Fp)
    tgt = np.broadcast_to(bundle.target_features[t][:, None, :], (len(t), n, ft))
    return np.concatenate([pair, tgt], axis=-1).astype(np.float32)


def similarity_signature(bundle: FeatureBundle) -> np.ndarray:
    """Per-gene network signature used by the kNN-transfer baseline and embeddings."""
    return np.concatenate([bundle.diffusion, bundle.diffusion2, bundle.diffusion3], axis=1)


HEADLINE_PAIR_CHANNELS = (
    "adjacency_weight",
    "diffusion_1",
    "diffusion_2",
    "diffusion_3",
    "tanh_diffusion_1",
    "go_bp_jaccard",
    "same_community",
    "self_indicator",
)


def headline_pair_features(bundle: FeatureBundle) -> np.ndarray:
    """Compact 8-channel pair tensor (N, N, 8) for the headline residual ensemble.

    Keeps the channels that carry systematic signal in the screen (linear diffusion,
    saturating pathway response, GO biological-process overlap, shared community and the
    self-knockdown indicator) while dropping noisy channels the model cannot learn
    reliably from perturbation-level labels.
    """
    pf = bundle.pair_features
    tanh_diffusion = np.tanh(2.2 * bundle.diffusion).astype(np.float32)
    cols = [
        pf[..., 0],  # adjacency_weight
        pf[..., 1],  # diffusion_1
        pf[..., 2],  # diffusion_2
        pf[..., 3],  # diffusion_3
        tanh_diffusion,
        pf[..., 7],  # go_bp_jaccard
        pf[..., 5],  # same_community
        pf[..., 9],  # self_indicator
    ]
    return np.stack(cols, axis=-1).astype(np.float32)


def headline_inputs_for_targets(
    bundle: FeatureBundle,
    headline_pair: np.ndarray,
    target_gene_ids: np.ndarray | list[int],
) -> np.ndarray:
    """Return headline model inputs (n_targets, N_genes, 8 + Ft) float32."""
    t = np.asarray(target_gene_ids, dtype=int)
    n = bundle.spec.n_genes
    ft = bundle.spec.n_target
    pair = headline_pair[t]
    tgt = np.broadcast_to(bundle.target_features[t][:, None, :], (len(t), n, ft))
    return np.concatenate([pair, tgt], axis=-1).astype(np.float32)


def structural_prior(
    mu: np.ndarray,
    c: float,
    control_sd: np.ndarray,
    target_gene_ids: np.ndarray | list[int],
) -> np.ndarray:
    """Perturbation-agnostic prior: training mean delta with a self-knockdown column.

    The target column equals ``c / control_sd[target]`` where ``c`` is the mean of
    ``observed_target_delta * control_sd[target]`` over training perturbations only. This
    converts back to the raw log-scale knockdown magnitude and is therefore shared across
    unseen targets without any per-target learned embedding.
    """
    t = np.asarray(target_gene_ids, dtype=int)
    mu = np.asarray(mu, dtype=np.float64)
    sd = np.maximum(np.asarray(control_sd, dtype=np.float64), 1e-6)
    prior = np.broadcast_to(mu[None, :], (len(t), mu.shape[0])).copy()
    if len(t):
        prior[np.arange(len(t)), t] = float(c) / sd[t]
    return prior

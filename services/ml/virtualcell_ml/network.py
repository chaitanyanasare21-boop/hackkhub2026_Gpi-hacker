"""Gene-metadata fixtures: STRING-like network, GO annotations, communities.

The network and annotations are synthetic (seeded) stand-ins for the versioned
real metadata sources (STRING download + GO GAF export). The data contract is
identical: symmetric weighted adjacency + term lists per gene.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CC_TERM_NAMES = [
    "nucleoplasm",
    "cytosol",
    "mitochondrial matrix",
    "endoplasmic reticulum lumen",
    "Golgi apparatus",
    "lysosome",
    "ribosome",
    "plasma membrane",
    "nuclear speck",
    "actin cytoskeleton",
    "proteasome complex",
    "spliceosomal complex",
]
BP_TERM_NAMES = [
    "RNA processing",
    "translation",
    "oxidative phosphorylation",
    "protein folding",
    "vesicle transport",
    "autophagy",
    "cell cycle checkpoint",
    "mRNA splicing",
    "ribosome biogenesis",
    "ER stress response",
    "glycolysis",
    "lipid metabolism",
    "DNA repair",
    "chromatin organization",
    "immune signaling",
    "apoptosis",
    "cell adhesion",
    "transmembrane transport",
    "proteolysis",
    "cytoskeleton organization",
    "stress granule assembly",
    "mitochondrial transport",
    "secretory pathway",
    "MAPK cascade",
]


@dataclass
class NetworkMetadata:
    adjacency: np.ndarray  # (N, N) symmetric non-negative weights, zero diagonal
    edges: pd.DataFrame  # columns: src, dst, weight (src < dst)
    community: np.ndarray  # (N,) int
    go_cc: list[list[str]]
    go_bp: list[list[str]]
    cc_terms: list[str]
    bp_terms: list[str]


def cc_terms() -> list[str]:
    return [f"GO:CC:{i:04d} {name}" for i, name in enumerate(CC_TERM_NAMES)]


def bp_terms() -> list[str]:
    return [f"GO:BP:{i:04d} {name}" for i, name in enumerate(BP_TERM_NAMES)]


def build_network(n_genes: int, n_communities: int, seed: int) -> NetworkMetadata:
    rng = np.random.default_rng(seed + 101)

    # --- communities: contiguous block assignment shuffled over gene ids ---
    base, rem = divmod(n_genes, n_communities)
    sizes = np.full(n_communities, base, dtype=np.int64)
    sizes[:rem] += 1
    rng.shuffle(sizes)
    community = np.repeat(np.arange(n_communities), sizes)
    community = community[rng.permutation(n_genes)].astype(np.int16)

    # --- weighted edges ---
    p_within, p_between = 0.15, 0.012
    adjacency = np.zeros((n_genes, n_genes), dtype=np.float64)
    rows: list[tuple[int, int, float]] = []
    for i in range(n_genes):
        for j in range(i + 1, n_genes):
            prob = p_within if community[i] == community[j] else p_between
            if rng.random() < prob:
                w = float(np.round(rng.uniform(0.35, 0.98), 4))
                adjacency[i, j] = adjacency[j, i] = w
                rows.append((i, j, w))

    # --- guarantee every gene has at least one within-community edge ---
    for i in range(n_genes):
        if adjacency[i].sum() == 0:
            peers = np.where((community == community[i]) & (np.arange(n_genes) != i))[0]
            if peers.size == 0:
                peers = np.where(np.arange(n_genes) != i)[0]
            j = int(peers[rng.integers(0, peers.size)])
            a, b = (i, j) if i < j else (j, i)
            w = float(np.round(rng.uniform(0.4, 0.9), 4))
            adjacency[a, b] = adjacency[b, a] = w
            rows.append((a, b, w))

    # --- guarantee cross-community connectivity (ring over community reps) ---
    reps = [int(np.where(community == c)[0][0]) for c in range(n_communities)]
    for idx in range(n_communities):
        a, b = reps[idx], reps[(idx + 1) % n_communities]
        if a == b or adjacency[a, b] > 0:
            continue
        x, y = (a, b) if a < b else (b, a)
        w = float(np.round(rng.uniform(0.3, 0.6), 4))
        adjacency[x, y] = adjacency[y, x] = w
        rows.append((x, y, w))

    rows.sort()
    edges = pd.DataFrame(rows, columns=["src", "dst", "weight"]).astype(
        {"src": "int32", "dst": "int32", "weight": "float32"}
    )

    # --- GO annotations: community-biased term pools ---
    cc = cc_terms()
    bp = bp_terms()
    n_cc, n_bp = len(cc), len(bp)
    cc_anchor = rng.integers(0, n_cc, size=n_communities)
    bp_anchor = rng.integers(0, n_bp, size=n_communities)
    go_cc: list[list[str]] = []
    go_bp: list[list[str]] = []
    for i in range(n_genes):
        c = int(community[i])
        g_cc = {cc[int(cc_anchor[c])]}
        if rng.random() < 0.65:
            g_cc.add(cc[int(rng.integers(0, n_cc))])
        g_bp = {bp[int(bp_anchor[c])]}
        for _ in range(int(rng.integers(1, 4))):
            g_bp.add(bp[int(rng.integers(0, n_bp))])
        go_cc.append(sorted(g_cc))
        go_bp.append(sorted(g_bp))

    return NetworkMetadata(
        adjacency=adjacency,
        edges=edges,
        community=community,
        go_cc=go_cc,
        go_bp=go_bp,
        cc_terms=cc,
        bp_terms=bp,
    )


def symmetric_normalized_adjacency(adjacency: np.ndarray) -> np.ndarray:
    """S = D^{-1/2} A D^{-1/2}; isolated nodes map to zero rows."""
    deg = adjacency.sum(axis=1)
    inv_sqrt = np.zeros_like(deg)
    nz = deg > 0
    inv_sqrt[nz] = 1.0 / np.sqrt(deg[nz])
    return adjacency * inv_sqrt[:, None] * inv_sqrt[None, :]


def clustering_coefficient(adjacency: np.ndarray) -> np.ndarray:
    b = (adjacency > 0).astype(np.float64)
    deg = b.sum(axis=1)
    triangles = np.einsum("ij,jk,ki->i", b, b, b)
    denom = deg * (deg - 1.0)
    out = np.zeros_like(deg)
    nz = denom > 0
    out[nz] = triangles[nz] / denom[nz]
    return out

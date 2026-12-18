"""Precomputed 3D gene layout: deterministic force-directed layout constrained to the cell volume.

Property test target: given the same dataset tables and seed, ``compute_layout`` and
``layout_bundle_bytes`` are byte-for-byte identical across runs.

Disclaimer carried in the layout header: positions encode similarity in the gene-network
layout, not true subcellular localization.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from .codec import pack_bundle

LAYOUT_DISCLAIMER = (
    "Schematic layout: gene positions encode similarity in the STRING gene-network "
    "two-dimensional layout projected into 3D, not true subcellular localization. "
    "Cell geometry (membrane, nucleus, organelles) is schematic and not to scale."
)


def _community_anchors(communities: np.ndarray, radius: float) -> np.ndarray:
    n_comm = int(communities.max()) + 1
    golden = np.pi * (3.0 - np.sqrt(5.0))
    anchors = np.zeros((n_comm, 3), dtype=np.float64)
    for c in range(n_comm):
        z = 1.0 - 2.0 * (c + 0.5) / n_comm
        r = np.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * c
        anchors[c] = radius * np.array([r * np.cos(theta), r * np.sin(theta), z])
    return anchors


def _project_into_shell(pos: np.ndarray, r_min: float, r_max: float, z_squash: float = 0.82) -> np.ndarray:
    """Radial projection: push points outside r_max back, and outside r_min outward."""
    p = pos.copy()
    p[:, 2] /= z_squash  # allow slightly oblate cell
    norms = np.linalg.norm(p, axis=1)
    radii = np.clip(norms, r_min, r_max)
    scale = np.where(norms > 1e-9, radii / np.maximum(norms, 1e-9), 1.0)
    p = p * scale[:, None]
    p[:, 2] *= z_squash
    # The oblate squash shrinks the z component, so re-apply the radial bounds in final
    # coordinates too; otherwise points near the poles can end up inside the nucleus or
    # outside the membrane.
    final_norms = np.linalg.norm(p, axis=1)
    final_radii = np.clip(final_norms, r_min, r_max)
    final_scale = np.where(final_norms > 1e-9, final_radii / np.maximum(final_norms, 1e-9), 1.0)
    return p * final_scale[:, None]


def compute_layout(
    adjacency: np.ndarray,
    community: np.ndarray,
    seed: int,
    n_clusters: int = 64,
    iters: int = 220,
    cell_radius: float = 0.78,
    nucleus_radius: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (positions (N,3) float32, cluster_ids (N,) int32, centroids (K,3) float32)."""
    n = adjacency.shape[0]
    rng = np.random.default_rng(int(seed) + 31337)
    r_max = 0.92 * cell_radius
    r_min = 1.12 * nucleus_radius
    anchors = _community_anchors(np.asarray(community, dtype=int), radius=0.55 * cell_radius)

    pos = anchors[np.asarray(community, dtype=int)] + rng.normal(0.0, 0.035, size=(n, 3))
    pos = _project_into_shell(pos, r_min, r_max)

    src, dst = np.where(np.triu(adjacency > 0, k=1))
    weights = adjacency[src, dst]
    k_ideal = 1.0 / np.sqrt(max(n, 2))
    temperature = 0.085
    max_step = 0.045
    comm_idx = np.asarray(community, dtype=int)

    for _ in range(int(iters)):
        # --- repulsion (exact O(N^2); fine for <= 2k genes, Barnes-Hut needed for 20k) ---
        diff = pos[:, None, :] - pos[None, :, :]  # (N, N, 3), diff[i,j] = p_i - p_j
        dist = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dist, 1.0)
        rep_mag = (k_ideal * k_ideal) / np.maximum(dist, 1e-3)
        np.fill_diagonal(rep_mag, 0.0)
        rep = (diff / np.maximum(dist, 1e-3)[:, :, None]) * rep_mag[:, :, None]
        disp = rep.sum(axis=1)

        # --- attraction along weighted network edges ---
        delta = pos[dst] - pos[src]  # (E, 3)
        d = np.maximum(np.linalg.norm(delta, axis=1), 1e-3)
        force_mag = (d * d / k_ideal) * weights
        force = (delta / d[:, None]) * force_mag[:, None]
        np.add.at(disp, src, force)
        np.add.at(disp, dst, -force)

        # --- gravity toward community anchor + weak center pull ---
        disp += 0.030 * (anchors[comm_idx] - pos)
        disp += -0.010 * pos

        step_len = np.linalg.norm(disp, axis=1, keepdims=True)
        step = disp / np.maximum(step_len, 1e-9) * np.minimum(step_len, max_step) * temperature * 12.0
        pos = _project_into_shell(pos + step, r_min, r_max)
        temperature *= 0.985

    pos = _project_into_shell(pos, r_min, r_max)

    k = min(int(n_clusters), n)
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=k, random_state=int(seed), n_init=10)
    labels = km.fit_predict(pos).astype(np.int32)
    centroids = km.cluster_centers_.astype(np.float32)
    return pos.astype(np.float32), labels, centroids


def layout_bundle_bytes(
    positions: np.ndarray,
    clusters: np.ndarray,
    centroids: np.ndarray,
    *,
    dataset_version: str,
    layout_version: str,
    gene_index_hash: str,
    code_commit: str,
    seed: int,
) -> bytes:
    """Serialize layout as the standard binary bundle (header + float32 payload)."""
    header: dict[str, Any] = {
        "header_version": 1,
        "provenance": {
            "dataset_version": dataset_version,
            "model_checkpoint_hash": "none",
            "code_commit": code_commit,
            "seed": int(seed),
            "calibration_status": None,
        },
        "dataset_version": dataset_version,
        "layout_version": layout_version,
        "n_genes": int(positions.shape[0]),
        "n_clusters": int(centroids.shape[0]),
        "gene_index_hash": gene_index_hash,
        "disclaimer": LAYOUT_DISCLAIMER,
        "vectors": [
            {
                "name": "positions",
                "label": "BASELINE",
                "dtype": "float32",
                "components": 3,
                "description": "gene network-layout positions (schematic, not subcellular localization)",
            },
            {
                "name": "clusters",
                "label": "BASELINE",
                "dtype": "float32",
                "components": 1,
                "description": "LOD cluster id per gene",
            },
            {
                "name": "cluster_centroids",
                "label": "BASELINE",
                "dtype": "float32",
                "components": 3,
                "description": "LOD cluster centroid positions",
            },
        ],
    }
    return pack_bundle(
        header,
        {
            "positions": positions.reshape(-1).astype(np.float32),
            "clusters": clusters.reshape(-1).astype(np.float32),
            "cluster_centroids": centroids.reshape(-1).astype(np.float32),
        },
    )


def layout_etag(bundle: bytes) -> str:
    return "vcell-layout-" + hashlib.sha256(bundle).hexdigest()[:16]


def write_layout_artifacts(
    dataset_dir: Any,
    positions: np.ndarray,
    clusters: np.ndarray,
    centroids: np.ndarray,
    **kwargs: Any,
) -> dict[str, Any]:
    from pathlib import Path

    dataset_dir = Path(dataset_dir)
    data = layout_bundle_bytes(positions, clusters, centroids, **kwargs)
    (dataset_dir / "layout.bin").write_bytes(data)
    header = json.loads(
        data[4 : 4 + int.from_bytes(data[:4], "little")].decode("utf-8")
    )
    info = {"etag": layout_etag(data), "layout_version": header["layout_version"], "bytes": len(data)}
    (dataset_dir / "layout.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info

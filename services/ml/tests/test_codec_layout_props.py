"""Property tests: binary codec round-trip and layout determinism."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from virtualcell_ml.codec import CodecError, pack_bundle, peek_header, unpack_bundle
from virtualcell_ml.layout import compute_layout
from virtualcell_ml.network import build_network


@settings(max_examples=40, deadline=None)
@given(
    n_genes=st.integers(min_value=2, max_value=64),
    seed=st.integers(min_value=0, max_value=10_000),
    n_clusters=st.integers(min_value=2, max_value=12),
)
def test_layout_is_deterministic_given_seed(n_genes, seed, n_clusters):
    net = build_network(n_genes=n_genes, n_communities=2, seed=seed)
    pos1, cl1, cen1 = compute_layout(
        net.adjacency,
        net.community,
        seed=seed,
        n_clusters=min(n_clusters, n_genes),
        iters=6,
        cell_radius=0.78,
        nucleus_radius=0.22,
    )
    pos2, cl2, cen2 = compute_layout(
        net.adjacency,
        net.community,
        seed=seed,
        n_clusters=min(n_clusters, n_genes),
        iters=6,
        cell_radius=0.78,
        nucleus_radius=0.22,
    )
    assert pos1.shape == (n_genes, 3)
    assert np.array_equal(pos1, pos2)
    assert np.array_equal(cl1, cl2)
    assert np.allclose(cen1, cen2)
    radii = np.linalg.norm(pos1, axis=1)
    assert float(radii.min()) >= 0.22 - 1e-3
    assert float(radii.max()) <= 0.78 + 1e-3
    assert len(set(cl1.tolist())) == min(n_clusters, n_genes)


@settings(max_examples=50, deadline=None)
@given(
    lengths=st.lists(st.integers(min_value=1, max_value=24), min_size=1, max_size=4),
    data=st.data(),
)
def test_codec_round_trip_preserves_float32_vectors(lengths, data):
    arrays = {}
    for i, length in enumerate(lengths):
        arr = np.array(
            [data.draw(st.floats(width=32, allow_nan=False)) for _ in range(length)],
            dtype=np.float32,
        )
        arrays[f"v{i}"] = arr
    header = {
        "header_version": 1,
        "perturbation_id": "PERT_GENE000",
        "vectors": [
            {"name": name, "label": "PREDICTED", "components": 1, "description": "x"}
            for name in arrays
        ],
    }
    bundle = pack_bundle(header, arrays)
    decoded_header, decoded = unpack_bundle(bundle)
    assert decoded_header["perturbation_id"] == "PERT_GENE000"
    assert decoded_header["payload_bytes"] == sum(lengths) * 4
    assert peek_header(bundle) == decoded_header
    offset = 0
    for name, arr in arrays.items():
        desc = next(v for v in decoded_header["vectors"] if v["name"] == name)
        assert desc["offset"] == offset and desc["length"] == arr.shape[0]
        offset += arr.shape[0]
        assert decoded[name].dtype == np.dtype("<f4")
        assert np.array_equal(decoded[name], arr)
    assert decoded_header["vectors"][0]["label"] == "PREDICTED"


def test_codec_rejects_malformed_bundles():
    with pytest.raises(CodecError):
        unpack_bundle(b"\x01\x00")
    header = json.dumps({"vectors": [], "payload_bytes": 8}).encode("utf-8")
    bad_size = struct.pack("<I", len(header)) + header + b"\x00" * 4
    with pytest.raises(CodecError):
        unpack_bundle(bad_size)
    truncated_header = struct.pack("<I", 1000) + b"{}"
    with pytest.raises(CodecError):
        unpack_bundle(truncated_header)

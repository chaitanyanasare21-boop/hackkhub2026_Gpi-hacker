"""Split-by-perturbation leakage guards, fixture determinism and preprocessing invariants."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from virtualcell_ml.config import PipelineConfig
from virtualcell_ml.fixture import generate_fixture
from virtualcell_ml.network import build_network, clustering_coefficient, symmetric_normalized_adjacency
from virtualcell_ml.preprocess import load_dataset_artifacts
from virtualcell_ml.splits import (
    HELDOUT_SPLITS,
    SplitLeakageError,
    assert_no_split_leakage,
    assign_splits,
    check_ids_respect_split,
)


def _perturbations(n: int = 60, communities: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "perturbation_id": [f"PERT_GENE{i:03d}" for i in range(n)],
            "target_gene_id": np.arange(n),
            "community": np.arange(n) % communities,
        }
    )


def test_assign_splits_partitions_every_perturbation_and_is_deterministic():
    df = _perturbations()
    fractions = {"test": 0.17, "val": 0.10, "calib": 0.07}
    a = assign_splits(df, fractions, seed=13)
    b = assign_splits(df, fractions, seed=13)
    c = assign_splits(df, fractions, seed=14)
    assert a["split"].tolist() == b["split"].tolist()
    assert a["split"].tolist() != c["split"].tolist()
    assert a["split"].isin(["train", "val", "calib", "test"]).all()
    assert len(a) == len(df)
    assert a["perturbation_id"].is_unique
    counts = a["split"].value_counts().to_dict()
    assert counts.get("train", 0) > counts.get("test", 0) > 0
    assert counts.get("calib", 0) >= 1
    assert_no_split_leakage(a)


def test_no_target_gene_appears_in_two_splits():
    df = _perturbations()
    assigned = assign_splits(df, {"test": 0.2, "val": 0.1, "calib": 0.08}, seed=5)
    per_target = assigned.groupby("target_gene_id")["split"].nunique()
    assert (per_target == 1).all()
    train_targets = set(assigned.loc[assigned["split"] == "train", "target_gene_id"])
    for held in HELDOUT_SPLITS:
        held_targets = set(assigned.loc[assigned["split"] == held, "target_gene_id"])
        assert not (train_targets & held_targets)


def test_leakage_guards_raise():
    df = assign_splits(_perturbations(), {"test": 0.2, "val": 0.1, "calib": 0.08}, seed=5)
    train_ids = df.loc[df["split"] == "train", "perturbation_id"].tolist()
    test_ids = df.loc[df["split"] == "test", "perturbation_id"].tolist()
    assert test_ids, "fixture must have held-out test perturbations"

    # passing a held-out id as a training id must raise
    with pytest.raises(SplitLeakageError):
        check_ids_respect_split(train_ids + test_ids[:1], df)

    # duplicate perturbation id across splits
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(SplitLeakageError):
        assert_no_split_leakage(dup)

    # same target gene in two splits
    clash = df.copy()
    clash.loc[clash.index[clash["split"] == "test"][0], "target_gene_id"] = int(
        clash.loc[clash["split"] == "train", "target_gene_id"].iloc[0]
    )
    with pytest.raises(SplitLeakageError):
        assert_no_split_leakage(clash)

    # unknown split label
    unknown = df.copy()
    unknown.loc[unknown.index[0], "split"] = "holdout"
    with pytest.raises(SplitLeakageError):
        assert_no_split_leakage(unknown)


def test_network_fixture_is_deterministic_and_valid():
    a1 = build_network(n_genes=48, n_communities=4, seed=3)
    a2 = build_network(n_genes=48, n_communities=4, seed=3)
    a3 = build_network(n_genes=48, n_communities=4, seed=4)
    assert np.array_equal(a1.adjacency, a2.adjacency)
    assert not np.array_equal(a1.adjacency, a3.adjacency)
    assert a1.adjacency.shape == (48, 48)
    assert np.allclose(a1.adjacency, a1.adjacency.T)
    assert np.allclose(np.diag(a1.adjacency), 0.0)
    assert (a1.adjacency > 0).any(axis=0).all(), "no isolated genes allowed"
    assert set(np.unique(a1.community)) == {0, 1, 2, 3}
    s = symmetric_normalized_adjacency(a1.adjacency)
    eig = np.linalg.eigvalsh(s)
    assert eig.min() >= -1.0 - 1e-6 and eig.max() <= 1.0 + 1e-6
    cc = clustering_coefficient(a1.adjacency)
    assert cc.shape == (48,) and np.all(cc >= 0.0) and np.all(cc <= 1.0 + 1e-9)
    assert len(a1.go_cc) == 48 and len(a1.cc_terms) >= 1 and len(a1.bp_terms) >= 1


def test_fixture_generation_is_deterministic_given_seed(tmp_path):
    base = PipelineConfig(
        seed=21,
        n_genes=32,
        n_perturbations=24,
        n_control_cells=16,
        n_cells_per_perturbation=5,
        n_communities=4,
        raw_dir=tmp_path / "raw",
    )
    r1 = generate_fixture(base, tmp_path / "a.h5ad")
    r2 = generate_fixture(base, tmp_path / "b.h5ad")
    cfg_other = dataclasses.replace(base, seed=22)
    r3 = generate_fixture(cfg_other, tmp_path / "c.h5ad")
    assert r1.content_digest == r2.content_digest
    assert r1.content_digest != r3.content_digest
    truth = json.loads((tmp_path / "a.truth.json").read_text(encoding="utf-8"))
    assert truth["n_genes"] == 32
    assert len(truth["target_gene_ids"]) == 24
    assert (tmp_path / "a.h5ad").exists()
    assert (tmp_path / "a.truth_delta.npy").exists()


def test_preprocessed_dataset_invariants(tiny_cfg):
    dataset = load_dataset_artifacts(tiny_cfg.artifact_dir / "datasets" / tiny_cfg.dataset_id, tiny_cfg)
    assert dataset.dataset_version.startswith(f"{tiny_cfg.dataset_id}@v1-")
    assert (dataset.gene_ids == np.arange(tiny_cfg.n_genes)).all()
    genes = dataset.genes.sort_values("gene_id")
    assert genes["gene_id"].tolist() == list(range(tiny_cfg.n_genes))
    pert = dataset.perturbations
    assert_no_split_leakage(pert)
    assert pert["perturbation_id"].is_unique
    assert int((pert["split"] == "test").sum()) >= 1
    assert int((pert["split"] == "calib").sum()) >= 2
    assert int((pert["split"] == "train").sum()) >= 8
    # deltas are finite and non-trivial
    assert np.all(np.isfinite(dataset.delta_matrix))
    assert float(np.abs(dataset.delta_matrix).max()) > 0.1
    # target gene is strongly reduced in the truth for most perturbations
    targets = pert["target_gene_id"].to_numpy(dtype=int)
    target_vals = dataset.delta_matrix[np.arange(len(pert)), targets]
    assert float(np.median(target_vals)) < -0.5
    # dataset metadata records the split counts
    meta = json.loads((dataset.dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    assert meta["dataset_version"] == dataset.dataset_version
    assert sum(meta["splits"].values()) == len(pert)
    assert meta["hit_definition"]

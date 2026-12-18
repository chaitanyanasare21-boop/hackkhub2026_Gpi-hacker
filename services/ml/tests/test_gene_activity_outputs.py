"""Gene-activity-on-cell-body outputs: per-perturbation files, labels, geometry, observed-only-heldout."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from virtualcell_ml.gene_activity import build_gene_activity, load_headline_predictions, load_layout_arrays
from virtualcell_ml.pipeline import load_written_dataset


def test_gene_activity_outputs_tiny(tmp_path, tiny_cfg):
    dataset = load_written_dataset(tiny_cfg)
    out_dir = tmp_path / "gene_activity"
    summary = build_gene_activity(dataset, tiny_cfg, out_dir)

    n_genes = int(dataset.meta["n_genes"])
    pert = dataset.perturbations.reset_index(drop=True)
    n_pert = len(pert)

    # files exist and row counts match perturbations x genes
    all_df = pd.read_parquet(out_dir / "gene_activity_all.parquet")
    assert len(all_df) == n_pert * n_genes
    assert all_df["perturbation_id"].nunique() == n_pert
    assert all_df["gene_id"].nunique() == n_genes
    per_files = sorted((out_dir / "per_perturbation").glob("*.csv"))
    assert len(per_files) == n_pert
    for name in (
        "perturbation_index.csv",
        "top_activity_by_perturbation.csv",
        "gene_body_hotspots.csv",
        "region_summary.csv",
        "heldout_validation.csv",
        "summary.json",
        "README.md",
    ):
        assert (out_dir / name).exists(), name

    # PREDICTED activity matches predictions.parquet exactly
    model_dir = tiny_cfg.artifact_dir / "models" / tiny_cfg.model_id
    preds = load_headline_predictions(model_dir / "predictions.parquet", dataset, tiny_cfg.model_id)
    pert_ids = pert["perturbation_id"].astype(str).tolist()
    row_of = {pid: i for i, pid in enumerate(pert_ids)}
    rows = all_df["perturbation_id"].map(row_of).to_numpy(dtype=np.int64)
    gids = all_df["gene_id"].to_numpy(dtype=np.int64)
    assert np.allclose(all_df["predicted_activity"].to_numpy(), preds["mean"][rows, gids], atol=1e-8)
    assert np.allclose(
        all_df["predicted_sd_calibrated"].to_numpy(), preds["sd_calibrated"][rows, gids], atol=1e-8
    )
    # CI90 uses the calibrated SD
    z90 = 1.6448536269514722
    assert np.allclose(all_df["ci90_low"].to_numpy(), all_df["predicted_activity"] - z90 * all_df["predicted_sd_calibrated"], atol=1e-8)
    assert np.allclose(all_df["ci90_high"].to_numpy(), all_df["predicted_activity"] + z90 * all_df["predicted_sd_calibrated"], atol=1e-8)

    # OBSERVED activity only on held-out perturbations and matches dataset deltas
    is_train = all_df["split"].astype(str).to_numpy() == "train"
    assert all_df.loc[is_train, "observed_activity"].isna().all()
    held = ~is_train
    assert held.any() and all_df.loc[held, "observed_activity"].notna().all()
    expected_obs = dataset.delta_matrix[rows[held], gids[held]]
    assert np.allclose(all_df.loc[held, "observed_activity"].to_numpy(), expected_obs, atol=1e-9)
    # every perturbation's target gene is flagged
    for _, r in pert.iterrows():
        sub = all_df[all_df["perturbation_id"] == r["perturbation_id"]]
        target = sub[sub["is_target"]]
        assert len(target) == 1
        assert int(target["gene_id"].iloc[0]) == int(r["target_gene_id"])

    # coordinates match layout.bin and are finite
    layout = load_layout_arrays(dataset.dataset_dir)
    base = all_df[["gene_id", "x", "y", "z", "cluster_id"]].drop_duplicates("gene_id").sort_values("gene_id")
    assert np.allclose(base[["x", "y", "z"]].to_numpy(), layout["positions"], atol=1e-6)
    assert np.array_equal(base["cluster_id"].to_numpy(dtype=np.int64), layout["clusters"])
    assert np.isfinite(all_df[["x", "y", "z"]].to_numpy()).all()

    # labels, disclaimer, held-out validation cross-check
    assert summary["labels"] == {"predicted": "PREDICTED", "observed": "OBSERVED"}
    assert "not true subcellular localization" in summary["geometry"]["disclaimer"].lower()
    stored = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))["metrics"][tiny_cfg.model_id]
    val = summary["heldout_validation"]
    assert val["n_perturbations"] == int((pert["split"] == "test").sum())
    assert abs(val["pearson_top100_mean"] - stored["pearson_top100"]["mean"]) <= 1e-6
    assert abs(val["direction_concordance_top100_mean"] - stored["direction_concordance"]["mean"]) <= 1e-6
    assert abs(val["coverage_90_calibrated_mean"] - stored["coverage_90_calibrated"]["mean"]) <= 1e-6
    assert val["matches_stored_pearson_top100"]
    assert val["matches_stored_direction_concordance"]
    assert val["matches_stored_coverage"]

    # CSV readme/summary written as valid JSON
    on_disk = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert on_disk["counts"]["n_rows"] == n_pert * n_genes
    assert on_disk["counts"]["n_per_perturbation_files"] == n_pert

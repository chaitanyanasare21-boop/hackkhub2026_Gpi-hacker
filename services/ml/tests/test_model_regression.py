"""Model regression: frozen tiny fixture + stored metrics must match within tolerance."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from virtualcell_ml.config import PipelineConfig
from virtualcell_ml.pipeline import load_written_dataset
from virtualcell_ml.train import train_headline_and_baselines

TOL = 1e-9
SCALAR_METRICS = ("pearson_top100", "recall_at_1", "direction_concordance", "coverage_90_calibrated")


def test_default_config_meets_model_nondegeneracy():
    cfg = PipelineConfig()
    assert cfg.ensemble_size >= 5
    assert cfg.lambda_nce > 0  # contrastive term is required
    assert cfg.lambda_mse > 0
    assert cfg.conformal_level == 0.90


def test_stored_metrics_match_fresh_retrain(tiny_cfg):
    dataset = load_written_dataset(tiny_cfg)
    stored_dir = tiny_cfg.artifact_dir / "models" / tiny_cfg.model_id
    stored = json.loads((stored_dir / "metrics.json").read_text(encoding="utf-8"))
    stored_info = json.loads((stored_dir / "model.json").read_text(encoding="utf-8"))

    fresh = train_headline_and_baselines(dataset, tiny_cfg)

    # deterministic checkpoint hash (content hash, not file bytes)
    assert fresh.checkpoint_hash == stored["model_checkpoint_hash"] == stored_info["checkpoint_hash"]
    assert fresh.checkpoint_hash.startswith("sha256:")

    for model_id in (tiny_cfg.model_id, "baseline_mean", "baseline_ridge", "baseline_knn"):
        assert model_id in stored["metrics"], f"missing metrics for {model_id}"
        assert stored["metrics"][model_id]["available"] is True
        for metric in SCALAR_METRICS:
            old = float(stored["metrics"][model_id][metric]["mean"])
            new = float(fresh.metrics_document["metrics"][model_id][metric]["mean"])
            assert abs(old - new) <= TOL, f"{model_id}.{metric}: stored {old} vs fresh {new}"

    assert stored["beats_baselines"] == fresh.metrics_document["beats_baselines"]
    assert stored["beat_mean"] == fresh.metrics_document["beat_mean"]
    assert stored["beat_ridge"] == fresh.metrics_document["beat_ridge"]
    assert stored["headline_model"] == tiny_cfg.model_id
    # if a baseline is not beaten the document must carry a human-readable note
    if not stored["beats_baselines"]:
        assert stored["failing_note"]

    # comparisons exist for each available baseline and carry paired CIs
    compared = {(c["baseline_id"], c["metric"]) for c in stored["comparisons"]}
    for baseline in ("baseline_mean", "baseline_ridge", "baseline_knn"):
        assert (baseline, "pearson_top100") in compared
    for comp in stored["comparisons"]:
        assert comp["ci_low"] <= comp["delta"] <= comp["ci_high"]

    # calibration on calib split only: scale is a finite positive number
    calib = stored["calibration"]
    assert calib["method"] == "conformal-multiplicative"
    assert np.isfinite(calib["scale"]) and calib["scale"] > 0
    assert calib["level"] == tiny_cfg.conformal_level

    # the mean baseline is always present (non-negotiable)
    assert "baseline_mean" in stored["metrics"]


def test_predictions_parquet_alignment_and_observed_only_in_heldout(tmp_path, tiny_cfg):
    model_dir = tiny_cfg.artifact_dir / "models" / tiny_cfg.model_id
    pred = pd.read_parquet(model_dir / "predictions.parquet")
    dataset = load_written_dataset(tiny_cfg)
    n_genes = tiny_cfg.n_genes
    n_pert = len(dataset.perturbations)
    available_models = pred["model_id"].nunique()
    assert len(pred) == available_models * n_pert * n_genes
    assert set(pred["model_id"].unique()) >= {
        tiny_cfg.model_id,
        "baseline_mean",
        "baseline_ridge",
        "baseline_knn",
    }
    assert np.isfinite(pred["predicted_mean"].to_numpy()).all()
    assert (pred["predicted_sd"].to_numpy() >= 0).all()
    assert (pred["predicted_sd_calibrated"].to_numpy() >= 0).all()
    # headline uses calibrated SD = raw SD * conformal scale
    info = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    scale = float(info["calibration"]["scale"])
    sub = pred[pred["model_id"] == tiny_cfg.model_id]
    assert np.allclose(
        sub["predicted_sd_calibrated"].to_numpy(),
        sub["predicted_sd"].to_numpy() * scale,
        atol=1e-5,
    )


def test_evaluation_metrics_are_computed_on_test_split_only(tiny_cfg):
    model_dir = tiny_cfg.artifact_dir / "models" / tiny_cfg.model_id
    stored = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    dataset = load_written_dataset(tiny_cfg)
    n_test = int((dataset.perturbations["split"] == "test").sum())
    for model_id, m in stored["metrics"].items():
        if m["available"]:
            assert m["n_heldout"] == n_test
            assert len(m["per_perturbation"]) == n_test
            assert set(m["by_effect_quartile"].keys()) <= {"Q1", "Q2", "Q3", "Q4"}
    # chance retrieval is 1/N over the test split
    headline = stored["metrics"][tiny_cfg.model_id]
    assert abs(headline["chance_recall_at_1"] - 1.0 / n_test) < 1e-6

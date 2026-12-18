"""Train the headline deep ensemble + mandatory baselines and produce aligned predictions.

Held-out boundary: fitting uses ONLY split == "train"; conformal calibration uses ONLY
split == "calib"; metrics are computed later on split == "test". Assertions enforce this.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .baselines import (
    KNNBaseline,
    MeanBaseline,
    RidgeBaseline,
    gears_available,
)
from .calibrate import CalibrationResult, fit_conformal_scale
from .config import PipelineConfig, gene_index_hash
from .evaluate import evaluate_predictions
from .features import (
    HEADLINE_PAIR_CHANNELS,
    build_features,
    feature_inputs_for_targets,
    headline_inputs_for_targets,
    headline_pair_features,
    structural_prior,
)
from .model import DeepEnsemble
from .preprocess import DatasetArtifacts
from .splits import check_ids_respect_split


@dataclass
class TrainingOutcome:
    predictions: dict[str, dict[str, Any]]
    ensemble: DeepEnsemble
    checkpoint_hash: str
    calibration: CalibrationResult
    feature_spec: dict[str, Any]
    training_summary: dict[str, Any]
    metrics_document: dict[str, Any]


def _state_content_hash(state: dict[str, Any]) -> str:
    """Deterministic sha256 over weights + metadata (independent of torch.save file metadata)."""
    h = hashlib.sha256()
    h.update(b"vcell-checkpoint-v1|")
    meta = {
        "model_type": state.get("model_type", "mlp"),
        "input_dim": state["input_dim"],
        "member_meta": state["member_meta"],
        "calibration_scale": state["calibration_scale"],
        "calibration_info": state["calibration_info"],
        "input_mean": state.get("input_mean"),
        "input_std": state.get("input_std"),
        "prior_enabled": state.get("prior_enabled", False),
        "prior": state.get("prior"),
    }
    h.update(json.dumps(meta, sort_keys=True).encode("utf-8"))
    for member in state["state_dicts"]:
        for key in sorted(member.keys()):
            tensor = member[key].detach().cpu().numpy()
            h.update(key.encode("utf-8"))
            h.update(str(tensor.dtype).encode("utf-8"))
            h.update(str(tuple(tensor.shape)).encode("utf-8"))
            h.update(np.ascontiguousarray(tensor).tobytes())
    return "sha256:" + h.hexdigest()


def train_headline_and_baselines(dataset: DatasetArtifacts, cfg: PipelineConfig) -> TrainingOutcome:
    bundle = build_features(
        dataset.genes, dataset.annotations, dataset.edges, n_communities=cfg.n_communities
    )
    pert = dataset.perturbations.reset_index(drop=True)
    split = pert["split"].to_numpy()
    idx_train = np.where(split == "train")[0]
    idx_calib = np.where(split == "calib")[0]
    if idx_train.size < 8:
        raise ValueError(f"too few training perturbations ({idx_train.size})")
    if idx_calib.size < 2:
        raise ValueError(f"too few calibration perturbations ({idx_calib.size})")

    train_ids = pert.loc[idx_train, "perturbation_id"].tolist()
    check_ids_respect_split(train_ids, pert, allowed_splits=("train",))
    calib_ids = pert.loc[idx_calib, "perturbation_id"].tolist()
    check_ids_respect_split(calib_ids, pert, allowed_splits=("calib",))

    n_genes = bundle.spec.n_genes
    all_targets = np.arange(n_genes, dtype=int)
    inputs_all = feature_inputs_for_targets(bundle, all_targets)  # (N, G, D)

    targets_train = pert.loc[idx_train, "target_gene_id"].to_numpy(dtype=int)
    obs_train = dataset.delta_matrix[idx_train]
    targets_calib = pert.loc[idx_calib, "target_gene_id"].to_numpy(dtype=int)
    obs_calib = dataset.delta_matrix[idx_calib]

    # ---------------- headline: structural prior + residual deep ensemble ----------------
    # The prior uses ONLY training labels and the control expression profile:
    #   mu   = per-gene mean standardized delta over training perturbations
    #   c    = mean target observed_delta * control_sd[target] over training perturbations
    #   prior[t, j] = mu[j] for j != target(t);  prior[t, target(t)] = c / control_sd[target(t)]
    # Unseen targets enter only through network/annotation features and control expression.
    headline_pair = headline_pair_features(bundle)
    headline_inputs_all = headline_inputs_for_targets(bundle, headline_pair, all_targets)
    control_sd = np.asarray(dataset.control_sd, dtype=np.float64)
    prior_mu = obs_train.mean(axis=0)
    prior_c = float(np.mean(obs_train[np.arange(idx_train.size), targets_train] * control_sd[targets_train]))
    use_prior = bool(getattr(cfg, "residual_prior", True))
    prior_params: dict[str, Any] | None = None
    if use_prior:
        prior_matrix_train = structural_prior(prior_mu, prior_c, control_sd, targets_train)
        prior_params = {
            "mu": prior_mu,
            "c": prior_c,
            "control_sd": control_sd,
            "prior_matrix": prior_matrix_train,
        }

    ensemble = DeepEnsemble(cfg, input_dim=headline_inputs_all.shape[-1])
    train_log = ensemble.fit(
        headline_inputs_all[targets_train],
        obs_train,
        train_ids,
        prior_params=prior_params,
    )

    calib_tgt_arg = targets_calib if use_prior else None
    calib_mean, calib_sd_raw = ensemble.predict(headline_inputs_all[targets_calib], calib_tgt_arg)
    calibration = fit_conformal_scale(
        obs_calib, calib_mean, calib_sd_raw, level=cfg.conformal_level, z_value=cfg.z_value
    )
    ensemble.set_calibration(calibration.scale, calibration.to_dict())

    # predictions aligned with perturbations table rows (all perturbations)
    all_targets_pert = pert["target_gene_id"].to_numpy(dtype=int)
    ens_mean, ens_sd_raw = ensemble.predict(
        headline_inputs_all[all_targets_pert], all_targets_pert if use_prior else None
    )
    ens_sd_cal = ens_sd_raw * calibration.scale

    predictions: dict[str, dict[str, Any]] = {
        cfg.model_id: {
            "label": "Deep ensemble (headline)",
            "available": True,
            "mean": ens_mean,
            "sd_raw": ens_sd_raw,
            "sd_calibrated": ens_sd_cal,
        }
    }

    # ---------------- baselines (identical splits) ----------------
    mean_b = MeanBaseline().fit_predict(targets_train, obs_train, all_targets_pert)
    mean_pred = np.broadcast_to(mean_b.mean_all[None, :], (len(pert), n_genes)).copy()
    mean_sigma = np.broadcast_to(mean_b.sigma[None, :], (len(pert), n_genes)).copy()
    predictions["baseline_mean"] = {
        "label": mean_b.label,
        "available": True,
        "mean": mean_pred,
        "sd_raw": mean_sigma,
        "sd_calibrated": mean_sigma.copy(),
    }

    ridge = RidgeBaseline(alpha=10.0)
    ridge_pred, ridge_sigma, ridge_b = ridge.fit_predict(bundle, targets_train, obs_train, all_targets_pert)
    predictions["baseline_ridge"] = {
        "label": ridge_b.label,
        "available": True,
        "mean": ridge_pred,
        "sd_raw": np.broadcast_to(ridge_sigma[None, :], ridge_pred.shape).copy(),
        "sd_calibrated": np.broadcast_to(ridge_sigma[None, :], ridge_pred.shape).copy(),
    }

    knn = KNNBaseline(k=5, temperature=0.1)
    knn_pred, knn_sigma = knn.fit_predict(bundle, targets_train, obs_train, all_targets_pert)
    predictions["baseline_knn"] = {
        "label": knn.label,
        "available": True,
        "mean": knn_pred,
        "sd_raw": np.broadcast_to(knn_sigma[None, :], knn_pred.shape).copy(),
        "sd_calibrated": np.broadcast_to(knn_sigma[None, :], knn_pred.shape).copy(),
    }

    predictions["gears"] = {
        "label": "GEARS (if available)",
        "available": bool(gears_available()),
        "mean": None,
        "sd_raw": None,
        "sd_calibrated": None,
    }

    # ---------------- evaluation document ----------------
    eval_inputs = {
        model_id: payload
        for model_id, payload in predictions.items()
    }
    metrics_doc = evaluate_predictions(dataset, eval_inputs, cfg, headline_model=cfg.model_id)
    metrics_doc["dataset_version"] = dataset.dataset_version
    metrics_doc["seed"] = int(cfg.seed)
    metrics_doc["gene_index_hash"] = gene_index_hash(n_genes)
    metrics_doc["calibration"] = calibration.to_dict()
    metrics_doc["training_log"] = train_log

    checkpoint_hash = _state_content_hash(ensemble.state())
    metrics_doc["model_checkpoint_hash"] = checkpoint_hash

    feature_spec = bundle.spec.to_dict()
    feature_spec["model_input"] = {
        "type": "compact_residual_v1" if use_prior else "pair_mlp_v1",
        "headline_pair_names": list(HEADLINE_PAIR_CHANNELS),
        "target_names": list(bundle.spec.target_names),
        "headline_input_dim": int(headline_inputs_all.shape[-1]),
        "residual_prior": use_prior,
        "prior_c": prior_c,
        "prior_mu_summary": {
            "mean": float(prior_mu.mean()),
            "min": float(prior_mu.min()),
            "max": float(prior_mu.max()),
        },
    }

    return TrainingOutcome(
        predictions=predictions,
        ensemble=ensemble,
        checkpoint_hash=checkpoint_hash,
        calibration=calibration,
        feature_spec=feature_spec,
        training_summary={
            "n_train": len(idx_train),
            "n_calib": len(idx_calib),
            "n_test": int((split == "test").sum()),
            "n_val": int((split == "val").sum()),
            "train_ids": train_ids,
            "calib_ids": calib_ids,
            "ensemble_size": cfg.ensemble_size,
            "members": train_log["members"],
            "model_type": train_log.get("model_type", "mlp"),
            "prior_enabled": use_prior,
            "prior_c": prior_c,
        },
        metrics_document=metrics_doc,
    )


def write_model_artifacts(
    dataset: DatasetArtifacts,
    outcome: TrainingOutcome,
    cfg: PipelineConfig,
    code_commit: str,
) -> dict[str, Any]:
    """Persist checkpoint + predictions.parquet + metrics.json + model.json."""
    import pandas as pd

    model_dir = cfg.artifact_dir / "models" / cfg.model_id
    model_dir.mkdir(parents=True, exist_ok=True)

    torch_path = model_dir / "checkpoint.pt"
    outcome.ensemble.save(torch_path)

    pert = dataset.perturbations.reset_index(drop=True)
    pert_ids = pert["perturbation_id"].tolist()
    n_pert = len(pert_ids)
    n_genes = dataset.genes["gene_id"].max() + 1
    gene_ids = np.arange(n_genes, dtype=np.int32)

    frames = []
    for model_id, payload in outcome.predictions.items():
        if not payload.get("available", False):
            continue
        mean = np.asarray(payload["mean"], dtype=np.float32)
        sd_raw = np.asarray(payload["sd_raw"], dtype=np.float32)
        sd_cal = np.asarray(payload["sd_calibrated"], dtype=np.float32)
        frames.append(
            pd.DataFrame(
                {
                    "model_id": model_id,
                    "perturbation_id": np.repeat(np.asarray(pert_ids, dtype=object), n_genes),
                    "gene_id": np.tile(gene_ids, n_pert),
                    "predicted_mean": mean.reshape(-1),
                    "predicted_sd": sd_raw.reshape(-1),
                    "predicted_sd_calibrated": sd_cal.reshape(-1),
                }
            )
        )
    predictions_df = pd.concat(frames, ignore_index=True)
    predictions_df.to_parquet(model_dir / "predictions.parquet", index=False)

    (model_dir / "metrics.json").write_text(
        json.dumps(outcome.metrics_document, indent=2), encoding="utf-8"
    )
    model_info = {
        "model_id": cfg.model_id,
        "label": "Deep ensemble (headline)",
        "dataset_id": dataset.dataset_id,
        "dataset_version": dataset.dataset_version,
        "checkpoint_hash": outcome.checkpoint_hash,
        "calibration": outcome.calibration.to_dict(),
        "calibration_status": outcome.calibration.status_string(),
        "seed": int(cfg.seed),
        "code_commit": code_commit,
        "feature_spec": outcome.feature_spec,
        "ensemble_size": cfg.ensemble_size,
        "beats_baselines": outcome.metrics_document["beats_baselines"],
        "failing_note": outcome.metrics_document.get("failing_note", ""),
        "config": {
            "epochs": cfg.epochs,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "hidden_dim": cfg.hidden_dim,
            "model_depth": int(getattr(cfg, "model_depth", 2)),
            "residual_prior": bool(getattr(cfg, "residual_prior", True)),
            "model_type": outcome.ensemble.model_type,
            "batch_size": cfg.batch_size,
            "lambda_mse": cfg.lambda_mse,
            "lambda_nce": cfg.lambda_nce,
            "nce_temperature": cfg.nce_temperature,
            "lambda_sign": cfg.lambda_sign,
            "sign_top_k": cfg.sign_top_k,
            "sd_floor": cfg.sd_floor,
        },
        "training_summary": outcome.training_summary,
    }
    (model_dir / "model.json").write_text(json.dumps(model_info, indent=2), encoding="utf-8")

    # Optional MLflow registration (never fails the pipeline when MLflow is unavailable)
    mlflow_run_id = None
    try:
        import os

        if os.environ.get("VCELL_MLFLOW_TRACKING_URI"):
            import mlflow

            mlflow.set_tracking_uri(os.environ["VCELL_MLFLOW_TRACKING_URI"])
            with mlflow.start_run(run_name=f"{cfg.dataset_id}-{cfg.model_id}") as run:
                mlflow.log_params({k: v for k, v in model_info["config"].items()})
                mlflow.log_metric("pearson_top100", outcome.metrics_document["metrics"][cfg.model_id]["pearson_top100"]["mean"])
                mlflow.log_artifact(str(model_dir / "metrics.json"))
                mlflow.set_tag("checkpoint_hash", outcome.checkpoint_hash)
                mlflow_run_id = run.info.run_id
    except Exception as exc:  # pragma: no cover - optional integration
        mlflow_run_id = f"unavailable: {type(exc).__name__}"

    return {"model_dir": str(model_dir), "checkpoint_hash": outcome.checkpoint_hash, "mlflow_run_id": mlflow_run_id}

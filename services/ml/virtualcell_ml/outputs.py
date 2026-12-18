"""Build the ``outputs/`` audit folder for VirtualCell3D.

Sections
  stage1/          cell-eval2 + internal evaluation of the headline model vs baselines
  stage2/          blind-oracle 10-round learning curves (adaptive vs random vs linear)
  uncertainty/     predicted-uncertainty vs actual OOD-error correlation evidence
  unseen_oracle/   freshly seeded blind splits + K562<->RPE1 swap on unseen input
  ablations/       Stage 1 loss/prior ablations and Stage 2 acquisition ablations
  gene_activity/   gene-activity-on-cell-body outputs per perturbation (see gene_activity.py)
  correctness_check/  automated PASS/FAIL audit of leakage, reproducibility, artifacts
  REPORT.md / summary.json / README.md

Everything is computed from the persisted artifacts and deterministic seeds; no
stored metric is copied into a verdict without being recomputed where feasible.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import PipelineConfig, gene_index_hash
from .gene_activity import build_gene_activity, load_headline_predictions, load_layout_arrays
from .layout import LAYOUT_DISCLAIMER, layout_bundle_bytes, layout_etag
from .metrics import paired_bootstrap_ci, pearson
from .preprocess import DatasetArtifacts

STAGE2_BLIND_SEED = 2026
DEFAULT_UNSEEN_SEEDS = (777, 2027, 31415, 20261218)
CELL_LINES = ("K562", "RPE1")
POLICIES = ("adaptive", "random", "linear")


# ---------------------------------------------------------------------------
# JSON / CSV helpers
# ---------------------------------------------------------------------------
def _to_native(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        obj = float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _to_native(obj.tolist())
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_native(obj), indent=2, ensure_ascii=False), encoding="utf-8")


def _write_csv(path: Path, rows: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(path, index=False)


def _join_floats(vals: Any, fmt: str = "{:.6g}") -> str:
    return ";".join(fmt.format(float(v)) for v in vals)


def _join_ints(vals: Any) -> str:
    return ";".join(str(int(v)) for v in vals)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Stage 1: cell-eval2 + internal held-out evaluation
# ---------------------------------------------------------------------------
def build_stage1(cfg: PipelineConfig, dataset: DatasetArtifacts, out_dir: Path) -> dict[str, Any]:
    from .cell_eval2_eval import run_cell_eval2_for_artifacts

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = cfg.artifact_dir / "models" / cfg.model_id
    raw_path = cfg.raw_dir / f"{cfg.dataset_id}.h5ad"
    ce = run_cell_eval2_for_artifacts(dataset, cfg, raw_h5ad_path=raw_path)
    doc = _to_native(ce.document)
    _write_json(out_dir / "cell_eval2.json", doc)

    agg_rows = []
    for mid, metrics in doc["aggregate"].items():
        row: dict[str, Any] = {"model_id": mid}
        for k, v in metrics.items():
            row[k] = None if v is None else float(v)
        agg_rows.append(row)
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(out_dir / "cell_eval2_aggregate.csv", index=False)
    _write_csv(out_dir / "cell_eval2_comparisons.csv", doc["comparisons"])
    ce.per_perturbation.to_csv(out_dir / "cell_eval2_per_perturbation.csv", index=False)

    internal = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    model_info = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    _write_json(out_dir / "internal_metrics.json", internal)

    internal_rows = []
    for mid, m in internal["metrics"].items():
        if not m.get("available", True):
            internal_rows.append({"model_id": mid, "label": m.get("label"), "available": False})
            continue
        row = {
            "model_id": mid,
            "label": m.get("label"),
            "available": True,
            "n_heldout": m.get("n_heldout"),
            "pearson_top100_mean": m["pearson_top100"]["mean"],
            "pearson_top100_ci_low": m["pearson_top100"]["ci_low"],
            "pearson_top100_ci_high": m["pearson_top100"]["ci_high"],
            "pearson_top500_mean": m["pearson_top500"]["mean"],
            "direction_concordance_mean": m["direction_concordance"]["mean"],
            "recall_at_1_mean": m["recall_at_1"]["mean"],
            "recall_at_5_mean": m["recall_at_5"]["mean"],
            "chance_recall_at_1": m.get("chance_recall_at_1"),
            "coverage_90_raw_mean": m["coverage_90_raw"]["mean"],
            "coverage_90_calibrated_mean": m["coverage_90_calibrated"]["mean"],
            "target_check_mean": m["target_check"]["mean"],
            "target_reduction_pred_mean": m.get("target_reduction_pred_mean"),
            "target_reduction_obs_mean": m.get("target_reduction_obs_mean"),
        }
        internal_rows.append(row)
    pd.DataFrame(internal_rows).to_csv(out_dir / "internal_model_table.csv", index=False)
    _write_csv(out_dir / "internal_comparisons.csv", internal["comparisons"])

    per_rows = []
    for mid, m in internal["metrics"].items():
        if not m.get("available", True):
            continue
        for r in m.get("per_perturbation", []):
            per_rows.append({"model_id": mid, "label": m.get("label"), **r})
    pd.DataFrame(per_rows).to_csv(out_dir / "internal_per_perturbation.csv", index=False)

    calibration = {
        "calibration": internal.get("calibration", {}),
        "calibration_status": model_info.get("calibration_status"),
        "headline_heldout_coverage_90_raw": internal["metrics"][cfg.model_id]["coverage_90_raw"],
        "headline_heldout_coverage_90_calibrated": internal["metrics"][cfg.model_id]["coverage_90_calibrated"],
        "note": (
            "Conformal multiplicative scale fitted on split == calib only "
            "(pairs = calib perturbations x genes). Raw/calibrated coverage on the calib "
            "split and the held-out test coverage are both reported."
        ),
    }
    _write_json(out_dir / "calibration.json", calibration)

    verdict = {
        "expected_outcome": {
            "pds_strictly_beats_mean": doc["verdict"]["checks"].get("pds_strictly_beats_mean"),
            "pds_beats_ridge": doc["verdict"]["checks"].get("pds_beats_ridge"),
            "des_beats_mean": doc["verdict"]["checks"].get("des_beats_mean"),
            "des_beats_ridge": doc["verdict"]["checks"].get("des_beats_ridge"),
            "mae_beats_mean": doc["verdict"]["checks"].get("mae_beats_mean"),
            "mae_beats_ridge": doc["verdict"]["checks"].get("mae_beats_ridge"),
            "stage1_pass": doc["verdict"]["pass"],
        },
        "cell_eval2_verdict": doc["verdict"],
        "internal": {
            "beats_baselines": internal["beats_baselines"],
            "beat_mean": internal["beat_mean"],
            "beat_ridge": internal["beat_ridge"],
            "failing_baselines": internal.get("failing_baselines", []),
            "failing_note": internal.get("failing_note", ""),
        },
    }
    _write_json(out_dir / "verdict.json", verdict)
    return {
        "document": doc,
        "per_perturbation": ce.per_perturbation,
        "aggregate": doc["aggregate"],
        "comparisons": doc["comparisons"],
        "verdict": verdict,
        "internal": internal,
        "calibration": calibration,
        "raw_path": str(raw_path),
    }


# ---------------------------------------------------------------------------
# Stage 2: blind oracle 10-round learning curves
# ---------------------------------------------------------------------------
def _policy_alc_row(line: str, entry: dict[str, Any]) -> dict[str, Any]:
    last = len(entry["rounds"]) - 1
    unc = entry["uncertainty_final"]
    corr = unc["unc_vs_rmse"]
    alt = unc["unc_vs_top100_error"]
    ape = entry["alc_auc_pearson_top100"]
    mae = entry["alc_auc_mae"]
    return {
        "cell_line": line,
        "policy": entry["policy"],
        "label": entry["label"],
        "n_seeds": int(entry["n_seeds"]),
        "alc_auc_pearson_top100_mean": ape["mean"],
        "alc_auc_pearson_top100_ci_low": ape["ci_low"],
        "alc_auc_pearson_top100_ci_high": ape["ci_high"],
        "alc_auc_mae_mean": mae["mean"],
        "alc_auc_mae_ci_low": mae["ci_low"],
        "alc_auc_mae_ci_high": mae["ci_high"],
        "final_round": int(entry["rounds"][last]),
        "final_pearson_top100_mean": entry["pearson_top100"]["mean"][last],
        "final_pearson_top100_ci_low": entry["pearson_top100"]["ci_low"][last],
        "final_pearson_top100_ci_high": entry["pearson_top100"]["ci_high"][last],
        "final_coverage_90_mean": entry["coverage_90_total_by_round"]["mean"][last],
        "final_coverage_90_ci_low": entry["coverage_90_total_by_round"]["ci_low"][last],
        "final_coverage_90_ci_high": entry["coverage_90_total_by_round"]["ci_high"][last],
        "unc_spearman": corr["spearman"],
        "unc_spearman_ci_low": corr["spearman_ci_low"],
        "unc_spearman_ci_high": corr["spearman_ci_high"],
        "unc_spearman_p": corr["spearman_p"],
        "unc_pearson": corr["pearson"],
        "unc_pearson_ci_low": corr["pearson_ci_low"],
        "unc_pearson_ci_high": corr["pearson_ci_high"],
        "alt_top100_error_pearson": alt["pearson"],
        "alt_top100_error_spearman": alt["spearman"],
    }


def build_stage2(cfg: PipelineConfig, out_dir: Path, n_seeds: int = 6) -> dict[str, Any]:
    from .oracle import run_blind_oracle

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_seeds = max(1, int(n_seeds))
    docs: dict[str, dict[str, Any]] = {}
    curve_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    alc_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []

    for line in CELL_LINES:
        doc = run_blind_oracle(cell_line=line, blind_seed=STAGE2_BLIND_SEED, n_seeds=n_seeds)
        docs[line] = doc
        _write_json(out_dir / f"blind_oracle_{line}_seed{STAGE2_BLIND_SEED}_{n_seeds}seeds.json", doc)
        for pol in POLICIES:
            entry = doc["curves"][pol]
            for idx, r in enumerate(entry["rounds"]):
                row: dict[str, Any] = {
                    "cell_line": line,
                    "policy": pol,
                    "label": entry["label"],
                    "round": int(r),
                    "budget": int(entry["budget"][idx]),
                    "n_seeds": int(entry["n_seeds"]),
                }
                for metric in (
                    "pearson_top100",
                    "mae",
                    "rmse",
                    "direction_concordance",
                    "recall_at_1",
                    "target_check",
                    "uncertainty_error_pearson_by_round",
                    "uncertainty_error_spearman_by_round",
                    "coverage_90_total_by_round",
                ):
                    c = entry[metric]
                    row[f"{metric}_mean"] = c["mean"][idx]
                    row[f"{metric}_ci_low"] = c["ci_low"][idx]
                    row[f"{metric}_ci_high"] = c["ci_high"][idx]
                curve_rows.append(row)
            alc_rows.append(_policy_alc_row(line, entry))
        for comp in doc["comparisons"]:
            if comp["metric"] == "alc_auc_pearson_top100":
                comp_rows.append(
                    {
                        "cell_line": line,
                        "policy": comp["policy"],
                        "baseline": comp["baseline"],
                        "metric": comp["metric"],
                        "delta": comp["delta"],
                        "ci_low": comp["ci_low"],
                        "ci_high": comp["ci_high"],
                        "improved": comp["improved"],
                        "strictly_greater": comp["strictly_greater"],
                        "per_seed_delta": _join_floats(comp["per_seed_delta"]),
                    }
                )
            else:
                for idx, r in enumerate(comp["rounds"]):
                    delta_rows.append(
                        {
                            "cell_line": line,
                            "policy": comp["policy"],
                            "baseline": comp["baseline"],
                            "round": int(r),
                            "delta_mean": comp["delta_mean"][idx],
                            "delta_ci_low": comp["delta_ci_low"][idx],
                            "delta_ci_high": comp["delta_ci_high"][idx],
                        }
                    )

    _write_csv(out_dir / "learning_curves.csv", curve_rows)
    _write_csv(out_dir / "pairwise_round_delta.csv", delta_rows)
    _write_csv(out_dir / "alc_auc_summary.csv", alc_rows)
    _write_csv(out_dir / "comparisons.csv", comp_rows)
    verdicts = {line: docs[line]["verdict"] for line in CELL_LINES}
    verdicts["overall"] = {
        "blind_seed": STAGE2_BLIND_SEED,
        "n_seeds": n_seeds,
        "stage2_pass_both_lines": all(verdicts[l]["stage2_pass"] for l in CELL_LINES),
        "uncertainty_pass_both_lines": all(verdicts[l]["uncertainty_pass"] for l in CELL_LINES),
        "pass_both_lines": all(verdicts[l]["pass"] for l in CELL_LINES),
        "note": "Oracle is a deterministic synthetic Perturb-seq screen per (cell_line, blind_seed); not real K562/RPE1 measurements.",
    }
    _write_json(out_dir / "verdicts.json", verdicts)
    return {
        "docs": docs,
        "verdicts": verdicts,
        "curve_rows": curve_rows,
        "alc_rows": alc_rows,
        "comparison_rows": comp_rows,
        "delta_rows": delta_rows,
    }


# ---------------------------------------------------------------------------
# Uncertainty calibration
# ---------------------------------------------------------------------------
def build_uncertainty(stage2_docs: dict[str, dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_rows: list[dict[str, Any]] = []
    round_rows: list[dict[str, Any]] = []
    point_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"primary_metric": "Spearman(per-probe RMS posterior SD, per-probe RMSE) at final round (round 10)", "cell_lines": {}}

    for line in CELL_LINES:
        doc = stage2_docs[line]
        seeds = list(doc["oracle"]["blind_seeds"])
        lines_summary: dict[str, Any] = {}
        for pol in POLICIES:
            entry = doc["curves"][pol]
            corr = entry["uncertainty_final"]["unc_vs_rmse"]
            alt = entry["uncertainty_final"]["unc_vs_top100_error"]
            last = len(entry["rounds"]) - 1
            cov = entry["coverage_90_total_by_round"]
            row = {
                "cell_line": line,
                "policy": pol,
                "n": int(corr["n"]),
                "pearson": corr["pearson"],
                "pearson_ci_low": corr["pearson_ci_low"],
                "pearson_ci_high": corr["pearson_ci_high"],
                "pearson_p": corr["pearson_p"],
                "spearman": corr["spearman"],
                "spearman_ci_low": corr["spearman_ci_low"],
                "spearman_ci_high": corr["spearman_ci_high"],
                "spearman_p": corr["spearman_p"],
                "per_seed_pearson": _join_floats(corr["per_seed_pearson"]),
                "per_seed_spearman": _join_floats(corr["per_seed_spearman"]),
                "alt_top100_error_pearson": alt["pearson"],
                "alt_top100_error_spearman": alt["spearman"],
                "alt_top100_error_spearman_ci_low": alt["spearman_ci_low"],
                "alt_top100_error_spearman_ci_high": alt["spearman_ci_high"],
                "alt_top100_error_spearman_p": alt["spearman_p"],
                "coverage_90_final_mean": cov["mean"][last],
                "coverage_90_final_ci_low": cov["ci_low"][last],
                "coverage_90_final_ci_high": cov["ci_high"][last],
                "tracks_error_positive": bool(corr["spearman"] > 0),
                "tracks_error_ci95": bool(corr["spearman"] > 0 and corr["spearman_ci_low"] > 0),
            }
            cal_rows.append(row)
            lines_summary[pol] = {
                key: row[key]
                for key in (
                    "n", "spearman", "spearman_ci_low", "spearman_ci_high", "spearman_p",
                    "pearson", "pearson_ci_low", "pearson_ci_high", "per_seed_spearman",
                    "alt_top100_error_pearson", "alt_top100_error_spearman",
                    "coverage_90_final_mean", "coverage_90_final_ci_low", "coverage_90_final_ci_high",
                    "tracks_error_positive", "tracks_error_ci95",
                )
            }
            for idx, r in enumerate(entry["rounds"]):
                round_rows.append(
                    {
                        "cell_line": line,
                        "policy": pol,
                        "round": int(r),
                        "unc_error_pearson_mean": entry["uncertainty_error_pearson_by_round"]["mean"][idx],
                        "unc_error_pearson_ci_low": entry["uncertainty_error_pearson_by_round"]["ci_low"][idx],
                        "unc_error_pearson_ci_high": entry["uncertainty_error_pearson_by_round"]["ci_high"][idx],
                        "unc_error_spearman_mean": entry["uncertainty_error_spearman_by_round"]["mean"][idx],
                        "unc_error_spearman_ci_low": entry["uncertainty_error_spearman_by_round"]["ci_low"][idx],
                        "unc_error_spearman_ci_high": entry["uncertainty_error_spearman_by_round"]["ci_high"][idx],
                        "coverage_90_mean": cov["mean"][idx],
                        "coverage_90_ci_low": cov["ci_low"][idx],
                        "coverage_90_ci_high": cov["ci_high"][idx],
                    }
                )
            unc_lists = entry["uncertainty_final"]["per_seed_final_unc"]
            rmse_lists = entry["uncertainty_final"]["per_seed_final_rmse"]
            for si in range(len(unc_lists)):
                for pi in range(len(unc_lists[si])):
                    point_rows.append(
                        {
                            "cell_line": line,
                            "policy": pol,
                            "seed_index": si,
                            "blind_seed": int(seeds[si]),
                            "probe_index": pi,
                            "predicted_uncertainty_rms_sd": unc_lists[si][pi],
                            "actual_rmse": rmse_lists[si][pi],
                        }
                    )
        summary["cell_lines"][line] = {
            "uncertainty_pass": bool(doc["verdict"]["uncertainty_pass"]),
            "policies": lines_summary,
        }

    _write_csv(out_dir / "uncertainty_calibration.csv", cal_rows)
    _write_csv(out_dir / "uncertainty_by_round.csv", round_rows)
    _write_csv(out_dir / "uncertainty_vs_error_points.csv", point_rows)
    _write_json(out_dir / "uncertainty_summary.json", summary)
    return {"summary": summary, "calibration_rows": cal_rows, "round_rows": round_rows, "point_rows": point_rows}


# ---------------------------------------------------------------------------
# Unseen blind seeds + cell-line swap
# ---------------------------------------------------------------------------
def _oracle_run_row(doc: dict[str, Any]) -> dict[str, Any]:
    oracle = doc["oracle"]
    verdict = doc["verdict"]
    entry = doc["curves"]["adaptive"]
    corr = entry["uncertainty_final"]["unc_vs_rmse"]
    last = len(entry["rounds"]) - 1
    wins = list(verdict["checks"]["beats_random_rounds"])
    return {
        "cell_line": oracle["cell_line"],
        "blind_seed": int(oracle["blind_seed"]),
        "n_seeds": int(oracle["n_seeds"]),
        "blind_seeds": _join_ints(oracle["blind_seeds"]),
        "generative_seed": int(oracle["generative_seed"]),
        "network_seed": int(oracle["network_seed"]),
        "synthetic": bool(oracle["synthetic"]),
        "note": oracle["note"],
        "n_probe": int(oracle["n_probe"]),
        "n_init": int(oracle["n_init"]),
        "n_candidates": int(oracle["n_candidates"]),
        "rounds": int(oracle["rounds"]),
        "batch_size": int(oracle["batch_size"]),
        "adaptive_alc": verdict["adaptive_alc"],
        "random_alc": verdict["random_alc"],
        "linear_alc": verdict["linear_alc"],
        "adaptive_minus_random": verdict["adaptive_minus_random"],
        "adaptive_minus_random_ci_low": verdict["adaptive_minus_random_ci"][0],
        "adaptive_minus_random_ci_high": verdict["adaptive_minus_random_ci"][1],
        "adaptive_minus_linear": verdict["adaptive_minus_linear"],
        "adaptive_minus_linear_ci_low": verdict["adaptive_minus_linear_ci"][0],
        "adaptive_minus_linear_ci_high": verdict["adaptive_minus_linear_ci"][1],
        "adaptive_beats_random_strict": bool(verdict["checks"]["alc_auc_strictly_beats_random"]),
        "adaptive_beats_random_ci95": bool(verdict["checks"]["alc_auc_beats_random_ci95"]),
        "adaptive_beats_linear_strict": bool(verdict["checks"]["alc_auc_strictly_beats_linear"]),
        "beats_random_rounds": _join_ints(wins),
        "n_round_wins": len(wins),
        "uncertainty_spearman": corr["spearman"],
        "uncertainty_spearman_ci_low": corr["spearman_ci_low"],
        "uncertainty_spearman_ci_high": corr["spearman_ci_high"],
        "uncertainty_pearson": corr["pearson"],
        "coverage_90_final": entry["coverage_90_total_by_round"]["mean"][last],
        "stage2_pass": bool(verdict["stage2_pass"]),
        "uncertainty_pass": bool(verdict["uncertainty_pass"]),
        "pass": bool(verdict["pass"]),
        "runtime_sec": float(doc.get("runtime_sec", 0.0)),
    }


def build_unseen_oracle(
    cfg: PipelineConfig,
    out_dir: Path,
    stage2_docs: dict[str, dict[str, Any]],
    unseen_seeds: tuple[int, ...] = DEFAULT_UNSEEN_SEEDS,
) -> dict[str, Any]:
    from .oracle import run_blind_oracle

    out_dir = Path(out_dir)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for line in CELL_LINES:
        for seed in unseen_seeds:
            doc = run_blind_oracle(cell_line=line, blind_seed=int(seed), n_seeds=1)
            _write_json(runs_dir / f"{line}_seed{int(seed)}.json", doc)
            rows.append(_oracle_run_row(doc))

    _write_csv(out_dir / "unseen_blind_seeds.csv", rows)

    main_rows = {line: _oracle_run_row(stage2_docs[line]) for line in CELL_LINES}
    fresh_by_key = {(r["cell_line"], r["blind_seed"]): r for r in rows}
    swap_rows: list[dict[str, Any]] = []
    for seed in (STAGE2_BLIND_SEED, *unseen_seeds):
        k = main_rows["K562"] if seed == STAGE2_BLIND_SEED else fresh_by_key[("K562", int(seed))]
        r = main_rows["RPE1"] if seed == STAGE2_BLIND_SEED else fresh_by_key[("RPE1", int(seed))]
        swap_rows.append(
            {
                "blind_seed": int(seed),
                "n_seeds": k["n_seeds"],
                "K562_generative_seed": k["generative_seed"],
                "RPE1_generative_seed": r["generative_seed"],
                "generative_seeds_differ": k["generative_seed"] != r["generative_seed"],
                "K562_network_seed": k["network_seed"],
                "RPE1_network_seed": r["network_seed"],
                "network_seeds_differ": k["network_seed"] != r["network_seed"],
                "K562_adaptive_alc": k["adaptive_alc"],
                "RPE1_adaptive_alc": r["adaptive_alc"],
                "K562_adaptive_minus_random": k["adaptive_minus_random"],
                "RPE1_adaptive_minus_random": r["adaptive_minus_random"],
                "K562_uncertainty_spearman": k["uncertainty_spearman"],
                "RPE1_uncertainty_spearman": r["uncertainty_spearman"],
                "K562_stage2_pass": k["stage2_pass"],
                "RPE1_stage2_pass": r["stage2_pass"],
                "K562_uncertainty_pass": k["uncertainty_pass"],
                "RPE1_uncertainty_pass": r["uncertainty_pass"],
                "K562_pass": k["pass"],
                "RPE1_pass": r["pass"],
            }
        )
    _write_csv(out_dir / "cell_line_swap.csv", swap_rows)

    summary = {
        "unseen_seeds": list(map(int, unseen_seeds)),
        "fresh_single_seed_runs": len(rows),
        "fresh_pass_count": int(sum(1 for r in rows if r["pass"])),
        "fresh_stage2_pass_count": int(sum(1 for r in rows if r["stage2_pass"])),
        "fresh_uncertainty_pass_count": int(sum(1 for r in rows if r["uncertainty_pass"])),
        "fresh_adaptive_beats_random_strict_count": int(sum(1 for r in rows if r["adaptive_beats_random_strict"])),
        "fresh_adaptive_beats_random_ci95_count": int(sum(1 for r in rows if r["adaptive_beats_random_ci95"])),
        "per_cell_line": {
            line: {
                "n_runs": sum(1 for r in rows if r["cell_line"] == line),
                "pass_count": sum(1 for r in rows if r["cell_line"] == line and r["pass"]),
                "stage2_pass_count": sum(1 for r in rows if r["cell_line"] == line and r["stage2_pass"]),
                "uncertainty_pass_count": sum(1 for r in rows if r["cell_line"] == line and r["uncertainty_pass"]),
                "adaptive_beats_random_strict_count": sum(
                    1 for r in rows if r["cell_line"] == line and r["adaptive_beats_random_strict"]
                ),
            }
            for line in CELL_LINES
        },
        "cell_line_swap_all_screens_differ": bool(
            all(r["generative_seeds_differ"] and r["network_seeds_differ"] for r in swap_rows)
        ),
        "note": (
            "Single fresh blind seeds are noisy: every run is reported (no cherry-picking). "
            "The official Stage-2 verdict uses the pre-declared multi-seed blind_seed=2026 "
            "protocol (n_seeds replicates blind_seed + 7919*k). Oracle screens are synthetic."
        ),
        "rows": rows,
        "swap_rows": swap_rows,
    }
    _write_json(out_dir / "unseen_runs.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Ablations (Stage 1 in memory; Stage 2 custom adaptive loop)
# ---------------------------------------------------------------------------
def _run_adaptive_variant(
    cell_line: str,
    blind_seed: int,
    n_seeds: int,
    alpha: float,
    weight_by_effect: bool,
) -> tuple[np.ndarray, np.ndarray]:
    from .oracle import OracleSpec, PosteriorRidge, _probe_eval, _select_adaptive, get_oracle_dataset

    spec = OracleSpec(alpha=float(alpha))
    rounds, batch = spec.rounds, spec.batch_size
    curves = np.zeros((n_seeds, rounds + 1), dtype=np.float64)
    for si in range(n_seeds):
        seed_k = int(blind_seed + 7919 * si)
        od = get_oracle_dataset(cell_line, seed_k, spec, cache=True)
        n_pert, n_genes, _ = od.X.shape
        x_aug = np.concatenate(
            [od.X, np.ones((n_pert, n_genes, 1), dtype=np.float32)], axis=-1
        )
        probe_idx = od.probe_idx
        probe_obs = od.delta[probe_idx]
        probe_targets = od.target_gene_ids[probe_idx]
        observed = [int(i) for i in od.init_idx]
        cand = np.asarray(od.cand_idx, dtype=np.int64)
        for r in range(rounds + 1):
            surrogate = PosteriorRidge(alpha=spec.alpha).fit(x_aug[observed], od.delta[observed])
            pred = surrogate.predict(x_aug[probe_idx])
            ev = _probe_eval(pred, probe_obs, probe_targets, spec.top_k_primary)
            curves[si, r] = ev["pearson_top100_mean"]
            if r == rounds:
                break
            k = min(batch, len(cand))
            picked = _select_adaptive(
                surrogate,
                x_aug,
                cand,
                probe_idx,
                k,
                probe_pred_mean=pred["mean"] if weight_by_effect else None,
            )
            picked_set = set(int(p) for p in picked)
            observed = observed + [int(p) for p in picked]
            cand = np.asarray([int(c) for c in cand if int(c) not in picked_set], dtype=np.int64)
    return curves, curves[:, 1:].mean(axis=1)


def build_ablations(
    cfg: PipelineConfig,
    dataset: DatasetArtifacts,
    out_dir: Path,
    stage2_result: dict[str, Any],
    n_seeds: int = 6,
) -> dict[str, Any]:
    from .cell_eval2_eval import DEFAULT_COMMON_SEED, evaluate_with_cell_eval2
    from .oracle import OracleSpec, _curve_ci, _scalar_ci
    from .train import train_headline_and_baselines

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_seeds = max(1, int(n_seeds))

    # ---------------- Stage 1 ablations ----------------
    stage1_variants = [
        ("production", {}, "Production headline: structural prior + residual ensemble (MSE + InfoNCE + sign)"),
        ("no_residual_prior", {"residual_prior": False}, "No structural prior (direct pair MLP, same losses)"),
        ("no_contrastive", {"lambda_nce": 0.0}, "MSE + sign only (InfoNCE contrastive term removed)"),
        ("no_sign", {"lambda_sign": 0.0}, "MSE + InfoNCE only (sign-agreement term removed)"),
        ("only_mse", {"lambda_nce": 0.0, "lambda_sign": 0.0}, "MSE only (both auxiliary terms removed)"),
    ]
    stored_model_info = json.loads(
        (cfg.artifact_dir / "models" / cfg.model_id / "model.json").read_text(encoding="utf-8")
    )
    outcomes: dict[str, Any] = {}
    internal_rows: list[dict[str, Any]] = []
    ce_preds: dict[str, np.ndarray] = {}
    baselines_added = False
    for name, overrides, desc in stage1_variants:
        vcfg = replace(cfg, **overrides)
        outcome = train_headline_and_baselines(dataset, vcfg)
        outcomes[name] = outcome
        mdoc = outcome.metrics_document
        hm = mdoc["metrics"][cfg.model_id]
        internal_rows.append(
            {
                "variant": name,
                "description": desc,
                "residual_prior": bool(vcfg.residual_prior),
                "lambda_nce": float(vcfg.lambda_nce),
                "lambda_sign": float(vcfg.lambda_sign),
                "internal_pearson_top100_mean": hm["pearson_top100"]["mean"],
                "internal_pearson_top100_ci_low": hm["pearson_top100"]["ci_low"],
                "internal_pearson_top100_ci_high": hm["pearson_top100"]["ci_high"],
                "internal_pearson_top500_mean": hm["pearson_top500"]["mean"],
                "internal_direction_concordance_mean": hm["direction_concordance"]["mean"],
                "internal_recall_at_1_mean": hm["recall_at_1"]["mean"],
                "internal_recall_at_5_mean": hm["recall_at_5"]["mean"],
                "internal_coverage_90_raw_mean": hm["coverage_90_raw"]["mean"],
                "internal_coverage_90_calibrated_mean": hm["coverage_90_calibrated"]["mean"],
                "internal_beats_baselines": bool(mdoc["beats_baselines"]),
                "internal_beat_mean": bool(mdoc["beat_mean"]),
                "internal_beat_ridge": bool(mdoc["beat_ridge"]),
                "calibration_scale": float(outcome.calibration.scale),
                "checkpoint_hash": outcome.checkpoint_hash,
                "matches_stored_checkpoint": bool(
                    outcome.checkpoint_hash == stored_model_info.get("checkpoint_hash")
                ),
            }
        )
        ce_preds[f"ablation_{name}"] = np.asarray(
            outcome.predictions[cfg.model_id]["mean"], dtype=np.float64
        )
        if not baselines_added:
            ce_preds["baseline_mean"] = np.asarray(
                outcome.predictions["baseline_mean"]["mean"], dtype=np.float64
            )
            ce_preds["baseline_ridge"] = np.asarray(
                outcome.predictions["baseline_ridge"]["mean"], dtype=np.float64
            )
            baselines_added = True

    raw_path = cfg.raw_dir / f"{cfg.dataset_id}.h5ad"
    ce = evaluate_with_cell_eval2(
        dataset,
        ce_preds,
        raw_path,
        headline_model="ablation_production",
        baseline_models=("baseline_mean", "baseline_ridge"),
        common_seed=DEFAULT_COMMON_SEED,
        cfg_seed=cfg.seed,
        metrics=(
            "pds_l1",
            "pds_l2",
            "pds_cosine",
            "de_wilcoxon_overlap",
            "de_wilcoxon_precision",
            "expr_mae",
            "delta_mae",
            "delta_pearson",
        ),
    )
    agg = ce.document["aggregate"]
    per = ce.per_perturbation

    def _series(model_id: str, metric: str) -> pd.Series:
        sub = per[(per["model_id"] == model_id) & (per["metric"] == metric)]
        return sub.set_index("perturbation")["value"].reindex(ce.document["perturbations"])

    metric_seed = {"pds_l1": 0, "de_wilcoxon_overlap": 1, "expr_mae": 2}
    ce_comp_rows: list[dict[str, Any]] = []
    merged_rows: list[dict[str, Any]] = []
    internal_by_variant = {r["variant"]: r for r in internal_rows}
    for name, overrides, desc in stage1_variants:
        mid = f"ablation_{name}"
        a = agg[mid]
        row: dict[str, Any] = {
            **internal_by_variant[name],
            "ce_pds_l1": a.get("pds_l1"),
            "ce_pds_l2": a.get("pds_l2"),
            "ce_pds_cosine": a.get("pds_cosine"),
            "ce_de_wilcoxon_overlap": a.get("de_wilcoxon_overlap"),
            "ce_de_wilcoxon_precision": a.get("de_wilcoxon_precision"),
            "ce_expr_mae": a.get("expr_mae"),
            "ce_delta_mae": a.get("delta_mae"),
            "ce_delta_pearson": a.get("delta_pearson"),
        }
        for base in ("baseline_mean", "baseline_ridge"):
            for metric in ("pds_l1", "de_wilcoxon_overlap", "expr_mae"):
                av = _series(mid, metric).to_numpy(dtype=float)
                bv = _series(base, metric).to_numpy(dtype=float)
                mask = np.isfinite(av) & np.isfinite(bv)
                ci = paired_bootstrap_ci(
                    av[mask], bv[mask], n_boot=cfg.bootstrap_n, seed=cfg.seed + 900 + metric_seed[metric]
                )
                higher_better = metric in ("pds_l1", "de_wilcoxon_overlap")
                improved = bool(ci["ci_low"] > 0) if higher_better else bool(ci["ci_high"] < 0)
                row[f"ce_{metric}_minus_{base}"] = ci["mean"]
                row[f"ce_{metric}_minus_{base}_ci_low"] = ci["ci_low"]
                row[f"ce_{metric}_minus_{base}_ci_high"] = ci["ci_high"]
                row[f"ce_{metric}_improved_{base}_ci95"] = improved
                ce_comp_rows.append(
                    {
                        "variant": name,
                        "metric": metric,
                        "baseline": base,
                        "delta": ci["mean"],
                        "ci_low": ci["ci_low"],
                        "ci_high": ci["ci_high"],
                        "higher_is_better": higher_better,
                        "improved_with_95ci": improved,
                    }
                )
        bm, br = agg["baseline_mean"], agg["baseline_ridge"]
        checks = {
            "pds_strictly_beats_mean": bool(a["pds_l1"] > bm["pds_l1"]),
            "pds_beats_ridge": bool(a["pds_l1"] > br["pds_l1"]),
            "des_beats_mean": bool(a["de_wilcoxon_overlap"] > bm["de_wilcoxon_overlap"]),
            "des_beats_ridge": bool(a["de_wilcoxon_overlap"] > br["de_wilcoxon_overlap"]),
            "mae_beats_mean": bool(a["expr_mae"] < bm["expr_mae"]),
            "mae_beats_ridge": bool(a["expr_mae"] < br["expr_mae"]),
        }
        row.update({f"ce_{k}": v for k, v in checks.items()})
        row["ce_stage1_pass"] = bool(
            checks["pds_strictly_beats_mean"]
            and checks["pds_beats_ridge"]
            and checks["des_beats_ridge"]
            and checks["mae_beats_ridge"]
        )
        merged_rows.append(row)

    stage1_df = pd.DataFrame(merged_rows)
    stage1_df.to_csv(out_dir / "stage1_ablations.csv", index=False)
    _write_csv(out_dir / "stage1_ablation_comparisons.csv", ce_comp_rows)
    ce_agg_rows = []
    for mid, metrics in agg.items():
        r = {"model_id": mid}
        r.update(metrics)
        ce_agg_rows.append(r)
    pd.DataFrame(ce_agg_rows).to_csv(out_dir / "stage1_cell_eval2_aggregate.csv", index=False)
    stage1_json = {
        "note": "All variants trained in memory on the identical split; stored artifacts were not modified.",
        "stored_headline_checkpoint_hash": stored_model_info.get("checkpoint_hash"),
        "production_matches_stored_checkpoint": bool(
            internal_by_variant["production"]["matches_stored_checkpoint"]
        ),
        "cell_eval2": {
            "engine": ce.document["engine"],
            "protocol": ce.document["protocol"],
            "verdict_production": ce.document["verdict"],
        },
        "rows": merged_rows,
        "comparisons": ce_comp_rows,
        "aggregate": agg,
    }
    _write_json(out_dir / "stage1_ablations.json", stage1_json)

    # ---------------- Stage 2 acquisition ablations ----------------
    spec = OracleSpec()
    stage2_rows: list[dict[str, Any]] = []
    stage2_curve_rows: list[dict[str, Any]] = []
    prod_matches: dict[str, bool] = {}

    for li, line in enumerate(CELL_LINES):
        doc = stage2_result["docs"][line]
        comps = doc["comparisons"]

        def _scalar(pol: str, base: str) -> dict[str, Any]:
            return next(
                c for c in comps
                if c["policy"] == pol and c["baseline"] == base and c["metric"] == "alc_auc_pearson_top100"
            )

        ar = _scalar("adaptive", "random")
        al = _scalar("adaptive", "linear")
        rl = _scalar("random", "linear")
        rand_ci = doc["curves"]["random"]["alc_auc_pearson_top100"]
        lin_ci = doc["curves"]["linear"]["alc_auc_pearson_top100"]

        prod_curves: np.ndarray | None = None
        prod_alc: np.ndarray | None = None
        variants = [
            ("adaptive_production", 3.0, True, "Effect-weighted transductive V-optimal (production)"),
            ("adaptive_sigma2_only", 3.0, False, "V-optimal without probe-response effect weighting (sigma^2 only)"),
            ("adaptive_alpha_1", 1.0, True, "Effect-weighted V-optimal, ridge alpha=1.0"),
            ("adaptive_alpha_10", 10.0, True, "Effect-weighted V-optimal, ridge alpha=10.0"),
        ]
        for vi, (name, alpha, weighted, desc) in enumerate(variants):
            curves, alc = _run_adaptive_variant(line, STAGE2_BLIND_SEED, n_seeds, alpha, weighted)
            if name == "adaptive_production":
                prod_curves, prod_alc = curves, alc
            seed_ci = 4100 + 17 * vi + (0 if line == "K562" else 3)
            alc_ci = _scalar_ci(alc, spec.n_boot, seed_ci)
            d_rand = _scalar_ci(alc - (prod_alc - ar["per_seed_delta"]), spec.n_boot, seed_ci + 1)
            d_lin = _scalar_ci(alc - (prod_alc - al["per_seed_delta"]), spec.n_boot, seed_ci + 2)
            stage2_rows.append(
                {
                    "cell_line": line,
                    "variant": name,
                    "kind": "adaptive_variant",
                    "description": desc,
                    "alpha": alpha,
                    "effect_weighted": weighted,
                    "n_seeds": n_seeds,
                    "alc_auc_mean": alc_ci["mean"],
                    "alc_auc_ci_low": alc_ci["ci_low"],
                    "alc_auc_ci_high": alc_ci["ci_high"],
                    "final_round_pearson_mean": float(curves[:, -1].mean()),
                    "delta_vs_random_mean": d_rand["mean"],
                    "delta_vs_random_ci_low": d_rand["ci_low"],
                    "delta_vs_random_ci_high": d_rand["ci_high"],
                    "improved_vs_random": bool(d_rand["ci_low"] > 0 and d_rand["mean"] > 0),
                    "delta_vs_linear_mean": d_lin["mean"],
                    "delta_vs_linear_ci_low": d_lin["ci_low"],
                    "delta_vs_linear_ci_high": d_lin["ci_high"],
                    "improved_vs_linear": bool(d_lin["ci_low"] > 0 and d_lin["mean"] > 0),
                }
            )
            curve_ci = _curve_ci(curves, spec.n_boot, seed_ci + 10)
            for r in range(curves.shape[1]):
                stage2_curve_rows.append(
                    {
                        "cell_line": line,
                        "variant": name,
                        "round": r,
                        "pearson_mean": curve_ci["mean"][r],
                        "pearson_ci_low": curve_ci["ci_low"][r],
                        "pearson_ci_high": curve_ci["ci_high"][r],
                    }
                )

        # consistency: production ablation == official stage-2 adaptive curve
        doc_curve = doc["curves"]["adaptive"]["pearson_top100"]["mean"]
        prod_match = bool(
            prod_curves is not None
            and np.max(np.abs(prod_curves.mean(axis=0) - np.asarray(doc_curve, dtype=np.float64))) <= 1e-9
            and abs(float(prod_alc.mean()) - float(doc["verdict"]["adaptive_alc"])) <= 1e-9
        )
        prod_matches[line] = prod_match

        # baseline reference rows + curves copied from the official stage-2 run
        for pol, label, ci_info in (
            ("random", "Uniform random acquisition (baseline)", rand_ci),
            ("linear", "Ridge-linear greedy expected effect (baseline)", lin_ci),
        ):
            if pol == "random":
                # ar = adaptive - random, al = adaptive - linear  =>  random - linear = al - ar
                dr = {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
                dl = _scalar_ci(np.asarray(al["per_seed_delta"]) - np.asarray(ar["per_seed_delta"]), spec.n_boot, 4200)
                dl_improved = bool(dl["ci_low"] > 0 and dl["mean"] > 0)
            else:
                # linear - random = ar - al
                dr = _scalar_ci(np.asarray(ar["per_seed_delta"]) - np.asarray(al["per_seed_delta"]), spec.n_boot, 4210)
                dl = {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
                dl_improved = False
            stage2_rows.append(
                {
                    "cell_line": line,
                    "variant": f"{pol}_baseline",
                    "kind": "baseline",
                    "description": label,
                    "alpha": None,
                    "effect_weighted": False,
                    "n_seeds": n_seeds,
                    "alc_auc_mean": ci_info["mean"],
                    "alc_auc_ci_low": ci_info["ci_low"],
                    "alc_auc_ci_high": ci_info["ci_high"],
                    "final_round_pearson_mean": doc["curves"][pol]["pearson_top100"]["mean"][-1],
                    "delta_vs_random_mean": dr["mean"],
                    "delta_vs_random_ci_low": dr["ci_low"],
                    "delta_vs_random_ci_high": dr["ci_high"],
                    "improved_vs_random": bool(dr["ci_low"] > 0 and dr["mean"] > 0),
                    "delta_vs_linear_mean": dl["mean"],
                    "delta_vs_linear_ci_low": dl["ci_low"],
                    "delta_vs_linear_ci_high": dl["ci_high"],
                    "improved_vs_linear": dl_improved,
                }
            )
            entry = doc["curves"][pol]
            curve = entry["pearson_top100"]
            for r_idx, r in enumerate(entry["rounds"]):
                stage2_curve_rows.append(
                    {
                        "cell_line": line,
                        "variant": f"{pol}_baseline",
                        "round": int(r),
                        "pearson_mean": curve["mean"][r_idx],
                        "pearson_ci_low": curve["ci_low"][r_idx],
                        "pearson_ci_high": curve["ci_high"][r_idx],
                    }
                )

    _write_csv(out_dir / "stage2_ablations.csv", stage2_rows)
    _write_csv(out_dir / "stage2_ablation_curves.csv", stage2_curve_rows)
    stage2_json = {
        "note": "Adaptive-only custom loops reuse oracle internals; baselines are copied from the official Stage-2 run.",
        "blind_seed": STAGE2_BLIND_SEED,
        "n_seeds": n_seeds,
        "production_matches_official_stage2": prod_matches,
        "rows": stage2_rows,
    }
    _write_json(out_dir / "stage2_ablations.json", stage2_json)

    return {
        "stage1_rows": merged_rows,
        "stage1_comparisons": ce_comp_rows,
        "stage1_json": stage1_json,
        "stage2_rows": stage2_rows,
        "stage2_curves": stage2_curve_rows,
        "stage2_json": stage2_json,
        "production_matches_stored": stage1_json["production_matches_stored_checkpoint"],
        "stage2_production_matches_official": prod_matches,
    }


# ---------------------------------------------------------------------------
# Correctness checks
# ---------------------------------------------------------------------------
def _audit_oracle_protocol(line: str, blind_seed: int) -> dict[str, Any]:
    from .oracle import (
        OracleSpec,
        PosteriorRidge,
        _derive_seed,
        _select_adaptive,
        _select_linear,
        _select_random,
        get_oracle_dataset,
    )

    spec = OracleSpec()
    od = get_oracle_dataset(line, blind_seed, spec, cache=True)
    probe = set(int(i) for i in od.probe_idx)
    init = set(int(i) for i in od.init_idx)
    cand0 = set(int(i) for i in od.cand_idx)
    checks = {
        "split_disjoint": len(probe & init) == 0 and len(probe & cand0) == 0 and len(init & cand0) == 0,
        "split_covers_all": len(probe | init | cand0) == spec.n_perturbations,
        "sizes_ok": len(probe) == spec.n_probe
        and len(init) == spec.n_init
        and len(cand0) == spec.n_perturbations - spec.n_probe - spec.n_init,
        "budget_fits_pool": len(cand0) >= spec.rounds * spec.batch_size,
    }
    n_pert, n_genes, _ = od.X.shape
    x_aug = np.concatenate(
        [od.X, np.ones((n_pert, n_genes, 1), dtype=np.float32)], axis=-1
    )
    policy_audit: dict[str, Any] = {}
    for pol in POLICIES:
        rng_pol = np.random.default_rng(
            _derive_seed("virtualcell-oracle-policy:v1", pol, line, blind_seed)
        )
        observed = [int(i) for i in od.init_idx]
        remaining = np.asarray(od.cand_idx, dtype=np.int64)
        picked_sizes: list[int] = []
        probe_touched = False
        duplicate = False
        from_cand_only = True
        for _ in range(spec.rounds):
            surrogate = PosteriorRidge(alpha=spec.alpha).fit(x_aug[observed], od.delta[observed])
            pred = surrogate.predict(x_aug[od.probe_idx])
            k = min(spec.batch_size, len(remaining))
            if pol == "adaptive":
                picked = _select_adaptive(
                    surrogate, x_aug, remaining, od.probe_idx, k, probe_pred_mean=pred["mean"]
                )
            elif pol == "random":
                picked = _select_random(remaining, k, rng_pol)
            else:
                picked = _select_linear(surrogate, x_aug, remaining, k)
            picked_i = [int(p) for p in picked]
            picked_set = set(picked_i)
            picked_sizes.append(len(picked_i))
            if picked_set & probe:
                probe_touched = True
            if (picked_set & set(observed)) or len(picked_set) != len(picked_i):
                duplicate = True
            if not picked_set.issubset(set(int(c) for c in remaining)):
                from_cand_only = False
            observed.extend(picked_i)
            remaining = np.asarray(
                [int(c) for c in remaining if int(c) not in picked_set], dtype=np.int64
            )
        policy_audit[pol] = {
            "batch_sizes": picked_sizes,
            "all_batches_full": all(s == spec.batch_size for s in picked_sizes),
            "probe_never_selected": not probe_touched,
            "no_duplicates_or_init_reselection": not duplicate,
            "picks_from_candidates_only": from_cand_only,
            "final_observed": len(observed),
            "remaining_candidates": int(len(remaining)),
        }
    checks["policy_batches_full"] = all(p["all_batches_full"] for p in policy_audit.values())
    checks["policy_probe_never_selected"] = all(p["probe_never_selected"] for p in policy_audit.values())
    checks["policy_no_duplicates"] = all(
        p["no_duplicates_or_init_reselection"] for p in policy_audit.values()
    )
    checks["policy_picks_from_candidates"] = all(
        p["picks_from_candidates_only"] for p in policy_audit.values()
    )
    expected_final = spec.n_init + spec.rounds * spec.batch_size
    checks["policy_budget_exhausts_pool"] = all(
        p["final_observed"] == expected_final and p["remaining_candidates"] == 0
        for p in policy_audit.values()
    )
    return {
        "cell_line": line,
        "blind_seed": blind_seed,
        "checks": checks,
        "policy_audit": policy_audit,
        "all_passed": bool(all(checks.values())),
    }


def _strip_runtime(doc: dict[str, Any]) -> dict[str, Any]:
    copy = {k: v for k, v in doc.items() if k != "runtime_sec"}
    return copy


def build_correctness_check(
    cfg: PipelineConfig,
    dataset: DatasetArtifacts,
    out_dir: Path,
    stage1: dict[str, Any],
    stage2: dict[str, Any],
    uncertainty: dict[str, Any],
    unseen: dict[str, Any],
    ablations: dict[str, Any] | None,
    gene_summary: dict[str, Any],
    *,
    oracle_protocol_audit: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    from .oracle import OracleSpec, run_blind_oracle
    from .train import _state_content_hash
    from .gene_activity import RESPONDER_THRESHOLD

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []

    def add(check_id: str, category: str, description: str, passed: bool, evidence: Any) -> None:
        checks.append(
            {
                "check_id": check_id,
                "category": category,
                "description": description,
                "passed": bool(passed),
                "evidence": evidence,
            }
        )

    # ---------------- Stage 1 ----------------
    agg = stage1["aggregate"]
    hm, bm, br, bk = agg[cfg.model_id], agg["baseline_mean"], agg["baseline_ridge"], agg["baseline_knn"]
    comps = stage1["comparisons"]

    def comp(base: str, metric: str) -> dict[str, Any]:
        return next(c for c in comps if c["baseline"] == base and c["metric"] == metric)

    c_pds_mean = comp("baseline_mean", "pds_l1")
    c_pds_ridge = comp("baseline_ridge", "pds_l1")
    c_des_mean = comp("baseline_mean", "de_wilcoxon_overlap")
    c_des_ridge = comp("baseline_ridge", "de_wilcoxon_overlap")
    c_mae_mean = comp("baseline_mean", "expr_mae")
    c_mae_ridge = comp("baseline_ridge", "expr_mae")
    add(
        "stage1_pds_beats_mean",
        "stage1",
        "cell-eval2 PDS (pds_l1) strictly beats Perturbation-Mean with paired 95% CI",
        hm["pds_l1"] > bm["pds_l1"] and c_pds_mean["improved_with_95ci"],
        {
            "headline_pds_l1": hm["pds_l1"],
            "baseline_mean_pds_l1": bm["pds_l1"],
            "delta": c_pds_mean["delta"],
            "ci": [c_pds_mean["ci_low"], c_pds_mean["ci_high"]],
            "improved_with_95ci": c_pds_mean["improved_with_95ci"],
        },
    )
    add(
        "stage1_pds_beats_ridge",
        "stage1",
        "cell-eval2 PDS (pds_l1) beats Ridge-Linear with paired 95% CI",
        hm["pds_l1"] > br["pds_l1"] and c_pds_ridge["improved_with_95ci"],
        {
            "headline_pds_l1": hm["pds_l1"],
            "baseline_ridge_pds_l1": br["pds_l1"],
            "delta": c_pds_ridge["delta"],
            "ci": [c_pds_ridge["ci_low"], c_pds_ridge["ci_high"]],
            "improved_with_95ci": c_pds_ridge["improved_with_95ci"],
        },
    )
    add(
        "stage1_des_beats_mean",
        "stage1",
        "cell-eval2 DE overlap (Wilcoxon) beats Perturbation-Mean with paired 95% CI",
        hm["de_wilcoxon_overlap"] > bm["de_wilcoxon_overlap"] and c_des_mean["improved_with_95ci"],
        {
            "headline_overlap": hm["de_wilcoxon_overlap"],
            "baseline_mean_overlap": bm["de_wilcoxon_overlap"],
            "delta": c_des_mean["delta"],
            "ci": [c_des_mean["ci_low"], c_des_mean["ci_high"]],
        },
    )
    add(
        "stage1_des_beats_ridge",
        "stage1",
        "cell-eval2 DE overlap (Wilcoxon) beats Ridge-Linear with paired 95% CI",
        hm["de_wilcoxon_overlap"] > br["de_wilcoxon_overlap"] and c_des_ridge["improved_with_95ci"],
        {
            "headline_overlap": hm["de_wilcoxon_overlap"],
            "baseline_ridge_overlap": br["de_wilcoxon_overlap"],
            "delta": c_des_ridge["delta"],
            "ci": [c_des_ridge["ci_low"], c_des_ridge["ci_high"]],
        },
    )
    add(
        "stage1_mae_beats_mean",
        "stage1",
        "cell-eval2 expression MAE beats Perturbation-Mean with paired 95% CI",
        hm["expr_mae"] < bm["expr_mae"] and c_mae_mean["improved_with_95ci"],
        {
            "headline_expr_mae": hm["expr_mae"],
            "baseline_mean_expr_mae": bm["expr_mae"],
            "delta": c_mae_mean["delta"],
            "ci": [c_mae_mean["ci_low"], c_mae_mean["ci_high"]],
        },
    )
    add(
        "stage1_mae_beats_ridge",
        "stage1",
        "cell-eval2 expression MAE beats Ridge-Linear with paired 95% CI",
        hm["expr_mae"] < br["expr_mae"] and c_mae_ridge["improved_with_95ci"],
        {
            "headline_expr_mae": hm["expr_mae"],
            "baseline_ridge_expr_mae": br["expr_mae"],
            "delta": c_mae_ridge["delta"],
            "ci": [c_mae_ridge["ci_low"], c_mae_ridge["ci_high"]],
        },
    )
    internal_comps = stage1["internal"]["comparisons"]
    ic_mean = next(c for c in internal_comps if c["baseline_id"] == "baseline_mean" and c["metric"] == "pearson_top100")
    ic_ridge = next(c for c in internal_comps if c["baseline_id"] == "baseline_ridge" and c["metric"] == "pearson_top100")
    add(
        "stage1_internal_beats_baselines",
        "stage1",
        "Internal held-out Pearson@top100 beats Mean and Ridge baselines with paired CI",
        bool(stage1["internal"]["beats_baselines"] and ic_mean["improved"] and ic_ridge["improved"]),
        {
            "beats_baselines": stage1["internal"]["beats_baselines"],
            "headline_pearson_top100": stage1["internal"]["metrics"][cfg.model_id]["pearson_top100"]["mean"],
            "baseline_mean": stage1["internal"]["metrics"]["baseline_mean"]["pearson_top100"]["mean"],
            "baseline_ridge": stage1["internal"]["metrics"]["baseline_ridge"]["pearson_top100"]["mean"],
            "baseline_knn": stage1["internal"]["metrics"]["baseline_knn"]["pearson_top100"]["mean"],
            "delta_vs_mean_ci": [ic_mean["ci_low"], ic_mean["ci_high"]],
            "delta_vs_ridge_ci": [ic_ridge["ci_low"], ic_ridge["ci_high"]],
        },
    )
    add(
        "stage1_verdict_pass",
        "stage1",
        "cell-eval2 Stage-1 verdict passes all required checks",
        bool(stage1["verdict"]["expected_outcome"]["stage1_pass"]),
        {k: stage1["verdict"]["cell_eval2_verdict"]["checks"][k] for k in stage1["verdict"]["cell_eval2_verdict"]["checks"]},
    )

    # ---------------- Stage 2 + uncertainty ----------------
    for line in CELL_LINES:
        verdict = stage2["verdicts"][line]
        ar = next(
            c for c in stage2["docs"][line]["comparisons"]
            if c["policy"] == "adaptive" and c["baseline"] == "random" and c["metric"] == "alc_auc_pearson_top100"
        )
        al = next(
            c for c in stage2["docs"][line]["comparisons"]
            if c["policy"] == "adaptive" and c["baseline"] == "linear" and c["metric"] == "alc_auc_pearson_top100"
        )
        add(
            f"stage2_{line.lower()}_alc_beats_random",
            "stage2",
            f"{line}: adaptive ALC-AUC strictly beats Uniform Random Acquisition with paired 95% CI (rounds 1-10)",
            bool(verdict["stage2_pass"] and ar["strictly_greater"] and ar["ci_low"] > 0 and ar["delta"] > 0),
            {
                "blind_seed": stage2["docs"][line]["oracle"]["blind_seed"],
                "n_seeds": stage2["docs"][line]["oracle"]["n_seeds"],
                "adaptive_alc": verdict["adaptive_alc"],
                "random_alc": verdict["random_alc"],
                "linear_alc": verdict["linear_alc"],
                "adaptive_minus_random": ar["delta"],
                "ci": [ar["ci_low"], ar["ci_high"]],
                "adaptive_minus_linear": al["delta"],
                "linear_ci": [al["ci_low"], al["ci_high"]],
                "round_wins_vs_random": verdict["checks"]["beats_random_rounds"],
                "per_seed_delta_vs_random": ar["per_seed_delta"],
                "per_seed_delta_vs_linear": al["per_seed_delta"],
            },
        )
        add(
            f"stage2_{line.lower()}_beats_linear",
            "stage2",
            f"{line}: adaptive ALC-AUC beats Ridge-Linear greedy baseline",
            bool(verdict["checks"]["alc_auc_strictly_beats_linear"]),
            {"delta": al["delta"], "ci": [al["ci_low"], al["ci_high"]], "strictly_greater": al["strictly_greater"]},
        )
        unc = uncertainty["summary"]["cell_lines"][line]["policies"]["adaptive"]
        add(
            f"uncertainty_{line.lower()}_tracks_ood_error",
            "uncertainty",
            f"{line}: predicted uncertainty positively correlates with actual OOD error (Spearman, CI lower > 0)",
            bool(stage2["verdicts"][line]["uncertainty_pass"] and unc["tracks_error_ci95"]),
            {
                "primary_metric": uncertainty["summary"]["primary_metric"],
                "spearman": unc["spearman"],
                "spearman_ci": [unc["spearman_ci_low"], unc["spearman_ci_high"]],
                "spearman_p": unc["spearman_p"],
                "pearson": unc["pearson"],
                "per_seed_spearman": unc["per_seed_spearman"],
                "alt_top100_error_pearson": unc["alt_top100_error_pearson"],
                "coverage_90_final": unc["coverage_90_final_mean"],
                "n_points": unc["n"],
            },
        )
        cov = unc["coverage_90_final_mean"]
        add(
            f"uncertainty_{line.lower()}_coverage_calibrated",
            "uncertainty",
            f"{line}: final-round 90% interval coverage is within 0.85-0.95",
            bool(0.85 <= cov <= 0.95),
            {"coverage_90_final": cov, "nominal": 0.9},
        )
    add(
        "stage2_both_lines_pass",
        "stage2",
        "Stage-2 protocol passes on both K562 and RPE1 with the pre-declared multi-seed blind split",
        bool(stage2["verdicts"]["overall"]["stage2_pass_both_lines"]),
        {
            "K562": stage2["verdicts"]["K562"],
            "RPE1": stage2["verdicts"]["RPE1"],
            "n_seeds": stage2["verdicts"]["overall"]["n_seeds"],
        },
    )

    # ---------------- leakage guards ----------------
    pert_df = dataset.perturbations.reset_index(drop=True)
    pids = pert_df["perturbation_id"].astype(str).tolist()
    splits = set(pert_df["split"].astype(str).unique())
    split_counts = {s: int((pert_df["split"].astype(str) == s).sum()) for s in ("train", "val", "calib", "test")}
    added = pert_df.groupby("perturbation_id")["split"].nunique()
    add(
        "leakage_split_partition",
        "leakage",
        "Splits are a disjoint partition by perturbation; counts match dataset.json",
        bool(
            len(pids) == len(set(pids))
            and splits <= {"train", "val", "calib", "test"}
            and int(added.max()) == 1
            and split_counts == {k: int(v) for k, v in dataset.meta["splits"].items()}
        ),
        {"split_counts": split_counts, "meta_splits": dataset.meta["splits"], "split_unit": dataset.meta["split_unit"]},
    )
    model_info = json.loads((cfg.artifact_dir / "models" / cfg.model_id / "model.json").read_text(encoding="utf-8"))
    train_ids = set(model_info["training_summary"]["train_ids"])
    calib_ids = set(model_info["training_summary"]["calib_ids"])
    train_split_ids = set(pert_df.loc[pert_df["split"] == "train", "perturbation_id"].astype(str))
    calib_split_ids = set(pert_df.loc[pert_df["split"] == "calib", "perturbation_id"].astype(str))
    test_split_ids = set(pert_df.loc[pert_df["split"] == "test", "perturbation_id"].astype(str))
    add(
        "leakage_training_boundary",
        "leakage",
        "Headline training used only split==train and conformal calibration only split==calib; test untouched",
        bool(
            train_ids == train_split_ids
            and calib_ids == calib_split_ids
            and train_ids.isdisjoint(test_split_ids)
            and calib_ids.isdisjoint(test_split_ids)
        ),
        {
            "n_train_ids": len(train_ids),
            "n_calib_ids": len(calib_ids),
            "n_test_ids": len(test_split_ids),
            "train_equals_split_train": train_ids == train_split_ids,
            "calib_equals_split_calib": calib_ids == calib_split_ids,
        },
    )
    stored = stage1["internal"]
    n_test = int((pert_df["split"] == "test").sum())
    heldout_ok = all(
        m.get("n_heldout") == n_test and len(m.get("per_perturbation", [])) == n_test
        for m in stored["metrics"].values()
        if m.get("available", True)
    )
    add(
        "leakage_metrics_test_only",
        "leakage",
        "All stored headline/baseline metrics are computed on the held-out test split only",
        bool(heldout_ok and n_test == 23),
        {"n_test": n_test, "n_heldout_per_model": {k: v.get("n_heldout") for k, v in stored["metrics"].items() if v.get("available", True)}},
    )
    ce_doc = stage1["document"]
    add(
        "leakage_cell_eval2_test_only",
        "leakage",
        "cell-eval2 scored only split==test perturbations with matched target gene map",
        bool(
            ce_doc["protocol"]["split"] == "test"
            and int(ce_doc["protocol"]["n_eval_perturbations"]) == n_test
            and set(ce_doc["perturbations"]) == test_split_ids
        ),
        {
            "split": ce_doc["protocol"]["split"],
            "n_eval_perturbations": ce_doc["protocol"]["n_eval_perturbations"],
            "eval_ids_match_test": set(ce_doc["perturbations"]) == test_split_ids,
            "common_seed": ce_doc["engine"]["common_seed"],
        },
    )

    audit = oracle_protocol_audit or [_audit_oracle_protocol(line, STAGE2_BLIND_SEED) for line in CELL_LINES]
    add(
        "leakage_oracle_protocol",
        "leakage",
        "Blind-oracle probe split is disjoint from init/candidates, never acquired, and every policy exhausts the budget without repeats",
        bool(all(a["all_passed"] for a in audit)),
        {a["cell_line"]: {"checks": a["checks"], "policy_audit": a["policy_audit"]} for a in audit},
    )
    forbidden = ("delta", "label", "obs", "target", "y")
    from .oracle import _select_adaptive, _select_linear, _select_random

    sigs = {}
    sig_ok = True
    for fn in (_select_adaptive, _select_linear, _select_random):
        params = list(inspect.signature(fn).parameters)
        sigs[fn.__name__] = params
        if any(tok in p.lower() for p in params for tok in forbidden):
            sig_ok = False
    add(
        "leakage_selection_api_no_labels",
        "leakage",
        "Acquisition functions accept only features/surrogate/rng (no probe/candidate labels in signature)",
        sig_ok,
        {"signatures": sigs, "forbidden_tokens": list(forbidden)},
    )

    # ---------------- reproducibility ----------------
    small = OracleSpec(rounds=2, batch_size=4)
    doc1 = run_blind_oracle(cell_line="K562", blind_seed=7, n_seeds=1, spec=small)
    doc2 = run_blind_oracle(cell_line="K562", blind_seed=7, n_seeds=1, spec=small)
    same = json.dumps(_to_native(_strip_runtime(doc1)), sort_keys=True) == json.dumps(
        _to_native(_strip_runtime(doc2)), sort_keys=True
    )
    digest = hashlib.sha256(
        json.dumps(_to_native(doc1["curves"]), sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    doc3 = run_blind_oracle(cell_line="K562", blind_seed=8, n_seeds=1, spec=small)
    seed_changes = bool(
        doc1["oracle"]["generative_seed"] != doc3["oracle"]["generative_seed"]
        and doc1["oracle"]["network_seed"] != doc3["oracle"]["network_seed"]
        and _to_native(doc1["curves"]) != _to_native(doc3["curves"])
    )
    add(
        "reproducible_oracle_deterministic",
        "reproducibility",
        "Re-running the blind oracle with the same (cell_line, blind_seed) yields bit-identical curves/verdict",
        bool(same and seed_changes),
        {
            "small_spec": {"rounds": 2, "batch_size": 4, "cell_line": "K562", "blind_seed": 7},
            "identical_rerun": same,
            "curves_sha256_16": digest,
            "different_blind_seed_changes_screen": seed_changes,
            "seed_7_generative_seed": doc1["oracle"]["generative_seed"],
            "seed_8_generative_seed": doc3["oracle"]["generative_seed"],
        },
    )
    if ablations is not None:
        add(
            "reproducible_retrain_checkpoint_hash",
            "reproducibility",
            "Fresh in-memory retrain (production ablation) reproduces the stored checkpoint content hash",
            bool(ablations["production_matches_stored"]),
            {
                "stored_checkpoint_hash": ablations["stage1_json"]["stored_headline_checkpoint_hash"],
                "fresh_retrain_checkpoint_hash": next(
                    r["checkpoint_hash"] for r in ablations["stage1_rows"] if r["variant"] == "production"
                ),
            },
        )
        add(
            "reproducible_stage2_ablation_equals_official",
            "reproducibility",
            "Custom production adaptive loop reproduces the official Stage-2 adaptive curve and ALC exactly",
            bool(all(ablations["stage2_production_matches_official"].values())),
            ablations["stage2_production_matches_official"],
        )

    # ---------------- artifacts consistency ----------------
    manifest = json.loads((cfg.artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    model_dir = cfg.artifact_dir / "models" / cfg.model_id
    ckpt_path = model_dir / "checkpoint.pt"
    import torch

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    recomputed_hash = _state_content_hash(state)
    manifest_hash = manifest["models"][cfg.model_id]["checkpoint_hash"]
    model_json_hash = model_info.get("checkpoint_hash")
    metrics_hash = stored.get("model_checkpoint_hash")
    pred_df = pd.read_parquet(model_dir / "predictions.parquet")
    n_models = pred_df["model_id"].nunique()
    expected_rows = n_models * len(pert_df) * int(dataset.meta["n_genes"])
    scale = float(model_info["calibration"]["scale"])
    head_sub = pred_df[pred_df["model_id"] == cfg.model_id]
    cal_sd_ok = bool(
        np.allclose(
            head_sub["predicted_sd_calibrated"].to_numpy(),
            head_sub["predicted_sd"].to_numpy() * scale,
            atol=1e-5,
            rtol=1e-5,
        )
    )
    add(
        "artifacts_checkpoint_hash_consistent",
        "artifacts",
        "Manifest, model.json, metrics.json and recomputed checkpoint content hash all agree",
        bool(
            recomputed_hash == manifest_hash == model_json_hash == metrics_hash
            and recomputed_hash.startswith("sha256:")
        ),
        {
            "recomputed_checkpoint_hash": recomputed_hash,
            "manifest_hash": manifest_hash,
            "model_json_hash": model_json_hash,
            "metrics_json_hash": metrics_hash,
        },
    )
    add(
        "artifacts_predictions_alignment",
        "artifacts",
        "predictions.parquet is complete (models x perturbations x genes), finite, and calibrated SD = raw SD x scale",
        bool(
            len(pred_df) == expected_rows
            and np.isfinite(pred_df["predicted_mean"].to_numpy()).all()
            and (pred_df["predicted_sd"].to_numpy() >= 0).all()
            and cal_sd_ok
            and {"ensemble-v1", "baseline_mean", "baseline_ridge", "baseline_knn"} <= set(pred_df["model_id"].unique())
        ),
        {
            "n_models": int(n_models),
            "n_rows": int(len(pred_df)),
            "expected_rows": int(expected_rows),
            "calibrated_sd_rule_ok": cal_sd_ok,
            "calibration_scale": scale,
        },
    )
    layout = load_layout_arrays(dataset.dataset_dir)
    layout_json = json.loads((dataset.dataset_dir / "layout.json").read_text(encoding="utf-8"))
    manifest_layout_etag = manifest["datasets"][dataset.dataset_id].get("layout_etag")
    r_min = 1.12 * float(cfg.nucleus_radius)
    r_max = 0.92 * float(cfg.cell_radius)
    radii = np.linalg.norm(layout["positions"], axis=1)
    layout_ok = bool(
        layout["etag"] == layout_json.get("etag") == manifest_layout_etag
        and layout["header"].get("gene_index_hash") == gene_index_hash(int(dataset.meta["n_genes"]))
        and np.isfinite(layout["positions"]).all()
        and bool((radii >= r_min - 1e-5).all() and (radii <= r_max + 1e-5).all())
        and layout["positions"].shape == (int(dataset.meta["n_genes"]), 3)
    )
    add(
        "artifacts_layout_consistent",
        "artifacts",
        "layout.bin etag/header match layout.json, manifest, gene_index_hash; all positions finite inside schematic shell",
        layout_ok,
        {
            "etag": layout["etag"],
            "layout_json_etag": layout_json.get("etag"),
            "manifest_layout_etag": manifest_layout_etag,
            "gene_index_hash": layout["header"].get("gene_index_hash"),
            "radius_min": float(radii.min()),
            "radius_max": float(radii.max()),
            "shell_bounds": [r_min, r_max],
            "disclaimer_present": bool(layout["header"].get("disclaimer")),
        },
    )

    # ---------------- gene activity outputs ----------------
    gdir = Path(out_dir).parent / "gene_activity"
    all_path = gdir / "gene_activity_all.parquet"
    if all_path.exists():
        ga = pd.read_parquet(all_path)
        n_genes = int(dataset.meta["n_genes"])
        n_pert = len(pert_df)
        pred_head = load_headline_predictions(model_dir / "predictions.parquet", dataset, cfg.model_id)
        pert_ids = pert_df["perturbation_id"].astype(str).tolist()
        row_of = {pid: i for i, pid in enumerate(pert_ids)}
        rows_idx = ga["perturbation_id"].map(row_of).to_numpy(dtype=np.int64)
        gid_idx = ga["gene_id"].to_numpy(dtype=np.int64)
        expected_pred = pred_head["mean"][rows_idx, gid_idx]
        expected_sd = pred_head["sd_calibrated"][rows_idx, gid_idx]
        pred_diff = float(np.max(np.abs(ga["predicted_activity"].to_numpy() - expected_pred)))
        sd_diff = float(np.max(np.abs(ga["predicted_sd_calibrated"].to_numpy() - expected_sd)))
        per_files = sorted((gdir / "per_perturbation").glob("*.csv"))
        add(
            "gene_activity_counts_and_files",
            "gene_activity",
            "Combined gene-activity table has perturbations x genes rows; one CSV per perturbation",
            bool(len(ga) == n_pert * n_genes and len(per_files) == n_pert),
            {"n_rows": int(len(ga)), "expected_rows": n_pert * n_genes, "n_per_perturbation_files": len(per_files), "n_perturbations": n_pert, "n_genes": n_genes},
        )
        add(
            "gene_activity_matches_model_predictions",
            "gene_activity",
            "Exported predicted activity and calibrated SD match predictions.parquet headline values",
            bool(pred_diff <= 1e-5 and sd_diff <= 1e-5),
            {"max_abs_diff_predicted_activity": pred_diff, "max_abs_diff_sd_calibrated": sd_diff},
        )
        held_mask = ga["is_held_out"].to_numpy(dtype=bool)
        train_mask = ga["split"].astype(str).to_numpy() == "train"
        train_obs_nan = bool(ga.loc[train_mask, "observed_activity"].isna().all())
        held_obs_finite = bool(ga.loc[held_mask, "observed_activity"].notna().all())
        # Compare exported OBSERVED activity against the dataset delta matrix on held-out rows.
        held_obs = ga.loc[held_mask, "observed_activity"].to_numpy(dtype=np.float64)
        obs_expected = dataset.delta_matrix[rows_idx[held_mask], gid_idx[held_mask]]
        obs_diff = float(np.max(np.abs(held_obs - obs_expected))) if held_obs.size else 0.0
        add(
            "gene_activity_observed_only_heldout",
            "gene_activity",
            "OBSERVED activity is empty for train perturbations, populated for held-out, and matches dataset deltas",
            bool(train_obs_nan and held_obs_finite and obs_diff <= 1e-9),
            {
                "train_observed_all_nan": train_obs_nan,
                "heldout_observed_all_finite": held_obs_finite,
                "max_abs_diff_vs_dataset_delta": obs_diff,
                "n_held_out_perturbations": int(ga.loc[held_mask, "perturbation_id"].nunique()),
            },
        )
        coords = ga[["x", "y", "z"]].to_numpy(dtype=np.float64)
        gene_order = (
            ga[["gene_id", "x", "y", "z", "cluster_id"]]
            .drop_duplicates("gene_id")
            .sort_values("gene_id")
        )
        coord_match = bool(
            np.allclose(gene_order[["x", "y", "z"]].to_numpy(), layout["positions"], atol=1e-6)
            and np.array_equal(gene_order["cluster_id"].to_numpy(dtype=np.int64), layout["clusters"])
        )
        add(
            "gene_activity_coordinates_valid",
            "gene_activity",
            "Gene coordinates and clusters in gene-activity outputs match layout.bin exactly",
            bool(coord_match and np.isfinite(coords).all()),
            {"max_abs_coord_diff": float(np.max(np.abs(gene_order[["x", "y", "z"]].to_numpy() - layout["positions"]))), "coordinates_finite": bool(np.isfinite(coords).all())},
        )
        val = gene_summary["heldout_validation"]
        add(
            "gene_activity_heldout_validation_matches_stored",
            "gene_activity",
            "Held-out validation recomputed from exported gene-activity table matches stored headline metrics",
            bool(
                val["matches_stored_pearson_top100"]
                and val["matches_stored_direction_concordance"]
                and val["matches_stored_coverage"]
            ),
            {
                "pearson_top100": val["pearson_top100_mean"],
                "stored_pearson_top100": val["stored_metrics"]["pearson_top100"],
                "direction_concordance": val["direction_concordance_top100_mean"],
                "coverage_90": val["coverage_90_calibrated_mean"],
                "n_test_perturbations": val["n_perturbations"],
            },
        )
    else:
        add(
            "gene_activity_outputs_present",
            "gene_activity",
            "Gene-activity-on-cell-body outputs exist",
            False,
            {"expected": str(all_path)},
        )

    # ---------------- unseen oracle ----------------
    add(
        "unseen_oracle_fresh_seeds_recorded",
        "unseen_oracle",
        "Fresh blind seeds and cell-line swap were run and every single-seed outcome is recorded honestly",
        bool(
            unseen["fresh_single_seed_runs"] == len(DEFAULT_UNSEEN_SEEDS) * len(CELL_LINES)
            and unseen["cell_line_swap_all_screens_differ"]
            and len(unseen["rows"]) == unseen["fresh_single_seed_runs"]
        ),
        {
            "unseen_seeds": unseen["unseen_seeds"],
            "fresh_single_seed_runs": unseen["fresh_single_seed_runs"],
            "fresh_pass_count": unseen["fresh_pass_count"],
            "fresh_stage2_pass_count": unseen["fresh_stage2_pass_count"],
            "fresh_uncertainty_pass_count": unseen["fresh_uncertainty_pass_count"],
            "cell_line_swap_all_screens_differ": unseen["cell_line_swap_all_screens_differ"],
        },
    )

    # ---------------- honesty / labeling ----------------
    from .oracle import CELL_LINE_SPECS

    oracle_meta_ok = all(
        stage2["docs"][line]["oracle"].get("synthetic") is True
        and "not real" in str(stage2["docs"][line]["oracle"].get("note", "")).lower()
        for line in CELL_LINES
    )
    labels_ok = (
        gene_summary["labels"] == {"predicted": "PREDICTED", "observed": "OBSERVED"}
        and "not true subcellular localization" in LAYOUT_DISCLAIMER.lower()
        and "not true subcellular localization" in str(gene_summary["geometry"]["disclaimer"]).lower()
    )
    add(
        "honesty_labels_and_disclaimers",
        "honesty",
        "PREDICTED/OBSERVED labels, schematic-layout disclaimer and synthetic-oracle note are present",
        bool(labels_ok and oracle_meta_ok),
        {
            "gene_activity_labels": gene_summary["labels"],
            "layout_disclaimer": LAYOUT_DISCLAIMER,
            "oracle_synthetic": oracle_meta_ok,
            "oracle_cell_line_specs": {k: CELL_LINE_SPECS[k] for k in CELL_LINES},
            "dataset_is_fixture": bool(dataset.meta.get("is_fixture")),
        },
    )
    stage1_baselines_present = all(b in agg for b in ("baseline_mean", "baseline_ridge", "baseline_knn"))
    stage2_baselines_present = all(
        any(c["policy"] == "adaptive" and c["baseline"] == b for c in stage2["docs"][line]["comparisons"])
        for line in CELL_LINES
        for b in ("random", "linear")
    )
    add(
        "honesty_baselines_reported",
        "honesty",
        "No metric appears without its baseline: Stage 1 reports mean/ridge/knn, Stage 2 reports random and linear",
        bool(stage1_baselines_present and stage2_baselines_present),
        {"stage1_baselines": sorted(k for k in agg if k.startswith("baseline_")), "stage2_baselines": ["random", "linear"]},
    )

    n_passed = sum(1 for c in checks if c["passed"])
    failed = [c["check_id"] for c in checks if not c["passed"]]
    result = {
        "generated_at": _now(),
        "summary": {
            "n_checks": len(checks),
            "n_passed": n_passed,
            "n_failed": len(failed),
            "all_passed": len(failed) == 0,
            "failed_checks": failed,
        },
        "checks": checks,
        "oracle_protocol_audit": audit,
        "caveats": [
            "Dataset is the deterministic synthetic fixture (fixture-crispr-pilot), not real Perturb-seq data.",
            "Blind oracle K562/RPE1 screens are parameterized synthetic screens, not real cell-line measurements.",
            "Single-seed blind-oracle runs are noisy; official verdict uses pre-declared multi-seed blind_seed=2026 (n_seeds=6 replicates +7919*k).",
            "Uncertainty-error correlation is positive but modest (Spearman ~0.2); coverage is calibrated on the calibration split and verified on held-out test.",
            "Gene positions are schematic network-layout coordinates, not subcellular localization.",
        ],
    }
    _write_json(out_dir / "correctness_check.json", result)
    rows = [
        {
            "check_id": c["check_id"],
            "category": c["category"],
            "description": c["description"],
            "passed": c["passed"],
            "evidence": json.dumps(_to_native(c["evidence"]), sort_keys=True),
        }
        for c in checks
    ]
    _write_csv(out_dir / "audit_checks.csv", rows)

    lines = [
        "# Correctness check",
        "",
        f"Generated: {result['generated_at']}",
        "",
        f"**{n_passed}/{len(checks)} checks passed**" + ("" if not failed else f" - FAILED: {', '.join(failed)}"),
        "",
        "| Check | Category | Result | Evidence |",
        "|---|---|---|---|",
    ]
    for c in checks:
        ev = json.dumps(_to_native(c["evidence"]), sort_keys=True)
        if len(ev) > 220:
            ev = ev[:217] + "..."
        lines.append(
            f"| `{c['check_id']}` | {c['category']} | {'PASS' if c['passed'] else 'FAIL'} | {ev.replace('|', '/')} |"
        )
    lines += ["", "## Caveats", ""]
    lines += [f"- {c}" for c in result["caveats"]]
    (out_dir / "correctness_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def build_outputs(
    cfg: PipelineConfig | None = None,
    out_dir: Path | str | None = None,
    *,
    n_seeds: int = 6,
    skip_ablations: bool = False,
    unseen_seeds: tuple[int, ...] = DEFAULT_UNSEEN_SEEDS,
) -> dict[str, Any]:
    """Build the complete ``outputs/`` folder and return the summary document."""
    from .outputs_report import write_reports
    from .outputs_site import build_outputs_site
    from .pipeline import load_written_dataset

    cfg = cfg or PipelineConfig()
    out_root = Path(out_dir) if out_dir else (cfg.artifact_dir.parent / "outputs").resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    dataset = load_written_dataset(cfg)

    stage1 = build_stage1(cfg, dataset, out_root / "stage1")
    stage2 = build_stage2(cfg, out_root / "stage2", n_seeds=n_seeds)
    uncertainty = build_uncertainty(stage2["docs"], out_root / "uncertainty")
    unseen = build_unseen_oracle(cfg, out_root / "unseen_oracle", stage2["docs"], unseen_seeds=unseen_seeds)
    ablations = None
    if not skip_ablations:
        ablations = build_ablations(cfg, dataset, out_root / "ablations", stage2, n_seeds=n_seeds)
    gene_summary = build_gene_activity(dataset, cfg, out_root / "gene_activity")
    correctness = build_correctness_check(
        cfg,
        dataset,
        out_root / "correctness_check",
        stage1,
        stage2,
        uncertainty,
        unseen,
        ablations,
        gene_summary,
    )
    summary = write_reports(
        out_root,
        cfg=cfg,
        dataset=dataset,
        stage1=stage1,
        stage2=stage2,
        uncertainty=uncertainty,
        unseen=unseen,
        ablations=ablations,
        gene_summary=gene_summary,
        correctness=correctness,
        runtime_sec=round(time.perf_counter() - t0, 3),
    )
    build_outputs_site(out_root)
    return summary

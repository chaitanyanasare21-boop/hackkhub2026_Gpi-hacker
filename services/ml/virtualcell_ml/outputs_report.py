"""Render ``outputs/summary.json``, ``outputs/REPORT.md`` and ``outputs/README.md``.

``write_reports`` is called at the end of ``outputs.build_outputs`` once every
section folder (stage1, stage2, uncertainty, unseen_oracle, ablations,
gene_activity, correctness_check) has been written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .outputs import (
    CELL_LINES,
    DEFAULT_UNSEEN_SEEDS,
    STAGE2_BLIND_SEED,
    _now,
    _to_native,
    _write_json,
)

STAGE1_METRICS = (
    "pds_l1",
    "pds_l2",
    "pds_cosine",
    "de_wilcoxon_overlap",
    "de_wilcoxon_precision",
    "expr_mae",
    "delta_mae",
    "delta_pearson",
)
STAGE1_COMPARED = ("pds_l1", "de_wilcoxon_overlap", "expr_mae")
METRIC_NOTES = {
    "pds_l1": "Perturbation Discrimination Score (L1, higher better)",
    "pds_l2": "Perturbation Discrimination Score (L2, higher better)",
    "pds_cosine": "Perturbation Discrimination Score (cosine, higher better)",
    "de_wilcoxon_overlap": "DE overlap with Wilcoxon ground truth (higher better)",
    "de_wilcoxon_precision": "DE precision (higher better)",
    "expr_mae": "Expression MAE (lower better)",
    "delta_mae": "Delta MAE (lower better)",
    "delta_pearson": "Delta Pearson (higher better)",
}


def _fmt(value: Any, nd: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if f != f or f in (float("inf"), float("-inf")):
        return "n/a"
    return f"{f:.{nd}f}"


def _ci(pair: Any, nd: int = 4) -> str:
    if not pair or len(pair) < 2:
        return "n/a"
    return f"[{_fmt(pair[0], nd)}, {_fmt(pair[1], nd)}]"


def _flag(passed: Any) -> str:
    return "PASS" if bool(passed) else "FAIL"


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |")
    return "\n".join(out)


def _section_summary(
    cfg: Any,
    dataset: Any,
    stage1: dict[str, Any],
    stage2: dict[str, Any],
    uncertainty: dict[str, Any],
    unseen: dict[str, Any],
    ablations: dict[str, Any] | None,
    gene_summary: dict[str, Any],
    correctness: dict[str, Any],
    runtime_sec: float,
) -> dict[str, Any]:
    mid = cfg.model_id
    agg = stage1["aggregate"]
    hm, bm, br = agg[mid], agg["baseline_mean"], agg["baseline_ridge"]
    bk = agg.get("baseline_knn", {})
    so = stage1["verdict"]["expected_outcome"]

    stage1_outcome = {
        "pass": bool(so["stage1_pass"]),
        "checks": {
            "pds_strictly_beats_mean": bool(so["pds_strictly_beats_mean"]),
            "pds_beats_ridge": bool(so["pds_beats_ridge"]),
            "des_beats_mean": bool(so["des_beats_mean"]),
            "des_beats_ridge": bool(so["des_beats_ridge"]),
            "mae_beats_mean": bool(so["mae_beats_mean"]),
            "mae_beats_ridge": bool(so["mae_beats_ridge"]),
        },
        "headline": {m: hm.get(m) for m in STAGE1_METRICS},
        "baseline_mean": {m: bm.get(m) for m in STAGE1_METRICS},
        "baseline_ridge": {m: br.get(m) for m in STAGE1_METRICS},
        "baseline_knn": {m: bk.get(m) for m in STAGE1_METRICS},
        "n_test_perturbations": int(stage1["document"]["protocol"]["n_eval_perturbations"]),
    }

    stage2_lines: dict[str, Any] = {}
    for line in CELL_LINES:
        v = stage2["verdicts"][line]
        ar = next(
            c
            for c in stage2["docs"][line]["comparisons"]
            if c["policy"] == "adaptive" and c["baseline"] == "random" and c["metric"] == "alc_auc_pearson_top100"
        )
        al = next(
            c
            for c in stage2["docs"][line]["comparisons"]
            if c["policy"] == "adaptive" and c["baseline"] == "linear" and c["metric"] == "alc_auc_pearson_top100"
        )
        stage2_lines[line] = {
            "stage2_pass": bool(v["stage2_pass"]),
            "uncertainty_pass": bool(v["uncertainty_pass"]),
            "pass": bool(v["pass"]),
            "adaptive_alc": v["adaptive_alc"],
            "random_alc": v["random_alc"],
            "linear_alc": v["linear_alc"],
            "adaptive_minus_random": v["adaptive_minus_random"],
            "adaptive_minus_random_ci": v["adaptive_minus_random_ci"],
            "adaptive_minus_linear": v["adaptive_minus_linear"],
            "adaptive_minus_linear_ci": v["adaptive_minus_linear_ci"],
            "beats_random_rounds": list(v["checks"]["beats_random_rounds"]),
            "per_seed_delta_vs_random": list(ar["per_seed_delta"]),
            "per_seed_delta_vs_linear": list(al["per_seed_delta"]),
        }
    stage2_outcome = {
        "pass_both_lines": bool(stage2["verdicts"]["overall"]["stage2_pass_both_lines"]),
        "blind_seed": STAGE2_BLIND_SEED,
        "n_seeds": int(stage2["verdicts"]["overall"]["n_seeds"]),
        "per_line": stage2_lines,
    }

    unc_lines: dict[str, Any] = {}
    for line in CELL_LINES:
        u = uncertainty["summary"]["cell_lines"][line]["policies"]["adaptive"]
        unc_lines[line] = {
            "uncertainty_pass": bool(stage2["verdicts"][line]["uncertainty_pass"]),
            "n_points": u["n"],
            "spearman": u["spearman"],
            "spearman_ci": [u["spearman_ci_low"], u["spearman_ci_high"]],
            "spearman_p": u["spearman_p"],
            "pearson": u["pearson"],
            "pearson_ci": [u["pearson_ci_low"], u["pearson_ci_high"]],
            "per_seed_spearman": u["per_seed_spearman"],
            "alt_top100_error_pearson": u["alt_top100_error_pearson"],
            "alt_top100_error_spearman": u["alt_top100_error_spearman"],
            "coverage_90_final_mean": u["coverage_90_final_mean"],
            "coverage_90_final_ci": [u["coverage_90_final_ci_low"], u["coverage_90_final_ci_high"]],
            "tracks_error_ci95": bool(u["tracks_error_ci95"]),
        }
    uncertainty_outcome = {
        "pass_both_lines": bool(stage2["verdicts"]["overall"]["uncertainty_pass_both_lines"]),
        "primary_metric": uncertainty["summary"]["primary_metric"],
        "per_line": unc_lines,
    }

    overall = bool(
        stage1_outcome["pass"]
        and stage2_outcome["pass_both_lines"]
        and uncertainty_outcome["pass_both_lines"]
    )

    unseen_summary = {
        "unseen_seeds": unseen["unseen_seeds"],
        "fresh_single_seed_runs": unseen["fresh_single_seed_runs"],
        "fresh_pass_count": unseen["fresh_pass_count"],
        "fresh_stage2_pass_count": unseen["fresh_stage2_pass_count"],
        "fresh_uncertainty_pass_count": unseen["fresh_uncertainty_pass_count"],
        "fresh_adaptive_beats_random_strict_count": unseen["fresh_adaptive_beats_random_strict_count"],
        "fresh_adaptive_beats_random_ci95_count": unseen["fresh_adaptive_beats_random_ci95_count"],
        "per_cell_line": unseen["per_cell_line"],
        "cell_line_swap_all_screens_differ": bool(unseen["cell_line_swap_all_screens_differ"]),
        "note": unseen["note"],
        "rows": unseen["rows"],
        "swap_rows": unseen["swap_rows"],
    }

    internal = stage1["internal"]
    mid_internal = internal["metrics"][mid]
    stage1_section = {
        "cell_eval2_verdict": stage1["verdict"]["cell_eval2_verdict"],
        "internal": {
            "beats_baselines": bool(internal["beats_baselines"]),
            "beat_mean": bool(internal["beat_mean"]),
            "beat_ridge": bool(internal["beat_ridge"]),
            "failing_baselines": internal.get("failing_baselines", []),
            "failing_note": internal.get("failing_note", ""),
            "headline_pearson_top100": mid_internal["pearson_top100"],
            "headline_pearson_top500": mid_internal["pearson_top500"],
            "headline_direction_concordance": mid_internal["direction_concordance"],
            "headline_recall_at_1": mid_internal["recall_at_1"],
            "headline_coverage_raw": mid_internal["coverage_90_raw"],
            "headline_coverage_calibrated": mid_internal["coverage_90_calibrated"],
            "baseline_mean_pearson_top100": internal["metrics"]["baseline_mean"]["pearson_top100"],
            "baseline_ridge_pearson_top100": internal["metrics"]["baseline_ridge"]["pearson_top100"],
            "baseline_knn_pearson_top100": internal["metrics"]["baseline_knn"]["pearson_top100"],
        },
        "calibration": stage1["calibration"],
    }

    return {
        "generated_at": _now(),
        "runtime_sec": float(runtime_sec),
        "provenance": {
            "dataset_id": dataset.dataset_id,
            "dataset_version": dataset.dataset_version,
            "is_fixture": bool(dataset.meta.get("is_fixture")),
            "n_genes": int(dataset.meta["n_genes"]),
            "n_perturbations": int(len(dataset.perturbations)),
            "splits": dict(dataset.meta["splits"]),
            "split_unit": dataset.meta.get("split_unit"),
            "model_id": mid,
            "checkpoint_hash": internal.get("model_checkpoint_hash"),
            "calibration": mid_internal.get("calibration", internal.get("calibration")),
            "seed": int(cfg.seed),
            "input_h5ad": f"{cfg.raw_dir.name}/{cfg.dataset_id}.h5ad",
        },
        "labels": gene_summary["labels"],
        "disclaimers": {
            "geometry": gene_summary["geometry"]["disclaimer"],
            "oracle": "Blind-oracle K562/RPE1 screens are parameterized synthetic screens, not real cell-line measurements.",
            "dataset": "fixture-crispr-pilot is a deterministic synthetic fixture, not real PerturbSeq data.",
            "uncertainty": "Uncertainty-error correlation is positive but modest (Spearman ~0.2); coverage is calibrated on the calibration split and checked on held-out test.",
        },
        "expected_outcome": {
            "overall_pass": overall,
            "stage1": stage1_outcome,
            "stage2": stage2_outcome,
            "uncertainty": uncertainty_outcome,
        },
        "stage1": stage1_section,
        "stage2": {
            "blind_seed": STAGE2_BLIND_SEED,
            "n_seeds": int(stage2["verdicts"]["overall"]["n_seeds"]),
            "per_line": stage2_lines,
            "verdicts": stage2["verdicts"],
        },
        "uncertainty": uncertainty_outcome,
        "unseen_oracle": unseen_summary,
        "ablations": (
            None
            if ablations is None
            else {
                "stage1_rows": ablations["stage1_rows"],
                "stage2_rows": ablations["stage2_rows"],
                "production_matches_stored_checkpoint": bool(ablations["production_matches_stored"]),
                "stage2_production_matches_official": ablations["stage2_production_matches_official"],
            }
        ),
        "gene_activity": {
            "counts": gene_summary["counts"],
            "labels": gene_summary["labels"],
            "units": gene_summary["units"],
            "thresholds": gene_summary["thresholds"],
            "heldout_validation": gene_summary["heldout_validation"],
            "top_hotspots": gene_summary["top_hotspots"][:10],
            "files": gene_summary["files"],
        },
        "correctness": {
            "summary": correctness["summary"],
            "caveats": correctness["caveats"],
        },
        "rubric_mapping": {
            "active_learning_gain_30": {
                "criteria": "Margin over Uniform Random Acquisition across 10 rounds (b=20) on held-out perturbations.",
                "evidence": [
                    "stage2/alc_auc_summary.csv",
                    "stage2/comparisons.csv",
                    "stage2/pairwise_round_delta.csv",
                    "stage2/learning_curves.csv",
                    "stage2/blind_oracle_K562_seed2026_6seeds.json",
                    "stage2/blind_oracle_RPE1_seed2026_6seeds.json",
                    "unseen_oracle/",
                ],
                "result": stage2_outcome,
            },
            "perturbation_prediction_fidelity_25": {
                "criteria": "Improvement over Mean and Ridge-Linear baselines on cell-eval2 PDS, DES, and MAE.",
                "evidence": [
                    "stage1/cell_eval2.json",
                    "stage1/cell_eval2_aggregate.csv",
                    "stage1/cell_eval2_comparisons.csv",
                    "stage1/internal_metrics.json",
                ],
                "result": stage1_outcome,
            },
            "uncertainty_calibration_20": {
                "criteria": "Quantitative correlation between predicted uncertainty and actual out-of-distribution error.",
                "evidence": [
                    "uncertainty/uncertainty_calibration.csv",
                    "uncertainty/uncertainty_by_round.csv",
                    "uncertainty/uncertainty_vs_error_points.csv",
                    "uncertainty/uncertainty_summary.json",
                ],
                "result": uncertainty_outcome,
            },
            "scientific_engineering_rigor_15": {
                "criteria": "Zero data leakage, reproducible seeds, clear ablations showing what drove performance.",
                "evidence": [
                    "correctness_check/correctness_check.md",
                    "correctness_check/correctness_check.json",
                    "ablations/stage1_ablations.csv",
                    "ablations/stage2_ablations.csv",
                ],
                "result": {
                    "all_checks_passed": bool(correctness["summary"]["all_passed"]),
                    "n_passed": correctness["summary"]["n_passed"],
                    "n_checks": correctness["summary"]["n_checks"],
                    "production_matches_stored_checkpoint": (
                        None if ablations is None else bool(ablations["production_matches_stored"])
                    ),
                },
            },
            "biologist_triage_ux_10": {
                "criteria": "Intuitive visualization of batch reasoning, uncertainty hotspots, and gene shifts.",
                "evidence": [
                    "gene_activity/gene_activity_all.parquet",
                    "gene_activity/perturbation_index.csv",
                    "gene_activity/gene_body_hotspots.csv",
                    "gene_activity/region_summary.csv",
                    "gene_activity/top_activity_by_perturbation.csv",
                    "apps/web/src/components/LiveOraclePanel.tsx (web UI consumes the same data)",
                ],
                "result": {
                    "gene_activity_rows": gene_summary["counts"]["n_rows"],
                    "per_perturbation_csv_files": gene_summary["counts"]["n_per_perturbation_files"],
                },
            },
        },
    }


def _load_perturbation_examples(out_root: Path) -> pd.DataFrame | None:
    path = out_root / "gene_activity" / "perturbation_index.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "is_test" in df.columns:
        test = df[df["is_test"].astype(str).str.lower() == "true"]
        if len(test):
            df = test
    if "predicted_effect_norm" in df.columns:
        df = df.sort_values("predicted_effect_norm", ascending=False)
    return df.head(5)


def _render_report(
    summary: dict[str, Any],
    stage1: dict[str, Any],
    stage2: dict[str, Any],
    uncertainty: dict[str, Any],
    unseen: dict[str, Any],
    ablations: dict[str, Any] | None,
    gene_summary: dict[str, Any],
    correctness: dict[str, Any],
    out_root: Path,
    cfg: Any,
) -> str:
    mid = cfg.model_id
    lines: list[str] = []
    add = lines.append
    prov = summary["provenance"]
    eo = summary["expected_outcome"]
    s1 = eo["stage1"]
    s2 = eo["stage2"]
    unc_o = eo["uncertainty"]

    add("# VirtualCell3D — Outputs report")
    add("")
    add(f"Generated: {summary['generated_at']} (build runtime {_fmt(summary['runtime_sec'], 1)} s)")
    add("")
    add("**Labels:** every model output is `PREDICTED`; measured pseudo-bulk deltas are `OBSERVED` and are only populated for held-out perturbations. No metric is shown without its baseline.")
    add("")
    add("**Provenance:**")
    add(f"- Dataset: `{prov['dataset_version']}` (synthetic fixture: {prov['is_fixture']}), {prov['n_genes']} genes x {prov['n_perturbations']} perturbations; splits {prov['splits']} (split unit: `{prov['split_unit']}`)")
    add(f"- Model: `{prov['model_id']}`, checkpoint `{prov['checkpoint_hash']}`")
    add(f"- Seed: {prov['seed']}; cell-eval2 common seed: {stage1['document']['engine']['common_seed']}")
    add("")

    # ------------------------------------------------------------------
    add("## Expected outcome — PASS / FAIL")
    add("")
    rows = [
        [
            "Stage 1: PDS strictly beats Perturbation-Mean",
            "pds_l1 > baseline_mean",
            f"{_fmt(s1['headline']['pds_l1'])} vs {_fmt(s1['baseline_mean']['pds_l1'])}",
            _flag(s1["checks"]["pds_strictly_beats_mean"]),
        ],
        [
            "Stage 1: PDS beats Ridge-Linear",
            "pds_l1 > baseline_ridge",
            f"{_fmt(s1['headline']['pds_l1'])} vs {_fmt(s1['baseline_ridge']['pds_l1'])}",
            _flag(s1["checks"]["pds_beats_ridge"]),
        ],
        [
            "Stage 1: DE overlap beats Ridge-Linear",
            "de_wilcoxon_overlap > baseline_ridge",
            f"{_fmt(s1['headline']['de_wilcoxon_overlap'])} vs {_fmt(s1['baseline_ridge']['de_wilcoxon_overlap'])}",
            _flag(s1["checks"]["des_beats_ridge"]),
        ],
        [
            "Stage 1: expression MAE beats Ridge-Linear",
            "expr_mae < baseline_ridge",
            f"{_fmt(s1['headline']['expr_mae'])} vs {_fmt(s1['baseline_ridge']['expr_mae'])}",
            _flag(s1["checks"]["mae_beats_ridge"]),
        ],
        ["Stage 1: cell-eval2 verdict", "all required checks", str(stage1["verdict"]["cell_eval2_verdict"].get("failed_checks", [])), _flag(s1["pass"])],
    ]
    for line in CELL_LINES:
        d = s2["per_line"][line]
        rows.append(
            [
                f"Stage 2 [{line}]: ALC-AUC beats Uniform Random (rounds 1-10)",
                "ALC-AUC delta > 0 with paired 95% CI above 0",
                f"{_fmt(d['adaptive_alc'])} vs {_fmt(d['random_alc'])}; delta {_fmt(d['adaptive_minus_random'])} CI {_ci(d['adaptive_minus_random_ci'])}; curve ahead in rounds {d['beats_random_rounds']} (round 10 tied by construction after full budget)",
                _flag(d["stage2_pass"]),
            ]
        )
        rows.append(
            [
                f"Stage 2 [{line}]: ALC-AUC beats Ridge-Linear greedy",
                "ALC-AUC delta > 0",
                f"delta {_fmt(d['adaptive_minus_linear'])} CI {_ci(d['adaptive_minus_linear_ci'])}",
                _flag(d["adaptive_minus_linear"] > 0),
            ]
        )
        u = unc_o["per_line"][line]
        rows.append(
            [
                f"Uncertainty [{line}]: predicted uncertainty tracks OOD error",
                "Spearman(pred SD, actual RMSE) > 0 with 95% CI lower > 0",
                f"Spearman {_fmt(u['spearman'])} CI {_ci(u['spearman_ci'])} (p={_fmt(u['spearman_p'], 5)}); coverage@90 {_fmt(u['coverage_90_final_mean'])}",
                _flag(u["tracks_error_ci95"] and u["uncertainty_pass"]),
            ]
        )
    rows.append(["OVERALL", "Stage 1 AND Stage 2 (both lines) AND uncertainty (both lines)", "", _flag(eo["overall_pass"])])
    add(_md_table(["Requirement", "Rule", "Result", "Verdict"], rows))
    add("")
    add(f"**Overall expected-outcome verdict: {'PASS' if eo['overall_pass'] else 'FAIL'}**")
    add("")
    add("> Stage 2 uses the pre-declared blind split `blind_seed={}` with `n_seeds={}` replicate seeds (`blind_seed + 7919*k`), batch size 20, 10 rounds, 32 never-acquired probe perturbations. Round-by-round deltas are reported in Section 2; the pass rule is the pre-declared ALC-AUC (mean over rounds 1-10) paired comparison, not cherry-picked rounds.".format(STAGE2_BLIND_SEED, s2["n_seeds"]))
    add("")

    # ------------------------------------------------------------------
    add("## 1. Stage 1 — perturbation prediction fidelity (cell-eval2, held-out test split)")
    add("")
    proto = stage1["document"]["protocol"]
    add(f"- Evaluated perturbations: **{proto['n_eval_perturbations']}** (`split == '{proto['split']}'`)")
    add(f"- Prediction-to-counts: {proto['prediction_to_counts']}")
    add(f"- cell-eval2 engine: `{stage1['document']['engine']['name']}` version `{stage1['document']['engine']['version']}`, DE backend `{stage1['document']['engine']['de_backend']}`, common random seed `{stage1['document']['engine']['common_seed']}`")
    add("")
    agg = stage1["aggregate"]
    model_order = [m for m in (mid, "baseline_mean", "baseline_ridge", "baseline_knn") if m in agg]
    hdr = ["Metric (direction)"] + model_order
    trows = []
    for m in STAGE1_METRICS:
        trows.append([f"{m} ({METRIC_NOTES[m]})"] + [_fmt(agg[mid_].get(m)) for mid_ in model_order])
    add(_md_table(hdr, trows))
    add("")
    add("### Paired comparisons vs baselines (perturbation bootstrap 95% CI)")
    add("")
    crows = []
    for c in stage1["comparisons"]:
        if c["metric"] not in STAGE1_COMPARED:
            continue
        crows.append(
            [
                c["baseline"],
                c["metric"],
                _fmt(c["headline_mean"]),
                _fmt(c["baseline_mean"]),
                _fmt(c["delta"]),
                _ci([c["ci_low"], c["ci_high"]]),
                "yes" if c["higher_is_better"] else "no",
                "yes" if c["improved_with_95ci"] else "no",
            ]
        )
    add(_md_table(["Baseline", "Metric", "Headline", "Baseline", "Delta", "95% CI", "Higher better", "Improved (CI)"], crows))
    add("")
    add("### Internal evaluator (held-out test split, standardized deltas)")
    add("")
    internal = stage1["internal"]
    irows = []
    for model_id, m in internal["metrics"].items():
        if not m.get("available", True):
            irows.append([model_id, m.get("label", ""), "n/a", "n/a", "n/a", "n/a", "n/a", "n/a"])
            continue
        irows.append(
            [
                model_id,
                m.get("label", ""),
                _fmt(m["pearson_top100"]["mean"]),
                _ci([m["pearson_top100"]["ci_low"], m["pearson_top100"]["ci_high"]]),
                _fmt(m["direction_concordance"]["mean"]),
                _fmt(m["recall_at_1"]["mean"]),
                _fmt(m["coverage_90_raw"]["mean"]),
                _fmt(m["coverage_90_calibrated"]["mean"]),
            ]
        )
    add(_md_table(["Model", "Label", "Pearson@top100", "95% CI", "Direction", "Recall@1", "Cov@90 raw", "Cov@90 calib"], irows))
    add("")
    add(f"Internal `beats_baselines`: **{internal['beats_baselines']}** (failures: {internal.get('failing_baselines', [])}).")
    cal = summary["stage1"]["calibration"]
    add("")
    add("### Uncertainty calibration (Stage 1 conformal scale)")
    add("")
    cal_info = cal.get("calibration", {})
    add(f"- Method: `{cal_info.get('method')}`, scale **{_fmt(cal_info.get('scale'), 4)}**, level {cal_info.get('level')}, target z={_fmt(cal_info.get('z_value'), 4)}")
    add(f"- Calibration-split coverage: raw {_fmt(cal_info.get('raw_coverage_calib'))} -> calibrated {_fmt(cal_info.get('calibrated_coverage_calib'))} over {cal_info.get('n_pairs')} pairs")
    add(f"- Held-out test coverage@90: raw {_fmt(cal['headline_heldout_coverage_90_raw']['mean'])} -> calibrated {_fmt(cal['headline_heldout_coverage_90_calibrated']['mean'])} CI {_ci([cal['headline_heldout_coverage_90_calibrated']['ci_low'], cal['headline_heldout_coverage_90_calibrated']['ci_high']])}")
    add("")
    add("> Note: the raw deep-ensemble SD severely undercovers (calib raw ~0.21); the multiplicative conformal scale fitted on `split == calib` brings calibration coverage to ~0.90 while held-out test coverage is reported above. Full files: `stage1/cell_eval2.json`, `stage1/cell_eval2_comparisons.csv`, `stage1/cell_eval2_per_perturbation.csv`, `stage1/internal_metrics.json`, `stage1/verdict.json`.")
    add("")

    # ------------------------------------------------------------------
    add("## 2. Stage 2 — active learning with the hidden blind oracle (10 rounds, batch 20)")
    add("")
    add("> **Honesty note:** the K562 and RPE1 blind-oracle screens are deterministic *synthetic* Perturb-seq-style screens (parameterized cell-line contexts), not real cell-line measurements. They exist to test the acquisition loop end-to-end and can be swapped live in the API/UI.")
    add("")
    arows = []
    for row in stage2["alc_rows"]:
        arows.append(
            [
                row["cell_line"],
                row["policy"],
                _fmt(row["alc_auc_pearson_top100_mean"]),
                _ci([row["alc_auc_pearson_top100_ci_low"], row["alc_auc_pearson_top100_ci_high"]]),
                _fmt(row["final_pearson_top100_mean"]),
                _fmt(row["final_coverage_90_mean"]),
                _fmt(row["unc_spearman"]),
            ]
        )
    add(_md_table(["Cell line", "Policy", "ALC-AUC Pearson@top100", "95% CI", "Final-round Pearson", "Final Cov@90", "Unc Spearman"], arows))
    add("")
    add("### Adaptive vs baselines (paired across seeds)")
    add("")
    prows = []
    for c in stage2["comparison_rows"]:
        prows.append(
            [
                c["cell_line"],
                f"{c['policy']} vs {c['baseline']}",
                _fmt(c["delta"]),
                _ci([c["ci_low"], c["ci_high"]]),
                "yes" if c["strictly_greater"] else "no",
                c["per_seed_delta"],
            ]
        )
    add(_md_table(["Cell line", "Comparison", "Delta ALC-AUC", "95% CI", "Strictly greater", "Per-seed deltas"], prows))
    add("")
    add("### Round-by-round adaptive minus Uniform Random (Pearson@top100, mean over seeds)")
    add("")
    add("> Round 10 is tied by construction: after 10 rounds every candidate has been acquired (24 init + 10 x 20), so all three policies are fit on the same complete observed set. The acquisition-phase rounds are 1-9; ALC-AUC averages rounds 1-10.")
    add("")
    for line in CELL_LINES:
        add(f"**{line}**")
        add("")
        drows = []
        for row in stage2["delta_rows"]:
            if row["cell_line"] == line and row["policy"] == "adaptive" and row["baseline"] == "random":
                drows.append(
                    [
                        row["round"],
                        _fmt(row["delta_mean"]),
                        _ci([row["delta_ci_low"], row["delta_ci_high"]]),
                        "yes" if row["delta_mean"] > 0 else "no",
                    ]
                )
        add(_md_table(["Round", "Adaptive - Random", "95% CI", "Adaptive ahead"], drows))
        add("")
        v = stage2["verdicts"][line]
        add(f"- Rounds where adaptive mean > random mean: **{v['checks']['beats_random_rounds']}** (round 0 is before any acquisition; rounds 1-10 are acquisition rounds)")
        add(f"- Stage-2 pass (ALC-AUC strictly > random and CI95 lower > 0): **{v['stage2_pass']}**; beats linear strictly: **{v['checks']['alc_auc_strictly_beats_linear']}**")
        add("")
    add("Files: `stage2/blind_oracle_*_seed2026_6seeds.json`, `stage2/learning_curves.csv`, `stage2/alc_auc_summary.csv`, `stage2/comparisons.csv`, `stage2/pairwise_round_delta.csv`, `stage2/verdicts.json`.")
    add("")

    # ------------------------------------------------------------------
    add("## 3. Uncertainty calibration — predicted uncertainty vs actual OOD error")
    add("")
    add(f"Primary metric: {uncertainty['summary']['primary_metric']} (pooled across probe perturbations and seeds at the final round).")
    add("")
    urows = []
    for row in uncertainty["calibration_rows"]:
        urows.append(
            [
                row["cell_line"],
                row["policy"],
                row["n"],
                _fmt(row["spearman"]),
                _ci([row["spearman_ci_low"], row["spearman_ci_high"]]),
                _fmt(row["spearman_p"], 5),
                _fmt(row["pearson"]),
                _fmt(row["alt_top100_error_pearson"]),
                f"{_fmt(row['coverage_90_final_mean'])} {_ci([row['coverage_90_final_ci_low'], row['coverage_90_final_ci_high']])}",
                "yes" if row["tracks_error_ci95"] else "no",
            ]
        )
    add(_md_table(["Cell line", "Policy", "n", "Spearman", "95% CI", "p", "Pearson", "Alt: vs top-100 error (Pearson)", "Final coverage@90", "CI lower > 0"], urows))
    add("")
    for line in CELL_LINES:
        u = unc_o["per_line"][line]
        add(f"- **{line}**: per-seed Spearman = {u['per_seed_spearman']}; Spearman CI {_ci(u['spearman_ci'])}. Positive but modest correlation — uncertainty is informative, not a perfect error predictor.")
    add("")
    add("Files: `uncertainty/uncertainty_calibration.csv`, `uncertainty/uncertainty_by_round.csv`, `uncertainty/uncertainty_vs_error_points.csv`, `uncertainty/uncertainty_summary.json`.")
    add("")

    # ------------------------------------------------------------------
    add("## 4. Unseen data — fresh blind seeds and K562 <-> RPE1 swap (live stage test)")
    add("")
    add(f"Fresh single-seed blind runs for both cell lines at seeds {unseen['unseen_seeds']} (each seed defines a new synthetic screen). Every run is reported below; single-seed runs are noisy and no cherry-picking is applied.")
    add("")
    add(f"- Fresh runs: {unseen['fresh_single_seed_runs']}; full pass: {unseen['fresh_pass_count']}; Stage-2 pass: {unseen['fresh_stage2_pass_count']}; uncertainty pass: {unseen['fresh_uncertainty_pass_count']}; adaptive strictly > random: {unseen['fresh_adaptive_beats_random_strict_count']}; adaptive > random with 95% CI: {unseen['fresh_adaptive_beats_random_ci95_count']}")
    add("")
    frows = []
    for r in unseen["rows"]:
        frows.append(
            [
                r["cell_line"],
                r["blind_seed"],
                _fmt(r["adaptive_alc"]),
                _fmt(r["random_alc"]),
                _fmt(r["linear_alc"]),
                f"{_fmt(r['adaptive_minus_random'])} {_ci([r['adaptive_minus_random_ci_low'], r['adaptive_minus_random_ci_high']])}",
                r["beats_random_rounds"],
                _fmt(r["uncertainty_spearman"]),
                _flag(r["stage2_pass"]),
                _flag(r["uncertainty_pass"]),
                _flag(r["pass"]),
            ]
        )
    add(_md_table(["Cell line", "Blind seed", "Adaptive ALC", "Random ALC", "Linear ALC", "Adaptive-Random (CI)", "Round wins", "Unc Spearman", "Stage2", "Unc", "Pass"], frows))
    add("")
    add("### Cell-line swap: K562 <-> RPE1 generate different screens for the same seed")
    add("")
    srows = []
    for r in unseen["swap_rows"]:
        srows.append(
            [
                r["blind_seed"],
                f"{r['K562_generative_seed']} / {r['RPE1_generative_seed']}",
                f"{r['K562_network_seed']} / {r['RPE1_network_seed']}",
                "yes" if r["generative_seeds_differ"] and r["network_seeds_differ"] else "no",
                _fmt(r["K562_adaptive_alc"]),
                _fmt(r["RPE1_adaptive_alc"]),
                _fmt(r["K562_adaptive_minus_random"]),
                _fmt(r["RPE1_adaptive_minus_random"]),
                _flag(r["K562_pass"]),
                _flag(r["RPE1_pass"]),
            ]
        )
    add(_md_table(["Blind seed", "Generative seed K562/RPE1", "Network seed K562/RPE1", "Screens differ", "K562 ALC", "RPE1 ALC", "K562 A-R", "RPE1 A-R", "K562 pass", "RPE1 pass"], srows))
    add("")
    add(f"All K562/RPE1 screens differ for the same seed: **{unseen['cell_line_swap_all_screens_differ']}**. The official Stage-2 verdict for the expected outcome uses the pre-declared multi-seed `blind_seed={STAGE2_BLIND_SEED}` (Section 2); the fresh single-seed table above demonstrates live swapping on unseen splits. API: `GET /api/v1/oracle/blind?cell_line=K562|RPE1&blind_seed=<int>&n_seeds=<int>`; UI: `LiveOraclePanel` in the web app lets you switch cell line and blind seed live and plots the 10-round curve vs Random and Linear.")
    add("")
    add("Files: `unseen_oracle/unseen_blind_seeds.csv`, `unseen_oracle/cell_line_swap.csv`, `unseen_oracle/runs/<line>_seed<seed>.json`, `unseen_oracle/unseen_runs.json`.")
    add("")

    # ------------------------------------------------------------------
    add("## 5. Ablations — what drove performance")
    add("")
    if ablations is None:
        add("Ablations were skipped in this build (`--skip-ablations`).")
        add("")
    else:
        add("### Stage 1 ablations (same split, trained in memory; stored artifacts untouched)")
        add("")
        a1rows = []
        for r in ablations["stage1_rows"]:
            a1rows.append(
                [
                    r["variant"],
                    r["description"],
                    _fmt(r["internal_pearson_top100_mean"]),
                    _fmt(r["ce_pds_l1"]),
                    _fmt(r["ce_de_wilcoxon_overlap"]),
                    _fmt(r["ce_expr_mae"]),
                    _fmt(r["ce_delta_pearson"]),
                    "yes" if r["ce_stage1_pass"] else "no",
                ]
            )
        add(_md_table(["Variant", "Description", "Internal Pearson@top100", "cell-eval2 PDS L1", "DE overlap", "MAE", "Delta Pearson", "Stage1 pass"], a1rows))
        add("")
        add(f"Production variant reproduces stored checkpoint hash `{ablations['stage1_json']['stored_headline_checkpoint_hash']}`: **{ablations['production_matches_stored']}**.")
        add("")
        add("### Stage 2 acquisition ablations (adaptive variants + baseline references)")
        add("")
        a2rows = []
        for r in ablations["stage2_rows"]:
            a2rows.append(
                [
                    r["cell_line"],
                    r["variant"],
                    r["kind"],
                    r["description"],
                    _fmt(r["alc_auc_mean"]),
                    _ci([r["alc_auc_ci_low"], r["alc_auc_ci_high"]]),
                    _fmt(r["delta_vs_random_mean"]),
                    _ci([r["delta_vs_random_ci_low"], r["delta_vs_random_ci_high"]]),
                    _fmt(r["delta_vs_linear_mean"]),
                    "yes" if r["improved_vs_random"] else "no",
                ]
            )
        add(_md_table(["Cell line", "Variant", "Kind", "Description", "ALC-AUC", "95% CI", "vs Random", "95% CI", "vs Linear", "Improved vs Random"], a2rows))
        add("")
        add(f"Custom production adaptive loop matches official Stage-2 adaptive curve/ALC exactly: **{ablations['stage2_production_matches_official']}**.")
        add("")
        add("Files: `ablations/stage1_ablations.csv`, `ablations/stage1_ablation_comparisons.csv`, `ablations/stage1_ablations.json`, `ablations/stage2_ablations.csv`, `ablations/stage2_ablation_curves.csv`, `ablations/stage2_ablations.json`.")
        add("")

    # ------------------------------------------------------------------
    add("## 6. If we change a gene in the cell, what happens to every gene on the cell body?")
    add("")
    g = gene_summary
    add(f"For every perturbation (CRISPRi knockdown of `target_symbol`), the headline model predicts a standardized transcriptome shift over all {g['counts']['n_genes']} genes. Each gene is placed at its precomputed 3D gene-layout coordinate in the schematic cell body, giving **{g['counts']['n_rows']:,}** perturbation x gene rows and **{g['counts']['n_per_perturbation_files']}** per-perturbation CSV files.")
    add("")
    add("**Labels and units:**")
    add(f"- `PREDICTED`: `predicted_activity` (deep-ensemble mean standardized delta), `predicted_sd_raw`, `predicted_sd_calibrated`, `ci90_low`, `ci90_high`, `predicted_direction`, `is_responder` (`|activity| >= {g['thresholds']['responder']}`), `response_rank`, `uncertainty_rank`.")
    add("- `OBSERVED`: `observed_activity` / `observed_direction` from the measured pseudo-bulk delta, populated **only** for held-out perturbations (`split != 'train'`); blank for training perturbations and never mixed with predicted values.")
    add(f"- Units: {g['units']}")
    add(f"- Geometry: {g['geometry']['disclaimer']} `inner_shell / mid_shell / outer_shell` are equal radial thirds of the schematic shell, not nucleus/cytoplasm/membrane localization.")
    add("")
    add("### Files")
    add("")
    add(_md_table(["File", "Contents"], [
        ["`gene_activity/gene_activity_all.parquet` / `.csv`", f"Combined table ({g['counts']['n_rows']:,} rows) with coordinates and PREDICTED/OBSERVED activity"],
        ["`gene_activity/per_perturbation/<perturbation_id>.csv`", f"One file per knockdown ({g['counts']['n_per_perturbation_files']} files), sorted by predicted activity magnitude"],
        ["`gene_activity/perturbation_index.csv`", "Per-knockdown summary: target activity + 90% CI, effect norm, responders, top up/down genes, most uncertain gene, held-out scores"],
        ["`gene_activity/top_activity_by_perturbation.csv`", "Top-10 up and top-10 down genes per knockdown"],
        ["`gene_activity/gene_body_hotspots.csv`", "Per-gene hotspots across all knockdowns with coordinates and cluster"],
        ["`gene_activity/region_summary.csv`", "Activity/uncertainty aggregated by schematic shell"],
        ["`gene_activity/heldout_validation.csv`", f"PREDICTED vs OBSERVED per held-out test perturbation ({g['counts']['n_test_perturbations']} rows)"],
        ["`gene_activity/summary.json`, `gene_activity/README.md`", "Provenance, column dictionary, validation summary, top hotspots"],
    ]))
    add("")
    add(f"### Held-out validation of the exported table (test split, {g['counts']['n_test_perturbations']} unseen perturbations)")
    add("")
    val = g["heldout_validation"]
    add(_md_table(["Metric", "Exported table", "Stored metrics.json", "Match"], [
        ["Pearson@top100", _fmt(val["pearson_top100_mean"]), _fmt(val["stored_metrics"]["pearson_top100"]), "yes" if val["matches_stored_pearson_top100"] else "no"],
        ["Direction concordance@top100", _fmt(val["direction_concordance_top100_mean"]), _fmt(val["stored_metrics"]["direction_concordance"]), "yes" if val["matches_stored_direction_concordance"] else "no"],
        ["Calibrated coverage@90", _fmt(val["coverage_90_calibrated_mean"]), _fmt(val["stored_metrics"]["coverage_90_calibrated"]), "yes" if val["matches_stored_coverage"] else "no"],
        ["MAE (all genes)", _fmt(val["mae_all_mean"]), "n/a", ""],
        ["RMSE (all genes)", _fmt(val["rmse_all_mean"]), "n/a", ""],
    ]))
    add("")
    add("### Example knockdowns (held-out test split, strongest predicted effect norm)")
    add("")
    ex = _load_perturbation_examples(out_root)
    if ex is not None and len(ex):
        erows = []
        for _, r in ex.iterrows():
            erows.append(
                [
                    r.get("perturbation_id"),
                    r.get("target_symbol"),
                    _fmt(r.get("predicted_target_activity")),
                    f"{_fmt(r.get('predicted_target_ci90_low'))} to {_fmt(r.get('predicted_target_ci90_high'))}",
                    _fmt(r.get("predicted_effect_norm")),
                    int(r.get("predicted_n_responders", 0)),
                    f"{r.get('predicted_top_up_symbol')} ({_fmt(r.get('predicted_top_up_activity'), 3)})",
                    f"{r.get('predicted_top_down_symbol')} ({_fmt(r.get('predicted_top_down_activity'), 3)})",
                    r.get("most_uncertain_symbol"),
                    _fmt(r.get("observed_pearson_top100")),
                ]
            )
        add(_md_table(["Perturbation", "Target knocked down", "Target PREDICTED activity", "90% CI", "Effect norm", "Predicted responders", "Top up gene", "Top down gene", "Most uncertain gene", "OBSERVED Pearson@top100"], erows))
    else:
        add("`perturbation_index.csv` not found.")
    add("")
    add("### Top predicted gene-body hotspots (averaged across all knockdowns)")
    add("")
    hrows = []
    for h in g["top_hotspots"][:10]:
        hrows.append(
            [
                h.get("hotspot_rank"),
                h.get("symbol"),
                _fmt(h.get("mean_abs_activity")),
                _fmt(h.get("max_abs_activity")),
                h.get("max_abs_target_symbol"),
                _fmt(h.get("mean_uncertainty_sd")),
                _fmt(h.get("fraction_responder")),
                f"({_fmt(h.get('x'), 2)}, {_fmt(h.get('y'), 2)}, {_fmt(h.get('z'), 2)})",
                h.get("schematic_region"),
                h.get("cluster_id"),
            ]
        )
    add(_md_table(["Rank", "Gene", "Mean abs activity", "Max abs activity", "Knockdown with max", "Mean unc SD", "Responder fraction", "(x, y, z)", "Schematic region", "Cluster"], hrows))
    add("")

    # ------------------------------------------------------------------
    add("## 7. Correctness / honesty audit")
    add("")
    csum = correctness["summary"]
    add(f"**{csum['n_passed']}/{csum['n_checks']} checks passed** — failed checks: {csum['failed_checks'] if csum['failed_checks'] else 'none'}.")
    add("")
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for c in correctness["checks"]:
        by_cat.setdefault(c["category"], []).append(c)
    crow = []
    for cat, items in by_cat.items():
        crow.append([cat, sum(1 for i in items if i["passed"]), len(items), _flag(all(i["passed"] for i in items))])
    add(_md_table(["Category", "Passed", "Total", "Verdict"], crow))
    add("")
    failed_items = [c for c in correctness["checks"] if not c["passed"]]
    if failed_items:
        add("### Failed checks")
        add("")
        for c in failed_items:
            add(f"- `{c['check_id']}` — {c['description']} — evidence: `{json.dumps(_to_native(c['evidence']), sort_keys=True)[:400]}`")
        add("")
    add("Full audit table with evidence: `correctness_check/correctness_check.md` / `.json` / `audit_checks.csv`.")
    add("")
    add("Caveats (also in `correctness_check.json`):")
    for c in correctness["caveats"]:
        add(f"- {c}")
    add("")

    # ------------------------------------------------------------------
    add("## 8. Reproduce")
    add("")
    add("```powershell")
    add("cd C:\\Users\\CCC\\Desktop\\project\\VirtualCell3D")
    add("$env:PYTHONPATH = 'services/ml'")
    add("$env:PYTHONIOENCODING = 'utf-8'")
    add(".venv\\Scripts\\python.exe -m virtualcell_ml.cli pipeline          # deterministic dataset/model/eval artifacts")
    add(".venv\\Scripts\\python.exe -m virtualcell_ml.cli outputs           # rebuild this outputs/ folder")
    add(".venv\\Scripts\\pytest services/ml/tests -q                         # ML regression tests (incl. fresh-retrain hash check)")
    add("```")
    add("")
    add("Live oracle API (switch cell line or blind seed on stage):")
    add("")
    add("```powershell")
    add("Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/oracle/blind?cell_line=RPE1&blind_seed=2027&n_seeds=1'")
    add("```")
    add("")

    add("## 9. Honest limitations")
    add("")
    add("- The perturbation dataset is the deterministic synthetic fixture `fixture-crispr-pilot` (192 genes, 140 perturbations, 23 held-out test perturbations), not real Perturb-seq data.")
    add("- The K562/RPE1 Stage-2 screens are parameterized synthetic screens; results test the method/protocol, not biology.")
    add("- The uncertainty-error correlation is positive and CI-supported but modest (~0.2); coverage@90 is calibrated on the calibration split.")
    add("- The raw ensemble SD undercovers without conformal scaling (scale ~6.76); both raw and calibrated coverage are reported everywhere.")
    add("- Single-seed fresh blind runs are noisy; the fresh-seed table above reports every run. The official Stage-2 verdict uses the pre-declared multi-seed split.")
    add("- Gene positions are schematic network-layout coordinates, not subcellular localization.")
    add("")
    return "\n".join(lines) + "\n"


def _render_readme(summary: dict[str, Any]) -> str:
    eo = summary["expected_outcome"]
    return f"""# VirtualCell3D outputs

Self-contained, reproducible outputs for the expected outcome and the 100-point rubric.
Everything here was generated from persisted artifacts by
`python -m virtualcell_ml.cli outputs` (see `REPORT.md` for the full write-up).

**Labels:** model outputs are `PREDICTED`; measured pseudo-bulk deltas are `OBSERVED`
(only for held-out perturbations). Cell geometry is schematic, not subcellular localization.

## Index

| Path | What it contains |
|---|---|
| `REPORT.md` | Complete generated report: PASS/FAIL vs expected outcome, all tables, ablations, gene activity, caveats |
| `summary.json` | Machine-readable summary + provenance + rubric mapping |
| `stage1/` | cell-eval2 + internal evaluation of the headline model vs Mean/Ridge/KNN baselines on the held-out test split |
| `stage2/` | 10-round blind-oracle learning curves (adaptive vs Uniform Random vs Ridge-Linear), ALC-AUC, per-round deltas |
| `uncertainty/` | Predicted uncertainty vs actual OOD error (Spearman/Pearson + CI, coverage, per-round, per-point CSV) |
| `unseen_oracle/` | Fresh single-seed blind splits (seeds {summary['unseen_oracle']['unseen_seeds']}) and K562 <-> RPE1 swap evidence |
| `ablations/` | Stage 1 loss/prior ablations and Stage 2 acquisition ablations |
| `gene_activity/` | Gene-activity-on-cell-body per perturbation: combined table, per-perturbation CSVs, index, hotspots, region summary, held-out validation |
| `correctness_check/` | Automated PASS/FAIL audit (leakage, reproducibility, artifacts, labels, gene-activity integrity) |

## Current verdict summary

- Stage 1 cell-eval2: **{'PASS' if eo['stage1']['pass'] else 'FAIL'}**
- Stage 2 ALC-AUC beats Uniform Random (both lines, seeds 1-10): **{'PASS' if eo['stage2']['pass_both_lines'] else 'FAIL'}**
- Uncertainty tracks OOD error (both lines): **{'PASS' if eo['uncertainty']['pass_both_lines'] else 'FAIL'}**
- Overall expected outcome: **{'PASS' if eo['overall_pass'] else 'FAIL'}**

## Query examples

```python
import pandas as pd
# All genes for one knockdown, sorted by predicted |activity|:
df = pd.read_csv("gene_activity/per_perturbation/<perturbation_id>.csv")
# All knockdowns for one gene (hotspot lookup):
all_df = pd.read_parquet("gene_activity/gene_activity_all.parquet")
hot = all_df[all_df["symbol"] == "GENE_SYMBOL"].sort_values("predicted_abs_activity", ascending=False)
```

## Regenerate

```powershell
cd C:\\Users\\CCC\\Desktop\\project\\VirtualCell3D
$env:PYTHONPATH = 'services/ml'
$env:PYTHONIOENCODING = 'utf-8'
.venv\\Scripts\\python.exe -m virtualcell_ml.cli outputs
```
"""


def write_reports(
    out_root: Path,
    *,
    cfg: Any,
    dataset: Any,
    stage1: dict[str, Any],
    stage2: dict[str, Any],
    uncertainty: dict[str, Any],
    unseen: dict[str, Any],
    ablations: dict[str, Any] | None,
    gene_summary: dict[str, Any],
    correctness: dict[str, Any],
    runtime_sec: float,
) -> dict[str, Any]:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    summary = _to_native(
        _section_summary(
            cfg,
            dataset,
            stage1,
            stage2,
            uncertainty,
            unseen,
            ablations,
            gene_summary,
            correctness,
            runtime_sec,
        )
    )
    with_meta = {
        **summary,
        "report_md": "REPORT.md",
        "readme_md": "README.md",
        "sections": {
            "stage1": "stage1/",
            "stage2": "stage2/",
            "uncertainty": "uncertainty/",
            "unseen_oracle": "unseen_oracle/",
            "ablations": "ablations/",
            "gene_activity": "gene_activity/",
            "correctness_check": "correctness_check/",
        },
    }
    _write_json(out_root / "summary.json", with_meta)
    report = _render_report(
        with_meta,
        stage1,
        stage2,
        uncertainty,
        unseen,
        ablations,
        gene_summary,
        correctness,
        out_root,
        cfg,
    )
    (out_root / "REPORT.md").write_text(report, encoding="utf-8")
    (out_root / "README.md").write_text(_render_readme(with_meta), encoding="utf-8")
    return with_meta

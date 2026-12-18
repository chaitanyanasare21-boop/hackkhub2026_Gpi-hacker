"""Static results website builder for the ``outputs/`` audit bundle.

Reads the JSON / CSV / Parquet files produced by :mod:`virtualcell_ml.outputs` and emits a
self-contained static site (HTML + CSS + JS + embedded ``data/site_data.js``) into
``outputs/site/``. The FastAPI app serves it at ``/outputs-site/`` and the raw bundle at
``/outputs-files/``. No external CDNs or network access are required.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ASSETS_DIR = Path(__file__).resolve().parent / "site_assets"

RUBRIC_TITLES: dict[str, tuple[str, int]] = {
    "active_learning_gain_30": ("Active-learning gain (Stage 2)", 30),
    "perturbation_prediction_fidelity_25": ("Perturbation prediction fidelity (Stage 1)", 25),
    "uncertainty_calibration_20": ("Uncertainty calibration", 20),
    "scientific_engineering_rigor_15": ("Scientific and engineering rigor", 15),
    "biologist_triage_ux_10": ("Biologist triage UX", 10),
}

DOWNLOAD_ORDER = [
    "top-level",
    "stage1",
    "stage2",
    "uncertainty",
    "unseen_oracle",
    "unseen_oracle/runs",
    "ablations",
    "gene_activity",
    "gene_activity/per_perturbation",
    "correctness_check",
]


def _default_outputs_root() -> Path:
    return (Path(__file__).resolve().parents[3] / "outputs").resolve()


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """DataFrame -> JSON-safe list of records (NaN/NaT -> null, native Python scalars)."""
    if df is None or len(df) == 0:
        return []
    return json.loads(df.to_json(orient="records", double_precision=10))


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    return pd.read_csv(path)


def _fmt_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _flatten_pairs(obj: Any, prefix: str, out: list[str], depth: int = 0) -> None:
    if isinstance(obj, dict):
        if depth > 4:
            out.append(f"{prefix}=…")
            return
        for key, val in obj.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            _flatten_pairs(val, name, out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        if all(not isinstance(x, (dict, list, tuple)) for x in obj):
            out.append(f"{prefix}=[{', '.join(_fmt_scalar(x) for x in obj)}]")
        else:
            out.append(f"{prefix}=[{len(obj)} items]")
    else:
        out.append(f"{prefix}={_fmt_scalar(obj)}")


def _fmt4(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _verdict_cards(summary: dict[str, Any]) -> list[dict[str, Any]]:
    eo = summary.get("expected_outcome", {})
    st1 = eo.get("stage1", {})
    st2 = eo.get("stage2", {})
    unc = eo.get("uncertainty", {})
    cs = summary.get("correctness", {}).get("summary", {})
    headline = st1.get("headline", {})
    b_mean = st1.get("baseline_mean", {})
    b_ridge = st1.get("baseline_ridge", {})
    per_line = st2.get("per_line", {})
    cards = [
        {
            "label": "Overall expected outcome",
            "pass": bool(eo.get("overall_pass")),
            "value": "PASS" if eo.get("overall_pass") else "FAIL",
            "text": (
                f"Stage 1 cell-eval2 + Stage 2 blind oracle (blind_seed={st2.get('blind_seed')}, "
                f"n_seeds={st2.get('n_seeds')}) + uncertainty + correctness audit"
            ),
        },
        {
            "label": "Stage 1 — perturbation fidelity (cell-eval2)",
            "pass": bool(st1.get("pass")),
            "value": "PASS" if st1.get("pass") else "FAIL",
            "text": (
                f"PDS {_fmt4(headline.get('pds_l1'))} vs Mean {_fmt4(b_mean.get('pds_l1'))} / "
                f"Ridge {_fmt4(b_ridge.get('pds_l1'))} · DE overlap {_fmt4(headline.get('de_wilcoxon_overlap'))} "
                f"vs {_fmt4(b_mean.get('de_wilcoxon_overlap'))} · MAE {_fmt4(headline.get('expr_mae'))} vs "
                f"{_fmt4(b_mean.get('expr_mae'))} · {st1.get('n_test_perturbations')} unseen test perturbations"
            ),
        },
    ]
    if per_line:
        k = per_line.get("K562", {})
        r = per_line.get("RPE1", {})
        cards.append(
            {
                "label": "Stage 2 — active-learning gain (both lines)",
                "pass": bool(st2.get("pass_both_lines")),
                "value": "PASS" if st2.get("pass_both_lines") else "FAIL",
                "text": (
                    f"K562 adaptive {_fmt4(k.get('adaptive_alc'))} vs random {_fmt4(k.get('random_alc'))} / "
                    f"linear {_fmt4(k.get('linear_alc'))} · RPE1 adaptive {_fmt4(r.get('adaptive_alc'))} vs "
                    f"random {_fmt4(r.get('random_alc'))} / linear {_fmt4(r.get('linear_alc'))}"
                ),
            }
        )
    unc_per_line = summary.get("uncertainty", {}).get("per_line", {})
    if unc_per_line:
        ku = unc_per_line.get("K562", {})
        ru = unc_per_line.get("RPE1", {})
        cards.append(
            {
                "label": "Uncertainty tracks OOD error (both lines)",
                "pass": bool(unc.get("pass_both_lines")),
                "value": "PASS" if unc.get("pass_both_lines") else "FAIL",
                "text": (
                    f"Spearman(predicted SD, actual RMSE): K562 ρ={_fmt4(ku.get('spearman'), 3)} · "
                    f"RPE1 ρ={_fmt4(ru.get('spearman'), 3)} · coverage@90 "
                    f"{_fmt4(ku.get('coverage_90_final_mean'), 3)} / {_fmt4(ru.get('coverage_90_final_mean'), 3)}"
                ),
            }
        )
    cards.append(
        {
            "label": "Correctness audit",
            "pass": bool(cs.get("all_passed")),
            "value": f"{cs.get('n_passed', 0)} / {cs.get('n_checks', 0)}",
            "text": "zero-leakage, split, calibration, baseline, checkpoint, schema and gene-activity cross-checks",
        }
    )
    return cards


def _rubric_cards(summary: dict[str, Any]) -> list[dict[str, Any]]:
    cards = []
    for key, item in (summary.get("rubric_mapping") or {}).items():
        title, points = RUBRIC_TITLES.get(key, (key, 0))
        pairs: list[str] = []
        _flatten_pairs(item.get("result", {}), "", pairs, 0)
        cards.append(
            {
                "key": key,
                "title": title,
                "points": points,
                "criteria": item.get("criteria", ""),
                "evidence": item.get("evidence", []),
                "result": pairs[:60],
            }
        )
    order = list(RUBRIC_TITLES)
    cards.sort(key=lambda c: order.index(c["key"]) if c["key"] in order else len(order))
    return cards


def _gene_activity_data(root: Path, summary: dict[str, Any]) -> dict[str, Any]:
    ga_dir = root / "gene_activity"
    ga_summary = summary.get("gene_activity", {})
    result: dict[str, Any] = {
        "counts": ga_summary.get("counts", {}),
        "labels": ga_summary.get("labels", {}),
        "units": ga_summary.get("units", ""),
        "thresholds": ga_summary.get("thresholds", {}),
        "heldout_validation": ga_summary.get("heldout_validation", {}),
        "top_hotspots": ga_summary.get("top_hotspots", []),
        "files": ga_summary.get("files", {}),
        "genes": [],
        "shells": [],
        "perturbations": [],
        "activity": [],
        "hotspots": [],
        "regions": [],
        "heldout": [],
    }
    hotspots_path = ga_dir / "gene_body_hotspots.csv"
    if not hotspots_path.is_file():
        return result

    hs = pd.read_csv(hotspots_path)
    hs_sorted = hs.sort_values("gene_id").reset_index(drop=True)
    scale_series = hs_sorted["radius"] / hs_sorted["radius_normalized"]
    max_radius = float(scale_series.median())
    genes = []
    for row in hs_sorted.itertuples(index=False):
        genes.append(
            {
                "id": int(row.gene_id),
                "symbol": str(row.symbol),
                "x": round(float(row.x) / max_radius, 4),
                "y": round(float(row.y) / max_radius, 4),
                "z": round(float(row.z) / max_radius, 4),
                "rn": round(float(row.radius_normalized), 4),
                "region": str(row.schematic_region),
                "cluster": int(row.cluster_id),
                "hvg": bool(row.is_hvg),
                "rank": int(row.hotspot_rank),
            }
        )
    result["genes"] = genes

    shells = []
    for region in ("inner_shell", "mid_shell", "outer_shell"):
        sub = hs_sorted[hs_sorted["schematic_region"] == region]
        if len(sub):
            shells.append(
                {
                    "name": region,
                    "max_r": round(float(sub["radius_normalized"].max()), 4),
                    "n_genes": int(len(sub)),
                }
            )
    shells.sort(key=lambda s: s["max_r"])
    result["shells"] = shells

    idx_df = _read_csv(ga_dir / "perturbation_index.csv")
    if idx_df is not None and len(idx_df):
        result["perturbations"] = _records(idx_df)
    pert_ids = [str(p["perturbation_id"]) for p in result["perturbations"]]

    all_path = ga_dir / "gene_activity_all.parquet"
    if all_path.is_file() and pert_ids:
        ga_df = pd.read_parquet(all_path)
        pos = {g["id"]: i for i, g in enumerate(genes)}
        n_genes = len(genes)
        grouped = {str(pid): grp for pid, grp in ga_df.groupby("perturbation_id", sort=False)}
        activity = []
        for pid in pert_ids:
            grp = grouped.get(pid)
            pred = [0.0] * n_genes
            sd = [0.0] * n_genes
            obs: list[float | None] = [None] * n_genes
            if grp is not None:
                grp = grp.sort_values("gene_id")
                for gid, a_val, sd_val, o_val in zip(
                    grp["gene_id"].astype(int),
                    grp["predicted_activity"],
                    grp["predicted_sd_calibrated"],
                    grp["observed_activity"],
                ):
                    i = pos.get(int(gid))
                    if i is None:
                        continue
                    pred[i] = round(float(a_val), 4)
                    sd[i] = round(float(sd_val), 4)
                    obs[i] = None if pd.isna(o_val) else round(float(o_val), 4)
            activity.append({"p": pid, "a": pred, "sd": sd, "o": obs})
        result["activity"] = activity

    hotspot_cols = [
        "hotspot_rank",
        "gene_id",
        "symbol",
        "community",
        "is_hvg",
        "schematic_region",
        "cluster_id",
        "mean_predicted_activity",
        "mean_abs_activity",
        "max_abs_activity",
        "max_abs_perturbation_id",
        "max_abs_target_symbol",
        "max_abs_signed_activity",
        "fraction_responder",
        "mean_uncertainty_sd",
        "n_perturbations",
    ]
    present = [c for c in hotspot_cols if c in hs.columns]
    result["hotspots"] = _records(hs.sort_values("hotspot_rank")[present])

    regions_df = _read_csv(ga_dir / "region_summary.csv")
    result["regions"] = _records(regions_df)
    heldout_df = _read_csv(ga_dir / "heldout_validation.csv")
    result["heldout"] = _records(heldout_df)
    return result


def _collect_downloads(root: Path, site_dir: Path) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    resolved_site = site_dir.resolve()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            path.resolve().relative_to(resolved_site)
            continue
        except ValueError:
            pass
        rel = path.relative_to(root)
        if len(rel.parts) == 1:
            group = "top-level"
        elif len(rel.parts) == 2:
            group = rel.parts[0]
        else:
            group = "/".join(rel.parts[:2])
        groups.setdefault(group, []).append({"path": rel.as_posix(), "bytes": path.stat().st_size})

    ordered: list[dict[str, Any]] = []
    for group in DOWNLOAD_ORDER:
        if group not in groups:
            continue
        files = sorted(groups.pop(group), key=lambda f: f["path"])
        ordered.append({"group": group, "files": files, "bytes": sum(f["bytes"] for f in files)})
    for group in sorted(groups):
        files = sorted(groups[group], key=lambda f: f["path"])
        ordered.append({"group": group, "files": files, "bytes": sum(f["bytes"] for f in files)})
    return ordered


def collect_site_data(root: Path, site_dir: Path) -> dict[str, Any]:
    """Assemble the JSON payload embedded into ``data/site_data.js``."""
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    prov = summary.get("provenance", {})
    stage1_summary = summary.get("stage1", {})
    stage2_summary = summary.get("stage2", {})
    unc_summary = summary.get("uncertainty", {})
    unseen_summary = summary.get("unseen_oracle", {})
    abl_summary = summary.get("ablations") or {}
    corr_summary = summary.get("correctness", {})

    stage1 = {
        "verdict": stage1_summary.get("cell_eval2_verdict", {}),
        "internal": stage1_summary.get("internal", {}),
        "calibration": stage1_summary.get("calibration", {}),
        "aggregate": _records(_read_csv(root / "stage1" / "cell_eval2_aggregate.csv")),
        "comparisons": _records(_read_csv(root / "stage1" / "cell_eval2_comparisons.csv")),
        "internal_models": _records(_read_csv(root / "stage1" / "internal_model_table.csv")),
    }

    curves: dict[str, dict[str, list[dict[str, Any]]]] = {}
    curves_df = _read_csv(root / "stage2" / "learning_curves.csv")
    if curves_df is not None and len(curves_df):
        for line, grp_line in curves_df.groupby("cell_line", sort=True):
            curves[str(line)] = {}
            for policy, grp_pol in grp_line.groupby("policy", sort=False):
                grp_pol = grp_pol.sort_values("round")
                curves[str(line)][str(policy)] = [
                    {
                        "round": int(r.round),
                        "budget": int(r.budget),
                        "n_seeds": int(r.n_seeds),
                        "mean": float(r.pearson_top100_mean),
                        "lo": float(r.pearson_top100_ci_low),
                        "hi": float(r.pearson_top100_ci_high),
                        "mae": float(r.mae_mean),
                    }
                    for r in grp_pol.itertuples(index=False)
                ]

    blind_seed = stage2_summary.get("blind_seed")
    n_seeds = stage2_summary.get("n_seeds")
    blind_seeds = ", ".join(str(int(blind_seed) + 7919 * k) for k in range(int(n_seeds))) if blind_seed is not None and n_seeds else ""
    stage2 = {
        "blind_seed": blind_seed,
        "n_seeds": n_seeds,
        "blind_seeds": blind_seeds,
        "per_line": stage2_summary.get("per_line", {}),
        "verdicts": stage2_summary.get("verdicts", {}),
        "curves": curves,
        "round_delta": _records(_read_csv(root / "stage2" / "pairwise_round_delta.csv")),
        "comparisons": _records(_read_csv(root / "stage2" / "comparisons.csv")),
        "alc_rows": _records(_read_csv(root / "stage2" / "alc_auc_summary.csv")),
    }

    points: dict[str, dict[str, dict[str, list[float]]]] = {}
    points_df = _read_csv(root / "uncertainty" / "uncertainty_vs_error_points.csv")
    if points_df is not None and len(points_df):
        for (line, policy), grp in points_df.groupby(["cell_line", "policy"], sort=True):
            points.setdefault(str(line), {})[str(policy)] = {
                "x": [round(float(v), 6) for v in grp["predicted_uncertainty_rms_sd"]],
                "y": [round(float(v), 6) for v in grp["actual_rmse"]],
            }
    uncertainty = {
        "pass_both_lines": unc_summary.get("pass_both_lines"),
        "primary_metric": unc_summary.get("primary_metric"),
        "per_line": unc_summary.get("per_line", {}),
        "calibration": _records(_read_csv(root / "uncertainty" / "uncertainty_calibration.csv")),
        "by_round": _records(_read_csv(root / "uncertainty" / "uncertainty_by_round.csv")),
        "points": points,
    }

    unseen = {
        key: unseen_summary.get(key)
        for key in (
            "unseen_seeds",
            "fresh_single_seed_runs",
            "fresh_pass_count",
            "fresh_stage2_pass_count",
            "fresh_uncertainty_pass_count",
            "fresh_adaptive_beats_random_strict_count",
            "fresh_adaptive_beats_random_ci95_count",
            "per_cell_line",
            "cell_line_swap_all_screens_differ",
            "note",
            "rows",
            "swap_rows",
        )
    }

    ablations = {
        "stage1_rows": abl_summary.get("stage1_rows", []),
        "stage2_rows": abl_summary.get("stage2_rows", []),
        "curves": _records(_read_csv(root / "ablations" / "stage2_ablation_curves.csv")),
        "production_matches_stored_checkpoint": abl_summary.get("production_matches_stored_checkpoint"),
        "stage2_production_matches_official": abl_summary.get("stage2_production_matches_official", {}),
    }

    checks_df = _read_csv(root / "correctness_check" / "audit_checks.csv")
    correctness = {
        "summary": corr_summary.get("summary", {}),
        "caveats": corr_summary.get("caveats", []),
        "checks": _records(checks_df),
    }

    gene_activity = _gene_activity_data(root, summary)

    generated_at = summary.get("generated_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")
    data: dict[str, Any] = {
        "meta": {
            "generated_at": generated_at,
            # deterministic: site generation timestamp mirrors the bundle build time
            "site_generated_at": generated_at,
            "runtime_sec": summary.get("runtime_sec"),
            "schema": "vcell-outputs-site-v1",
        },
        "provenance": prov,
        "labels": summary.get("labels", {"predicted": "PREDICTED", "observed": "OBSERVED"}),
        "expected_outcome": summary.get("expected_outcome", {}),
        "verdicts": _verdict_cards(summary),
        "rubric": _rubric_cards(summary),
        "caveats": corr_summary.get("caveats", []),
        "stage1": stage1,
        "stage2": stage2,
        "uncertainty": uncertainty,
        "unseen": unseen,
        "ablations": ablations,
        "gene_activity": gene_activity,
        "correctness": correctness,
        "downloads": _collect_downloads(root, site_dir),
    }
    return data


def build_outputs_site(out_root: Path | str | None = None, site_dir: Path | str | None = None) -> dict[str, Any]:
    """Generate the static results website from an ``outputs/`` folder.

    Returns a small manifest dict describing the generated site.
    """
    root = Path(out_root).resolve() if out_root else _default_outputs_root()
    summary_path = root / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"outputs summary not found at {summary_path}; run the outputs command first")
    site = Path(site_dir).resolve() if site_dir else root / "site"
    (site / "assets").mkdir(parents=True, exist_ok=True)
    (site / "data").mkdir(parents=True, exist_ok=True)

    data = collect_site_data(root, site)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    (site / "data" / "site_data.js").write_text("window.VCELL_SITE_DATA = " + payload + ";\n", encoding="utf-8")

    shutil.copyfile(ASSETS_DIR / "index.html", site / "index.html")
    shutil.copyfile(ASSETS_DIR / "style.css", site / "assets" / "style.css")
    shutil.copyfile(ASSETS_DIR / "app.js", site / "assets" / "app.js")

    files = sorted(p for p in site.rglob("*") if p.is_file())
    manifest = {
        "site_dir": str(site),
        "index": str(site / "index.html"),
        "generated_at": data["meta"]["site_generated_at"],
        "schema": data["meta"]["schema"],
        "overall_pass": bool((data.get("expected_outcome") or {}).get("overall_pass")),
        "n_files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "counts": {
            "genes": len(data["gene_activity"].get("genes", [])),
            "perturbations": len(data["gene_activity"].get("perturbations", [])),
            "gene_activity_rows": len(data["gene_activity"].get("activity", [])),
            "audit_checks": len(data["correctness"].get("checks", [])),
            "unseen_runs": len((data.get("unseen") or {}).get("rows", []) or []),
        },
    }
    (site / "site_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest

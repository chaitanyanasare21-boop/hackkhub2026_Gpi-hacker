"""Gene-activity-on-cell-body outputs: what happens to every gene in the cell body
when a target gene is perturbed (CRISPRi knockdown).

For each perturbation in ``dataset.perturbations`` this module maps the model's
predicted standardized transcriptome shift (ensemble mean + calibrated predictive
SD) onto the precomputed 3D gene layout (``layout.bin``) and writes:

  - ``per_perturbation/<perturbation_id>.csv`` : one file per knockdown, all genes
    with predicted activity, direction, 90% interval, uncertainty rank, responder
    flag, schematic cell-body coordinates (x, y, z, radius, region, cluster) and --
    for held-out perturbations only -- the OBSERVED activity.
  - ``gene_activity_all.parquet`` / ``gene_activity_all.csv`` : the combined table.
  - ``perturbation_index.csv`` : per-knockdown summary (target activity, effect
    norm, responders, top up/down genes, most uncertain gene, held-out scores).
  - ``top_activity_by_perturbation.csv`` : top-10 up / top-10 down genes per knockdown.
  - ``gene_body_hotspots.csv`` : per-gene hotspots aggregated across knockdowns.
  - ``region_summary.csv`` : activity/uncertainty aggregated by schematic shell.
  - ``heldout_validation.csv`` : PREDICTED vs OBSERVED on the held-out test split
    (recomputed from the exported table and cross-checked against stored metrics).
  - ``summary.json`` / ``README.md``.

Honesty rules (mirrors the API / UI contract):
  - Every model output is labeled PREDICTED; observed deltas are labeled OBSERVED
    and are only populated for perturbations whose split is not ``train``.
  - Gene positions are the schematic network-similarity layout, NOT subcellular
    localization (disclaimer from ``layout.py``).
  - Activity units are standardized deltas: (perturbed pseudo-bulk log1p-normalized
    expression - control mean) / control SD (ddof=1).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .codec import unpack_bundle
from .config import PipelineConfig
from .layout import LAYOUT_DISCLAIMER, layout_etag
from .metrics import pearson, top_k_indices
from .preprocess import DatasetArtifacts

RESPONDER_THRESHOLD = 0.5  # |predicted standardized delta| >= threshold (matches API)
Z90 = 1.6448536269514722
ACCEPTED_LABELS = {"predicted": "PREDICTED", "observed": "OBSERVED"}


def load_layout_arrays(dataset_dir: Path) -> dict[str, Any]:
    """Decode ``layout.bin`` into positions/clusters/centroids + header + etag."""
    data = (Path(dataset_dir) / "layout.bin").read_bytes()
    header, arrays = unpack_bundle(data)
    positions = np.asarray(arrays["positions"], dtype=np.float64).reshape(-1, 3)
    clusters = np.asarray(arrays["clusters"]).reshape(-1).astype(np.int64)
    centroids = np.asarray(arrays["cluster_centroids"], dtype=np.float64).reshape(-1, 3)
    return {
        "header": header,
        "positions": positions,
        "clusters": clusters,
        "centroids": centroids,
        "etag": layout_etag(data),
        "n_genes": int(positions.shape[0]),
    }


def load_headline_predictions(
    predictions_parquet: Path, dataset: DatasetArtifacts, model_id: str
) -> dict[str, np.ndarray]:
    """Return matrix views ``mean``, ``sd_raw``, ``sd_calibrated`` (n_pert, n_genes)."""
    df = pd.read_parquet(predictions_parquet)
    sub = df[df["model_id"].astype(str) == str(model_id)]
    if sub.empty:
        raise ValueError(f"model {model_id!r} not found in {predictions_parquet}")
    pert_ids = dataset.perturbations["perturbation_id"].astype(str).tolist()
    n_genes = int(dataset.meta["n_genes"])
    cols = np.arange(n_genes)
    out: dict[str, np.ndarray] = {}
    for key, col in (
        ("mean", "predicted_mean"),
        ("sd_raw", "predicted_sd"),
        ("sd_calibrated", "predicted_sd_calibrated"),
    ):
        piv = sub.pivot(index="perturbation_id", columns="gene_id", values=col)
        piv = piv.reindex(index=pert_ids, columns=cols)
        arr = piv.to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError(f"non-finite values in {col} for {model_id}")
        out[key] = arr
    return out


def _direction(values: np.ndarray) -> np.ndarray:
    return np.where(values > 0, "up", np.where(values < 0, "down", "unchanged"))


def _schematic_region(radius: np.ndarray, r_min: float, r_max: float) -> np.ndarray:
    third = (r_max - r_min) / 3.0
    return np.where(
        radius <= r_min + third,
        "inner_shell",
        np.where(radius <= r_min + 2.0 * third, "mid_shell", "outer_shell"),
    )


def build_gene_activity(
    dataset: DatasetArtifacts,
    cfg: PipelineConfig,
    out_dir: Path,
    *,
    model_id: str | None = None,
    write_per_perturbation: bool = True,
) -> dict[str, Any]:
    """Write the gene-activity-on-cell-body outputs into ``out_dir`` and return summary."""
    model_id = model_id or cfg.model_id
    out_dir = Path(out_dir)
    per_dir = out_dir / "per_perturbation"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_dir.mkdir(parents=True, exist_ok=True)

    model_dir = cfg.artifact_dir / "models" / model_id
    model_info = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    preds = load_headline_predictions(model_dir / "predictions.parquet", dataset, model_id)
    layout = load_layout_arrays(dataset.dataset_dir)
    positions = layout["positions"]
    clusters = layout["clusters"]
    if positions.shape[0] != int(dataset.meta["n_genes"]):
        raise ValueError("layout gene count does not match dataset")

    genes = dataset.genes.sort_values("gene_id").reset_index(drop=True)
    n_genes = int(dataset.meta["n_genes"])
    if len(genes) != n_genes:
        raise ValueError("gene table length mismatch")
    pert = dataset.perturbations.reset_index(drop=True)
    n_pert = len(pert)

    # ---- gene-level layout table ----
    radius = np.linalg.norm(positions, axis=1)
    r_min = 1.12 * float(cfg.nucleus_radius)
    r_max = 0.92 * float(cfg.cell_radius)
    region = _schematic_region(radius, r_min, r_max)
    gene_base = pd.DataFrame(
        {
            "gene_id": np.arange(n_genes, dtype=np.int64),
            "symbol": genes["symbol"].astype(str).to_numpy(),
            "community": genes["community"].to_numpy(dtype=np.int64),
            "is_hvg": genes["is_hvg"].to_numpy(dtype=bool),
            "control_mean": genes["control_mean"].to_numpy(dtype=np.float64),
            "x": positions[:, 0],
            "y": positions[:, 1],
            "z": positions[:, 2],
            "radius": radius,
            "radius_normalized": radius / float(cfg.cell_radius),
            "schematic_region": region,
            "cluster_id": clusters,
        }
    )

    mean = preds["mean"]
    sd_raw = preds["sd_raw"]
    sd_cal = preds["sd_calibrated"]
    obs_all = np.asarray(dataset.delta_matrix, dtype=np.float64)
    splits = pert["split"].astype(str).to_numpy()
    is_held_out = splits != "train"

    frames: list[pd.DataFrame] = []
    for row in range(n_pert):
        p_mean = mean[row]
        p_abs = np.abs(p_mean)
        p_sd = sd_cal[row]
        held = bool(is_held_out[row])
        df = gene_base.copy()
        df.insert(0, "is_held_out", held)
        df.insert(0, "split", splits[row])
        df.insert(0, "target_symbol", str(pert.loc[row, "target_symbol"]))
        df.insert(0, "target_gene_id", int(pert.loc[row, "target_gene_id"]))
        df.insert(0, "perturbation_id", str(pert.loc[row, "perturbation_id"]))
        df["is_target"] = df["gene_id"].to_numpy(dtype=np.int64) == int(pert.loc[row, "target_gene_id"])
        df["predicted_activity"] = p_mean
        df["predicted_abs_activity"] = p_abs
        df["predicted_direction"] = _direction(p_mean)
        df["predicted_sd_raw"] = sd_raw[row]
        df["predicted_sd_calibrated"] = p_sd
        df["ci90_low"] = p_mean - Z90 * p_sd
        df["ci90_high"] = p_mean + Z90 * p_sd
        df["is_responder"] = p_abs >= RESPONDER_THRESHOLD
        df["response_rank"] = (-p_abs).argsort(kind="stable").argsort(kind="stable") + 1
        df["uncertainty_rank"] = (-p_sd).argsort(kind="stable").argsort(kind="stable") + 1
        if held:
            ob = obs_all[row]
            df["observed_activity"] = ob
            df["observed_abs_activity"] = np.abs(ob)
            df["observed_direction"] = _direction(ob)
        else:
            df["observed_activity"] = np.nan
            df["observed_abs_activity"] = np.nan
            df["observed_direction"] = None
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)
    all_df = all_df.sort_values(["perturbation_id", "response_rank"]).reset_index(drop=True)

    # ---- combined tables ----
    all_df.to_parquet(out_dir / "gene_activity_all.parquet", index=False)
    all_df.to_csv(out_dir / "gene_activity_all.csv", index=False)

    if write_per_perturbation:
        per_cols = [
            "gene_id", "symbol", "community", "is_target", "predicted_activity",
            "predicted_abs_activity", "predicted_direction", "predicted_sd_raw",
            "predicted_sd_calibrated", "ci90_low", "ci90_high", "is_responder",
            "response_rank", "uncertainty_rank", "observed_activity",
            "observed_abs_activity", "observed_direction", "x", "y", "z", "radius",
            "radius_normalized", "schematic_region", "cluster_id", "control_mean", "is_hvg",
        ]
        for pid, sub in all_df.groupby("perturbation_id", sort=True):
            sub = sub.sort_values(["predicted_abs_activity", "gene_id"], ascending=[False, True])
            sub[per_cols].to_csv(per_dir / f"{pid}.csv", index=False)

    # ---- per-perturbation index + top activity ----
    index_rows: list[dict[str, Any]] = []
    top_rows: list[dict[str, Any]] = []
    for row in range(n_pert):
        pid = str(pert.loc[row, "perturbation_id"])
        sub = all_df[all_df["perturbation_id"] == pid]
        target_id = int(pert.loc[row, "target_gene_id"])
        target = sub[sub["gene_id"] == target_id].iloc[0]
        held = bool(is_held_out[row])
        p_mean = mean[row]
        ob = obs_all[row]
        responders = sub[sub["is_responder"]]
        up_sub = sub[sub["predicted_activity"] > 0].sort_values("predicted_activity", ascending=False)
        down_sub = sub[sub["predicted_activity"] < 0].sort_values("predicted_activity", ascending=True)
        worst_unc = sub.sort_values(["predicted_sd_calibrated", "gene_id"], ascending=[False, True]).iloc[0]
        idx_top_k = top_k_indices(ob, min(cfg.top_k_primary, n_genes)) if held else None
        p100 = pearson(p_mean[idx_top_k], ob[idx_top_k]) if held else float("nan")
        entry: dict[str, Any] = {
            "perturbation_id": pid,
            "target_symbol": str(pert.loc[row, "target_symbol"]),
            "target_gene_id": target_id,
            "community": int(pert.loc[row, "community"]),
            "split": splits[row],
            "is_held_out": held,
            "is_test": splits[row] == "test",
            "predicted_effect_norm": float(np.linalg.norm(p_mean)),
            "predicted_n_responders": int(len(responders)),
            "predicted_n_up_responders": int((responders["predicted_activity"] > 0).sum()),
            "predicted_n_down_responders": int((responders["predicted_activity"] < 0).sum()),
            "predicted_target_activity": float(target["predicted_activity"]),
            "predicted_target_sd_calibrated": float(target["predicted_sd_calibrated"]),
            "predicted_target_ci90_low": float(target["ci90_low"]),
            "predicted_target_ci90_high": float(target["ci90_high"]),
            "predicted_top_up_symbol": str(up_sub.iloc[0]["symbol"]) if len(up_sub) else "",
            "predicted_top_up_activity": float(up_sub.iloc[0]["predicted_activity"]) if len(up_sub) else float("nan"),
            "predicted_top_down_symbol": str(down_sub.iloc[0]["symbol"]) if len(down_sub) else "",
            "predicted_top_down_activity": float(down_sub.iloc[0]["predicted_activity"]) if len(down_sub) else float("nan"),
            "most_uncertain_symbol": str(worst_unc["symbol"]),
            "most_uncertain_sd_calibrated": float(worst_unc["predicted_sd_calibrated"]),
            "mean_uncertainty_sd": float(sd_cal[row].mean()),
            "observed_effect_norm": float(np.linalg.norm(ob)) if held else float("nan"),
            "observed_target_activity": float(ob[target_id]) if held else float("nan"),
            "observed_pearson_top100": p100,
        }
        index_rows.append(entry)

        for direction, frame in (("up", up_sub), ("down", down_sub)):
            for rank, (_, g) in enumerate(frame.head(10).iterrows(), start=1):
                top_rows.append(
                    {
                        "perturbation_id": pid,
                        "target_symbol": str(pert.loc[row, "target_symbol"]),
                        "split": splits[row],
                        "is_held_out": held,
                        "direction": direction,
                        "rank": rank,
                        "gene_id": int(g["gene_id"]),
                        "symbol": str(g["symbol"]),
                        "predicted_activity": float(g["predicted_activity"]),
                        "predicted_sd_calibrated": float(g["predicted_sd_calibrated"]),
                        "ci90_low": float(g["ci90_low"]),
                        "ci90_high": float(g["ci90_high"]),
                        "is_responder": bool(g["is_responder"]),
                        "is_target": bool(g["is_target"]),
                        "schematic_region": str(g["schematic_region"]),
                        "cluster_id": int(g["cluster_id"]),
                        "observed_activity": float(ob[int(g["gene_id"])]) if held else float("nan"),
                    }
                )

    index_df = pd.DataFrame(index_rows)
    index_df.to_csv(out_dir / "perturbation_index.csv", index=False)
    pd.DataFrame(top_rows).to_csv(out_dir / "top_activity_by_perturbation.csv", index=False)

    # ---- hotspots + region summary ----
    max_idx = all_df.groupby("gene_id")["predicted_abs_activity"].idxmax()
    max_rows = all_df.loc[max_idx].set_index("gene_id")
    grp = all_df.groupby("gene_id")
    hotspots = gene_base.copy()
    hotspots["mean_predicted_activity"] = grp["predicted_activity"].mean().to_numpy()
    hotspots["mean_abs_activity"] = grp["predicted_abs_activity"].mean().to_numpy()
    hotspots["max_abs_activity"] = grp["predicted_abs_activity"].max().to_numpy()
    hotspots["max_abs_perturbation_id"] = hotspots["gene_id"].map(max_rows["perturbation_id"]).to_numpy()
    hotspots["max_abs_target_symbol"] = hotspots["gene_id"].map(max_rows["target_symbol"]).to_numpy()
    hotspots["max_abs_signed_activity"] = hotspots["gene_id"].map(max_rows["predicted_activity"]).to_numpy()
    hotspots["fraction_responder"] = grp["is_responder"].mean().to_numpy()
    hotspots["mean_uncertainty_sd"] = grp["predicted_sd_calibrated"].mean().to_numpy()
    hotspots["n_perturbations"] = grp["perturbation_id"].nunique().to_numpy()
    hotspots = hotspots.sort_values(["mean_abs_activity", "gene_id"], ascending=[False, True]).reset_index(drop=True)
    hotspots.insert(0, "hotspot_rank", np.arange(1, len(hotspots) + 1, dtype=np.int64))
    hotspots.to_csv(out_dir / "gene_body_hotspots.csv", index=False)

    region_df = (
        all_df.groupby("schematic_region")
        .agg(
            n_genes=("gene_id", "nunique"),
            n_rows=("gene_id", "size"),
            mean_abs_activity=("predicted_abs_activity", "mean"),
            max_abs_activity=("predicted_abs_activity", "max"),
            mean_uncertainty_sd=("predicted_sd_calibrated", "mean"),
            responder_events=("is_responder", "sum"),
        )
        .reindex(["inner_shell", "mid_shell", "outer_shell"])
        .reset_index()
    )
    region_df.to_csv(out_dir / "region_summary.csv", index=False)

    # ---- held-out validation (test split only) ----
    test_rows = []
    test_mask = splits == "test"
    test_idx = np.where(test_mask)[0]
    for row in test_idx:
        p_mean = mean[row]
        ob = obs_all[row]
        k1 = min(cfg.top_k_primary, n_genes)
        k2 = min(cfg.top_k_secondary, n_genes)
        idx1 = top_k_indices(ob, k1)
        idx2 = top_k_indices(ob, k2)
        diff = p_mean - ob
        tid = int(pert.loc[row, "target_gene_id"])
        test_rows.append(
            {
                "perturbation_id": str(pert.loc[row, "perturbation_id"]),
                "target_symbol": str(pert.loc[row, "target_symbol"]),
                "effect_norm": float(pert.loc[row, "effect_norm"]),
                "pearson_top100": pearson(p_mean[idx1], ob[idx1]),
                "pearson_top500": pearson(p_mean[idx2], ob[idx2]),
                "direction_concordance_top100": float((np.sign(p_mean[idx1]) == np.sign(ob[idx1])).mean()),
                "mae_all": float(np.abs(diff).mean()),
                "rmse_all": float(np.sqrt(np.mean(diff**2))),
                "predicted_target_activity": float(p_mean[tid]),
                "observed_target_activity": float(ob[tid]),
                "predicted_effect_norm": float(np.linalg.norm(p_mean)),
                "observed_effect_norm": float(np.linalg.norm(ob)),
                "coverage_90_calibrated": float(
                    (np.abs(diff) <= Z90 * sd_cal[row]).mean()
                ),
                "mean_sd_calibrated": float(sd_cal[row].mean()),
            }
        )
    heldout_df = pd.DataFrame(test_rows)
    heldout_df.to_csv(out_dir / "heldout_validation.csv", index=False)

    stored_metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    headline_stored = stored_metrics["metrics"][model_id]
    val_summary = {
        "split": "test",
        "n_perturbations": int(len(heldout_df)),
        "pearson_top100_mean": float(heldout_df["pearson_top100"].mean()),
        "pearson_top500_mean": float(heldout_df["pearson_top500"].mean()),
        "direction_concordance_top100_mean": float(heldout_df["direction_concordance_top100"].mean()),
        "mae_all_mean": float(heldout_df["mae_all"].mean()),
        "rmse_all_mean": float(heldout_df["rmse_all"].mean()),
        "coverage_90_calibrated_mean": float(heldout_df["coverage_90_calibrated"].mean()),
        "target_activity_pearson": pearson(
            heldout_df["predicted_target_activity"].to_numpy(),
            heldout_df["observed_target_activity"].to_numpy(),
        ),
        "stored_metrics": {
            "pearson_top100": float(headline_stored["pearson_top100"]["mean"]),
            "pearson_top500": float(headline_stored["pearson_top500"]["mean"]),
            "direction_concordance": float(headline_stored["direction_concordance"]["mean"]),
            "coverage_90_calibrated": float(headline_stored["coverage_90_calibrated"]["mean"]),
        },
    }
    # Stored metrics were computed from float64 arrays; predictions.parquet round-trips the
    # mean as float32, so allow a small numerical tolerance for the recomputed cross-check.
    storage_atol = 1e-6
    val_summary["matches_stored_pearson_top100"] = bool(
        abs(val_summary["pearson_top100_mean"] - val_summary["stored_metrics"]["pearson_top100"]) <= storage_atol
    )
    val_summary["matches_stored_direction_concordance"] = bool(
        abs(val_summary["direction_concordance_top100_mean"] - val_summary["stored_metrics"]["direction_concordance"]) <= storage_atol
    )
    val_summary["matches_stored_coverage"] = bool(
        abs(val_summary["coverage_90_calibrated_mean"] - val_summary["stored_metrics"]["coverage_90_calibrated"]) <= storage_atol
    )

    summary: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "labels": ACCEPTED_LABELS,
        "units": (
            "Standardized delta: (perturbed pseudo-bulk log1p-normalized expression - control mean) "
            "/ control SD (ddof=1). predicted_activity is the PREDICTED ensemble mean; "
            "observed_activity is the OBSERVED pseudo-bulk delta on held-out perturbations."
        ),
        "provenance": {
            "dataset_id": dataset.dataset_id,
            "dataset_version": dataset.dataset_version,
            "model_id": model_id,
            "model_checkpoint_hash": model_info.get("checkpoint_hash"),
            "calibration_status": model_info.get("calibration_status"),
            "layout_etag": layout["etag"],
            "layout_version": layout["header"].get("layout_version"),
            "gene_index_hash": layout["header"].get("gene_index_hash"),
            "seed": int(cfg.seed),
            "code_commit": model_info.get("code_commit"),
        },
        "geometry": {
            "schematic": True,
            "disclaimer": LAYOUT_DISCLAIMER,
            "cell_radius": float(cfg.cell_radius),
            "nucleus_radius": float(cfg.nucleus_radius),
            "schematic_shell_r_min": r_min,
            "schematic_shell_r_max": r_max,
            "regions": "inner_shell / mid_shell / outer_shell are equal radial thirds of the schematic shell",
        },
        "thresholds": {
            "responder": RESPONDER_THRESHOLD,
            "z90": Z90,
            "top_k_primary": int(cfg.top_k_primary),
            "top_k_secondary": int(cfg.top_k_secondary),
        },
        "counts": {
            "n_genes": n_genes,
            "n_perturbations": n_pert,
            "n_rows": int(len(all_df)),
            "n_per_perturbation_files": int(all_df["perturbation_id"].nunique()),
            "n_held_out_perturbations": int(is_held_out.sum()),
            "n_test_perturbations": int(test_mask.sum()),
        },
        "columns": {
            "predicted_activity": "PREDICTED ensemble mean standardized delta",
            "predicted_sd_raw": "PREDICTED raw deep-ensemble SD",
            "predicted_sd_calibrated": "PREDICTED conformal-calibrated SD (for 90% intervals)",
            "ci90_low / ci90_high": "predicted_activity +/- z90 * predicted_sd_calibrated",
            "predicted_direction": "up / down / unchanged sign of predicted_activity",
            "response_rank": "rank within perturbation by |predicted_activity| (1 = strongest)",
            "uncertainty_rank": "rank within perturbation by predicted_sd_calibrated (1 = most uncertain)",
            "is_responder": "|predicted_activity| >= responder threshold",
            "observed_activity": "OBSERVED standardized delta; populated only when split != 'train'",
            "x, y, z, radius, schematic_region, cluster_id": "schematic gene-network layout positions (not subcellular localization)",
        },
        "heldout_validation": val_summary,
        "top_hotspots": hotspots.head(15).to_dict(orient="records"),
        "files": {
            "combined_parquet": "gene_activity_all.parquet",
            "combined_csv": "gene_activity_all.csv",
            "per_perturbation_dir": "per_perturbation/",
            "perturbation_index": "perturbation_index.csv",
            "top_activity": "top_activity_by_perturbation.csv",
            "gene_body_hotspots": "gene_body_hotspots.csv",
            "region_summary": "region_summary.csv",
            "heldout_validation": "heldout_validation.csv",
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(_gene_activity_readme(summary), encoding="utf-8")
    return summary


def _gene_activity_readme(summary: dict[str, Any]) -> str:
    prov = summary["provenance"]
    counts = summary["counts"]
    val = summary["heldout_validation"]
    return f"""# Gene activity on the cell body

**What this answers:** if we knock down (CRISPRi) a target gene, what is the predicted
activity of every gene positioned in the cell body?

For each of the {counts['n_perturbations']} perturbations, the headline model predicts a
standardized transcriptome shift over all {counts['n_genes']} genes. Each gene's
PREDICTED activity is placed at its precomputed 3D gene-layout coordinate in the
schematic cell body, giving `{counts['n_rows']:,}` perturbation x gene rows.

## Labels and units

- **PREDICTED** = `predicted_activity` (deep-ensemble mean standardized delta),
  `predicted_sd_raw`, `predicted_sd_calibrated`, `ci90_low`, `ci90_high`.
- **OBSERVED** = `observed_activity` (pseudo-bulk standardized delta measured in the
  screen). Populated **only** for held-out perturbations (`split != "train"`); empty
  for training perturbations. Never mixed with predicted values.
- Units: standardized delta = (perturbed pseudo-bulk log1p expression - control mean)
  / control SD (ddof=1). A negative value on the target gene means knockdown.
- `is_responder`: `|predicted_activity| >= {summary['thresholds']['responder']}`.
- `response_rank`: 1 = strongest |predicted activity| within the perturbation.
- `uncertainty_rank`: 1 = most uncertain gene (highest calibrated SD) in the perturbation.

## Schematic geometry disclaimer

{summary['geometry']['disclaimer']}

`x, y, z, radius, schematic_region, cluster_id` come from `layout.bin` (network-similarity
layout constrained to the cell shell). `inner_shell / mid_shell / outer_shell` are equal
radial thirds of that schematic shell - they are **not** nucleus/cytoplasm/membrane
localization. The target gene is flagged with `is_target = True`.

## Files

| File | Contents |
|---|---|
| `gene_activity_all.parquet` / `.csv` | Combined table: {counts['n_rows']:,} rows ({counts['n_perturbations']} perturbations x {counts['n_genes']} genes) |
| `per_perturbation/<perturbation_id>.csv` | One file per knockdown ({counts['n_per_perturbation_files']} files), sorted by predicted activity magnitude |
| `perturbation_index.csv` | Per-knockdown summary: target activity + 90% CI, effect norm, responders, top up/down genes, most uncertain gene, held-out scores |
| `top_activity_by_perturbation.csv` | Top-10 up and top-10 down genes per knockdown |
| `gene_body_hotspots.csv` | Per-gene hotspots across all knockdowns with coordinates |
| `region_summary.csv` | Activity/uncertainty aggregated by schematic shell |
| `heldout_validation.csv` | PREDICTED vs OBSERVED per held-out **test** perturbation (23 rows) |
| `summary.json` | Provenance, column dictionary, validation summary, top hotspots |

## Held-out validation (test split, {val['n_perturbations']} unseen perturbations)

- Pearson@top{summary['thresholds']['top_k_primary']}: {val['pearson_top100_mean']:.4f} (stored metric: {val['stored_metrics']['pearson_top100']:.4f}, match: {val['matches_stored_pearson_top100']})
- Direction concordance@top100: {val['direction_concordance_top100_mean']:.4f}
- MAE (all genes): {val['mae_all_mean']:.4f}
- 90% calibrated coverage: {val['coverage_90_calibrated_mean']:.4f}

## Provenance

- Dataset: `{prov['dataset_version']}` (synthetic fixture)
- Model: `{prov['model_id']}`, checkpoint `{prov['model_checkpoint_hash']}`
- Layout: `{prov['layout_version']}`, etag `{prov['layout_etag']}`
- Seed: {prov['seed']}, code commit: `{prov['code_commit']}`

## Example

```python
import pandas as pd
df = pd.read_csv("gene_activity/per_perturbation/PERT_GENE000.csv")
print(df.head(10))  # strongest predicted activities for this knockdown
```
"""

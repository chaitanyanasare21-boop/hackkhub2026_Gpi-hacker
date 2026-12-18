"""Command line entry point: ``python -m virtualcell_ml.cli <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import PipelineConfig

logger = logging.getLogger("virtualcell_ml")


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def cmd_build_fixture(args: argparse.Namespace) -> int:
    cfg = PipelineConfig.from_env()
    if args.seed is not None:
        cfg.seed = args.seed
    if args.genes:
        cfg.n_genes = args.genes
    if args.perturbations:
        cfg.n_perturbations = args.perturbations
    from .fixture import generate_fixture

    result = generate_fixture(cfg, cfg.raw_dir / f"{cfg.dataset_id}.h5ad")
    print(json.dumps({"h5ad": str(result.h5ad_path), "digest": result.content_digest, "n_cells": result.n_cells}, indent=2))
    return 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    cfg = PipelineConfig.from_env()
    if args.seed is not None:
        cfg.seed = args.seed
    if args.epochs:
        cfg.epochs = args.epochs
    if args.ensemble_size:
        cfg.ensemble_size = args.ensemble_size
    from .pipeline import run_all

    summary = run_all(cfg, force=args.force, skip_sim=args.skip_sim)
    print(json.dumps(summary, indent=2, default=str))
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    cfg = PipelineConfig.from_env()
    cfg.dataset_id = args.dataset_id
    from .network import build_network
    from .preprocess import ingest_h5ad

    h5ad = Path(args.h5ad).expanduser().resolve()
    if not h5ad.exists():
        print(f"error: {h5ad} not found", file=sys.stderr)
        return 2
    import anndata as ad

    adata = ad.read_h5ad(h5ad, backed="r")
    n_genes = int(adata.n_vars)
    var = adata.var.copy()
    symbols = (
        var["symbol"].astype(str).tolist()
        if "symbol" in var.columns
        else var.index.astype(str).tolist()
    )
    adata.file.close()
    cfg.n_genes = n_genes

    network = None
    meta_note = "synthetic-fallback"
    if args.edges and args.annotations:
        network, meta_note = _load_external_metadata(
            Path(args.edges), Path(args.annotations), symbols, seed=cfg.seed
        )
    if network is None:
        logger.warning(
            "No usable --edges/--annotations supplied; using a seeded synthetic network for "
            "feature construction (gene_metadata_source=synthetic-fallback)."
        )
        network = build_network(n_genes, min(cfg.n_communities, max(1, n_genes // 8)), cfg.seed)

    dataset = ingest_h5ad(
        h5ad, cfg, network=network, fixture=False, dataset_name=args.dataset_id
    )
    dataset.meta["gene_metadata_source"] = meta_note
    (dataset.dataset_dir / "dataset.json").write_text(json.dumps(dataset.meta, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "dataset_id": dataset.dataset_id,
                "dataset_version": dataset.dataset_version,
                "splits": dataset.meta["splits"],
                "gene_metadata_source": meta_note,
            },
            indent=2,
        )
    )
    return 0


def _load_external_metadata(edges_path: Path, annotations_path: Path, symbols: list[str], seed: int):
    """Load external network metadata (edges parquet/csv; annotations parquet/csv/json).

    Edge columns: src_symbol, dst_symbol, weight (symbols mapped to gene order).
    Annotation columns: symbol, community (int), go_cc, go_bp (lists or ';'-joined strings).
    Returns (NetworkMetadata | None, source_label).
    """
    import numpy as np
    import pandas as pd

    from .network import NetworkMetadata

    def _read(path: Path) -> pd.DataFrame:
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        if path.suffix == ".json":
            return pd.read_json(path)
        return pd.read_csv(path)

    try:
        edges = _read(edges_path)
        ann = _read(annotations_path)
    except Exception as exc:  # pragma: no cover - defensive IO
        logger.error("failed to read external metadata: %s", exc)
        return None, "external-invalid"

    sym_to_id = {s: i for i, s in enumerate(symbols)}
    required_edges = {"src_symbol", "dst_symbol", "weight"}
    required_ann = {"symbol", "community", "go_cc", "go_bp"}
    if not required_edges.issubset(edges.columns) or not required_ann.issubset(ann.columns):
        logger.error(
            "external metadata missing columns: edges needs %s, annotations needs %s",
            sorted(required_edges),
            sorted(required_ann),
        )
        return None, "external-invalid"

    n = len(symbols)
    adjacency = np.zeros((n, n), dtype=np.float64)
    src = edges["src_symbol"].astype(str).map(sym_to_id)
    dst = edges["dst_symbol"].astype(str).map(sym_to_id)
    valid = src.notna() & dst.notna()
    unmapped = int((~valid).sum())
    if unmapped:
        logger.warning("dropping %d edges with unmapped symbols", unmapped)
    for s, d, w in zip(src[valid].astype(int), dst[valid].astype(int), edges.loc[valid, "weight"].astype(float)):
        if s != d:
            adjacency[s, d] = adjacency[d, s] = float(w)
    edges_norm = pd.DataFrame(
        {
            "src": np.minimum(src[valid].astype(int), dst[valid].astype(int)).to_numpy(dtype=np.int32),
            "dst": np.maximum(src[valid].astype(int), dst[valid].astype(int)).to_numpy(dtype=np.int32),
            "weight": edges.loc[valid, "weight"].astype(np.float32).to_numpy(),
        }
    ).sort_values(["src", "dst"]).reset_index(drop=True)

    def _terms(value) -> list[str]:
        if isinstance(value, (list, tuple, np.ndarray)):
            return [str(v) for v in value]
        if isinstance(value, str) and value.strip():
            return [t.strip() for t in value.split(";") if t.strip()]
        return []

    ann = ann.drop_duplicates(subset=["symbol"]).set_index(ann["symbol"].astype(str))
    community = np.zeros(n, dtype=np.int16)
    go_cc: list[list[str]] = [[] for _ in range(n)]
    go_bp: list[list[str]] = [[] for _ in range(n)]
    for s, gid in sym_to_id.items():
        if s in ann.index:
            row = ann.loc[s]
            community[gid] = int(row["community"])
            go_cc[gid] = _terms(row["go_cc"])
            go_bp[gid] = _terms(row["go_bp"])
    metadata = NetworkMetadata(
        adjacency=adjacency,
        edges=edges_norm,
        community=community,
        go_cc=go_cc,
        go_bp=go_bp,
        cc_terms=[],
        bp_terms=[],
    )
    return metadata, "external"


def cmd_al_simulate(args: argparse.Namespace) -> int:
    cfg = PipelineConfig.from_env()
    if args.seed is not None:
        cfg.seed = args.seed
    from .pipeline import load_written_dataset, run_simulation_stage

    dataset = load_written_dataset(cfg, args.dataset)
    result = run_simulation_stage(
        dataset,
        cfg,
        n_seeds=args.seeds,
        budget=args.budget,
        batch_size=args.batch_size,
        pool_size=args.pool_size,
    )
    summary = {
        c["policy"]: {
            "auc_hit_recovery": c["auc_hit_recovery"],
            "auc_recall_at_1": c["auc_recall_at_1"],
        }
        for c in result["curves"]
    }
    print(json.dumps({"dataset_version": result["dataset_version"], "seeds": result["n_seeds"], "policies": summary, "comparisons": result["comparisons"]}, indent=2))
    return 0


def cmd_eval_show(args: argparse.Namespace) -> int:
    cfg = PipelineConfig.from_env()
    metrics_path = cfg.artifact_dir / "models" / (args.model or cfg.model_id) / "metrics.json"
    if not metrics_path.exists():
        print(f"error: {metrics_path} not found; run the pipeline first", file=sys.stderr)
        return 2
    doc = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows = []
    for model_id, m in doc["metrics"].items():
        if not m.get("available", True):
            rows.append({"model": model_id, "available": False})
            continue
        rows.append(
            {
                "model": model_id,
                "pearson_top100": m["pearson_top100"],
                "pearson_top500": m["pearson_top500"],
                "recall_at_1": m["recall_at_1"]["mean"],
                "recall_at_5": m["recall_at_5"]["mean"],
                "chance_recall_at_1": m["chance_recall_at_1"],
                "direction_concordance": m["direction_concordance"]["mean"],
                "coverage_90_calibrated": m["coverage_90_calibrated"]["mean"],
            }
        )
    print(json.dumps({"beats_baselines": doc["beats_baselines"], "failing_baselines": doc["failing_baselines"], "models": rows}, indent=2))
    return 0


def cmd_outputs(args: argparse.Namespace) -> int:
    from .outputs import build_outputs

    cfg = PipelineConfig.from_env()
    if getattr(args, "seed", None) is not None:
        cfg.seed = args.seed
    summary = build_outputs(
        cfg,
        out_dir=args.out_dir,
        n_seeds=args.seeds,
        skip_ablations=args.skip_ablations,
    )
    eo = summary["expected_outcome"]
    out_resolved = Path(args.out_dir).resolve() if args.out_dir else (cfg.artifact_dir.parent / "outputs").resolve()
    compact = {
        "out_dir": str(out_resolved),
        "site": str(out_resolved / "site"),
        "overall_pass": eo["overall_pass"],
        "stage1_pass": eo["stage1"]["pass"],
        "stage2_pass_both_lines": eo["stage2"]["pass_both_lines"],
        "uncertainty_pass_both_lines": eo["uncertainty"]["pass_both_lines"],
        "correctness": summary["correctness"]["summary"],
        "gene_activity_counts": summary["gene_activity"]["counts"],
        "runtime_sec": summary["runtime_sec"],
    }
    print(json.dumps(compact, indent=2))
    return 0


def cmd_outputs_site(args: argparse.Namespace) -> int:
    from .outputs_site import build_outputs_site

    manifest = build_outputs_site(args.out_dir)
    print(json.dumps(manifest, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vcell-ml", description="VirtualCell3D ML pipeline CLI")
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fix = sub.add_parser("build-fixture", help="generate the synthetic .h5ad fixture")
    p_fix.add_argument("--seed", type=int)
    p_fix.add_argument("--genes", type=int)
    p_fix.add_argument("--perturbations", type=int)
    p_fix.set_defaults(func=cmd_build_fixture)

    p_pipe = sub.add_parser("pipeline", help="run the full deterministic pipeline")
    p_pipe.add_argument("--seed", type=int)
    p_pipe.add_argument("--force", action="store_true", help="regenerate the fixture even if present")
    p_pipe.add_argument("--skip-sim", action="store_true", help="skip the active-learning simulation")
    p_pipe.add_argument("--epochs", type=int)
    p_pipe.add_argument("--ensemble-size", type=int)
    p_pipe.set_defaults(func=cmd_pipeline)

    p_ing = sub.add_parser("ingest", help="ingest an external .h5ad and preprocess to Parquet")
    p_ing.add_argument("--h5ad", required=True)
    p_ing.add_argument("--dataset-id", required=True)
    p_ing.add_argument("--edges")
    p_ing.add_argument("--annotations")
    p_ing.set_defaults(func=cmd_ingest)

    p_sim = sub.add_parser("al-simulate", help="re-run the seed-reproducible AL policy simulation")
    p_sim.add_argument("--seed", type=int)
    p_sim.add_argument("--seeds", type=int, help="number of seeds (default 50)")
    p_sim.add_argument("--budget", type=int)
    p_sim.add_argument("--batch-size", type=int)
    p_sim.add_argument("--pool-size", type=int)
    p_sim.add_argument("--dataset")
    p_sim.set_defaults(func=cmd_al_simulate)

    p_eval = sub.add_parser("eval-show", help="print held-out metrics with baselines")
    p_eval.add_argument("--model")
    p_eval.set_defaults(func=cmd_eval_show)

    p_out = sub.add_parser("outputs", help="build the outputs/ audit folder (stage1, stage2, uncertainty, ablations, gene activity, correctness)")
    p_out.add_argument("--out-dir", help="output directory (default: VirtualCell3D/outputs)")
    p_out.add_argument("--seeds", type=int, default=6, help="Stage-2 replicate seeds (default 6)")
    p_out.add_argument("--skip-ablations", action="store_true", help="skip the ablation runs (faster)")
    p_out.add_argument("--seed", type=int)
    p_out.set_defaults(func=cmd_outputs)

    p_site = sub.add_parser("outputs-site", help="build the static results website from outputs/ (served at /outputs-site/)")
    p_site.add_argument("--out-dir", help="outputs directory (default: VirtualCell3D/outputs)")
    p_site.set_defaults(func=cmd_outputs_site)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(getattr(args, "verbose", False))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

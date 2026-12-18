"""Artifact store: reads the ML pipeline's manifest and serves precomputed tables/vectors.

All numeric vectors leave the API as float32 little-endian bundles (see virtualcell_ml.codec).
The frontend never sees cell-level data; only gene-level aggregates and precomputed metrics.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from virtualcell_ml.codec import pack_bundle, peek_header

from .config import Settings, get_settings
from .provenance import build_provenance

RESPONDER_THRESHOLD = 0.5  # |predicted standardized delta| above which a gene is a responder
BASELINE_NOTE = (
    "Every predicted vector is returned beside baselines fitted on the same training split: "
    "perturbation-agnostic mean delta, ridge on network embeddings, kNN transfer over the network."
)


class StoreNotReady(RuntimeError):
    """Raised when artifacts/manifest.json is missing (pipeline has not been run)."""


class DatasetNotFound(LookupError):
    pass


class PerturbationNotFound(LookupError):
    pass


class ModelNotFound(LookupError):
    pass


class LayoutVersionNotFound(LookupError):
    pass


@dataclass
class DatasetView:
    dataset_id: str
    meta: dict[str, Any]
    genes: pd.DataFrame
    annotations: pd.DataFrame
    edges: pd.DataFrame
    perturbations: pd.DataFrame
    delta_matrix: np.ndarray  # (M, G) float64, rows aligned to perturbations
    gene_ids: np.ndarray
    symbols: list[str]
    layout_bytes: bytes
    layout_header: dict[str, Any]
    layout_etag: str
    _pert_index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._pert_index = {pid: i for i, pid in enumerate(self.perturbations["perturbation_id"].tolist())}


@dataclass
class ModelView:
    model_id: str
    info: dict[str, Any]
    metrics: dict[str, Any]
    predictions: dict[str, dict[str, np.ndarray]]
    pert_ids: list[str]


class ArtifactStore:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.artifact_dir: Path = self.settings.resolved_artifact_dir
        self._lock = threading.RLock()
        self._manifest: dict[str, Any] = {}
        self._manifest_mtime: float = 0.0
        self._datasets: dict[str, DatasetView] = {}
        self._models: dict[str, ModelView] = {}
        self._simulation_cache: dict[str, dict[str, Any]] = {}
        self._loaded = False

    # ------------------------------------------------------------- loading
    @property
    def loaded(self) -> bool:
        return self._loaded

    def _manifest_path(self) -> Path:
        return self.artifact_dir / "manifest.json"

    def refresh_if_changed(self) -> None:
        path = self._manifest_path()
        mtime = path.stat().st_mtime if path.exists() else 0.0
        if not self._loaded or mtime != self._manifest_mtime:
            self.reload()

    def reload(self) -> None:
        with self._lock:
            path = self._manifest_path()
            if not path.exists():
                self._loaded = False
                self._manifest = {}
                self._datasets = {}
                self._models = {}
                return
            self._manifest = json.loads(path.read_text(encoding="utf-8"))
            self._manifest_mtime = path.stat().st_mtime
            self._datasets = {}
            self._models = {}
            self._simulation_cache = {}
            for ds_id, entry in self._manifest.get("datasets", {}).items():
                self._datasets[ds_id] = self._load_dataset(ds_id, entry)
            for model_id, entry in self._manifest.get("models", {}).items():
                self._models[model_id] = self._load_model(model_id, entry)
            self._loaded = True

    def _ensure(self) -> None:
        if not self._loaded:
            self.refresh_if_changed()
        if not self._loaded:
            raise StoreNotReady(
                f"artifacts not found at {self.artifact_dir}; run `python -m virtualcell_ml.cli pipeline` first"
            )

    def _load_dataset(self, dataset_id: str, entry: dict[str, Any]) -> DatasetView:
        ds_dir = self.artifact_dir / entry.get("dataset_dir", f"datasets/{dataset_id}")
        meta = json.loads((ds_dir / "dataset.json").read_text(encoding="utf-8"))
        genes = pd.read_parquet(ds_dir / "genes.parquet").sort_values("gene_id").reset_index(drop=True)
        annotations = pd.read_parquet(ds_dir / "annotations.parquet").sort_values("gene_id").reset_index(drop=True)
        edges = pd.read_parquet(ds_dir / "network_edges.parquet")
        perturbations = pd.read_parquet(ds_dir / "perturbations.parquet").sort_values("perturbation_id").reset_index(drop=True)
        deltas = pd.read_parquet(ds_dir / "deltas.parquet")
        n_genes = int(meta["n_genes"])
        n_pert = len(perturbations)
        pivot = deltas.pivot(index="perturbation_id", columns="gene_id", values="observed_delta")
        pivot = pivot.loc[perturbations["perturbation_id"].tolist(), np.arange(n_genes)]
        delta_matrix = pivot.to_numpy(dtype=np.float64)
        layout_path = ds_dir / "layout.bin"
        layout_bytes = layout_path.read_bytes() if layout_path.exists() else b""
        layout_header: dict[str, Any] = peek_header(layout_bytes) if layout_bytes else {}
        etag = "vcell-layout-" + hashlib.sha256(layout_bytes).hexdigest()[:16] if layout_bytes else "none"
        return DatasetView(
            dataset_id=dataset_id,
            meta=meta,
            genes=genes,
            annotations=annotations,
            edges=edges,
            perturbations=perturbations,
            delta_matrix=delta_matrix,
            gene_ids=genes["gene_id"].to_numpy(dtype=np.int64),
            symbols=genes["symbol"].astype(str).tolist(),
            layout_bytes=layout_bytes,
            layout_header=layout_header,
            layout_etag=etag,
        )

    def _load_model(self, model_id: str, entry: dict[str, Any]) -> ModelView:
        model_dir = self.artifact_dir / entry.get("dir", f"models/{model_id}")
        info_path = model_dir / "model.json"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        metrics_path = model_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        pred_path = model_dir / "predictions.parquet"
        predictions: dict[str, dict[str, np.ndarray]] = {}
        pert_ids: list[str] = []
        if pred_path.exists():
            df = pd.read_parquet(pred_path)
            for mid, sub in df.groupby("model_id", sort=False):
                pids = sorted(sub["perturbation_id"].unique().tolist())
                gids = sorted(sub["gene_id"].unique().tolist())
                piv_mean = sub.pivot(index="perturbation_id", columns="gene_id", values="predicted_mean").loc[pids, gids]
                piv_sd = sub.pivot(index="perturbation_id", columns="gene_id", values="predicted_sd").loc[pids, gids]
                piv_cal = sub.pivot(index="perturbation_id", columns="gene_id", values="predicted_sd_calibrated").loc[pids, gids]
                predictions[str(mid)] = {
                    "mean": piv_mean.to_numpy(dtype=np.float32),
                    "sd": piv_sd.to_numpy(dtype=np.float32),
                    "sd_cal": piv_cal.to_numpy(dtype=np.float32),
                    "pert_ids": np.asarray(pids, dtype=object),
                    "gene_ids": np.asarray(gids, dtype=np.int64),
                }
                if not pert_ids:
                    pert_ids = pids
        return ModelView(model_id=model_id, info=info, metrics=metrics, predictions=predictions, pert_ids=pert_ids)

    # --------------------------------------------------------- accessors
    def default_dataset_id(self) -> str:
        self._ensure()
        if self.settings.default_dataset_id and self.settings.default_dataset_id in self._datasets:
            return self.settings.default_dataset_id
        if not self._datasets:
            raise StoreNotReady("no datasets in artifacts manifest")
        return next(iter(self._datasets))

    def default_model_id(self) -> str:
        self._ensure()
        if self.settings.default_model_id in self._models:
            return self.settings.default_model_id
        if not self._models:
            raise ModelNotFound("no models in artifacts manifest")
        return next(iter(self._models))

    def get_dataset(self, dataset_id: str | None = None) -> DatasetView:
        self._ensure()
        ds_id = dataset_id or self.default_dataset_id()
        if ds_id not in self._datasets:
            raise DatasetNotFound(f"dataset {ds_id!r} not found")
        return self._datasets[ds_id]

    def get_model(self, model_id: str | None = None) -> ModelView:
        self._ensure()
        mid = model_id or self.default_model_id()
        if mid not in self._models:
            raise ModelNotFound(f"model {mid!r} not found")
        return self._models[mid]

    def provenance(self, dataset_id: str | None = None, model_id: str | None = None) -> dict[str, Any]:
        dataset_version = "none"
        checkpoint_hash = "none"
        seed: int | None = None
        calibration_status: str | None = None
        try:
            ds = self.get_dataset(dataset_id)
            dataset_version = ds.meta["dataset_version"]
        except (StoreNotReady, DatasetNotFound):
            pass
        try:
            model = self.get_model(model_id)
            info = model.info
            checkpoint_hash = info.get("checkpoint_hash", "none")
            seed = info.get("seed")
            calibration_status = info.get("calibration_status")
        except (StoreNotReady, ModelNotFound):
            pass
        return build_provenance(
            dataset_version=dataset_version,
            model_checkpoint_hash=checkpoint_hash,
            code_commit=self.settings.code_commit,
            seed=seed,
            calibration_status=calibration_status,
        )

    # ----------------------------------------------------------- datasets
    def list_datasets(self) -> list[dict[str, Any]]:
        self._ensure()
        out = []
        for ds in self._datasets.values():
            meta = ds.meta
            out.append(
                {
                    "dataset_id": ds.dataset_id,
                    "version": meta["dataset_version"],
                    "name": meta.get("name", ds.dataset_id),
                    "organism": meta.get("organism", "unknown"),
                    "description": meta.get("description", ""),
                    "n_genes": int(meta["n_genes"]),
                    "n_perturbations": int(meta["n_perturbations"]),
                    "n_control_cells": int(meta["n_control_cells"]),
                    "splits": {k: int(v) for k, v in meta.get("splits", {}).items()},
                    "published": bool(meta.get("published", True)),
                    "created_at": str(meta.get("created_at", "")),
                }
            )
        return out

    def dataset_acl(self, dataset_id: str) -> dict[str, Any]:
        meta = self.get_dataset(dataset_id).meta
        return {
            "published": bool(meta.get("published", True)),
            "acl_subjects": list(meta.get("acl_subjects", [])),
        }

    # ------------------------------------------------------ perturbations
    def list_perturbations(
        self,
        dataset_id: str | None = None,
        query: str | None = None,
        split: str | None = None,
        limit: int = 50,
    ) -> tuple[DatasetView, list[dict[str, Any]]]:
        ds = self.get_dataset(dataset_id)
        df = ds.perturbations
        if query:
            q = query.strip().lower()
            mask = df["perturbation_id"].str.lower().str.contains(q, regex=False) | df[
                "target_symbol"
            ].str.lower().str.contains(q, regex=False)
            df = df[mask]
        if split:
            if split == "held_out":
                df = df[df["split"] != "train"]
            elif split in ("train", "val", "calib", "test"):
                df = df[df["split"] == split]
            else:
                raise ValueError(f"invalid split filter {split!r}")
        df = df.head(max(1, min(int(limit), 500)))
        rows = []
        for _, r in df.iterrows():
            rows.append(
                {
                    "perturbation_id": str(r["perturbation_id"]),
                    "target_gene_id": int(r["target_gene_id"]),
                    "target_symbol": str(r["target_symbol"]),
                    "split": str(r["split"]),
                    "community": int(r["community"]),
                    "effect_norm": float(r["effect_norm"]),
                    "is_hit": bool(r["is_hit"]),
                    "is_held_out": bool(r["split"] != "train"),
                    "is_target_candidate": True,
                }
            )
        return ds, rows

    def list_genes(
        self,
        dataset_id: str | None = None,
        query: str | None = None,
        limit: int = 2000,
    ) -> tuple[DatasetView, list[dict[str, Any]]]:
        """Gene table joined with annotations (symbols, community, expression, GO terms)."""
        ds = self.get_dataset(dataset_id)
        genes = ds.genes
        ann = ds.annotations.set_index("gene_id") if len(ds.annotations) else None
        if query:
            q = query.strip().lower()
            genes = genes[genes["symbol"].astype(str).str.lower().str.contains(q, regex=False)]
        genes = genes.head(max(1, min(int(limit), 10000)))
        rows: list[dict[str, Any]] = []
        for _, r in genes.iterrows():
            gid = int(r["gene_id"])
            go_cc: list[str] = []
            go_bp: list[str] = []
            if ann is not None and gid in ann.index:
                a = ann.loc[gid]
                go_cc = _as_str_list(a.get("go_cc"))
                go_bp = _as_str_list(a.get("go_bp"))
            control_mean = float(r["control_mean"]) if "control_mean" in r.index else 0.0
            rows.append(
                {
                    "gene_id": gid,
                    "symbol": str(r["symbol"]),
                    "community": int(r["community"]) if "community" in r.index else 0,
                    "is_hvg": bool(r["is_hvg"]) if "is_hvg" in r.index else False,
                    "is_target_candidate": bool(r["is_target_candidate"])
                    if "is_target_candidate" in r.index
                    else True,
                    "control_mean": control_mean,
                    "expression_mean": float(r["expression_mean"]) if "expression_mean" in r.index else control_mean,
                    "degree": int(r["degree"]) if "degree" in r.index else 0,
                    "go_cc": go_cc,
                    "go_bp": go_bp,
                }
            )
        return ds, rows

    # --------------------------------------------------------- prediction
    def prediction_bundle(self, perturbation_id: str, dataset_id: str | None = None, model_id: str | None = None) -> bytes:
        ds = self.get_dataset(dataset_id)
        model = self.get_model(model_id)
        if perturbation_id not in ds._pert_index:
            raise PerturbationNotFound(f"perturbation {perturbation_id!r} not found")
        row = ds._pert_index[perturbation_id]
        pert_row = ds.perturbations.iloc[row]
        split = str(pert_row["split"])
        is_held_out = split != "train"
        headline_id = model.model_id
        preds = model.predictions.get(headline_id)
        if preds is None or perturbation_id not in list(preds["pert_ids"]):
            # fall back to any available prediction table aligned by perturbation order
            raise PerturbationNotFound(f"no predictions available for {perturbation_id!r}")
        p_index = list(preds["pert_ids"]).index(perturbation_id)
        n_genes = len(ds.gene_ids)
        predicted_mean = preds["mean"][p_index].astype("<f4")
        predicted_sd = preds["sd"][p_index].astype("<f4")
        predicted_sd_cal = preds["sd_cal"][p_index].astype("<f4")
        if predicted_mean.shape[0] != n_genes:
            raise RuntimeError("prediction gene count does not match dataset gene table")

        arrays: dict[str, np.ndarray] = {}
        descriptors: list[dict[str, Any]] = []

        def add(name: str, label: str, arr: np.ndarray, description: str) -> None:
            arrays[name] = arr
            descriptors.append(
                {"name": name, "label": label, "components": 1, "description": description}
            )

        add(
            "predicted_mean",
            "PREDICTED",
            predicted_mean,
            "Ensemble mean predicted standardized delta (perturbed pseudo-bulk minus control, / control SD).",
        )
        add("predicted_sd", "PREDICTED", predicted_sd, "Deep-ensemble predictive SD (raw, uncalibrated).")
        add(
            "predicted_sd_calibrated",
            "PREDICTED",
            predicted_sd_cal,
            "Conformal-calibrated predictive SD used for 90% intervals.",
        )
        for baseline_id, name in (
            ("baseline_mean", "baseline_mean"),
            ("baseline_ridge", "baseline_ridge"),
            ("baseline_knn", "baseline_knn"),
        ):
            b = model.predictions.get(baseline_id)
            if b is None or perturbation_id not in list(b["pert_ids"]):
                continue
            bi = list(b["pert_ids"]).index(perturbation_id)
            add(
                name,
                "BASELINE",
                b["mean"][bi].astype("<f4"),
                f"Baseline prediction from the same training split: {baseline_id}.",
            )
        observed_delta: np.ndarray | None = None
        if is_held_out:
            observed_delta = ds.delta_matrix[row].astype("<f4")
            add(
                "observed_delta",
                "OBSERVED",
                observed_delta,
                "Observed pseudo-bulk standardized delta measured in the held-out screen.",
            )

        target_gene_id = int(pert_row["target_gene_id"])
        header: dict[str, Any] = {
            "header_version": 1,
            "provenance": self.provenance(ds.dataset_id, model.model_id),
            "dataset_version": ds.meta["dataset_version"],
            "perturbation_id": perturbation_id,
            "target_gene_id": target_gene_id,
            "target_symbol": str(pert_row["target_symbol"]),
            "split": split,
            "is_held_out": is_held_out,
            "n_genes": int(n_genes),
            "gene_index_hash": str(ds.meta["gene_index_hash"]),
            "vectors": descriptors,
            "mode_availability": {
                "predicted": True,
                "observed": bool(is_held_out),
                "difference": bool(is_held_out),
                "uncertainty": True,
            },
            "target_predicted_delta": float(predicted_mean[target_gene_id]),
            "target_observed_delta": float(observed_delta[target_gene_id]) if observed_delta is not None else None,
            "predicted_effect_norm": float(np.linalg.norm(predicted_mean.astype(np.float64))),
            "n_responders": int((np.abs(predicted_mean) >= RESPONDER_THRESHOLD).sum()),
            "baseline_note": BASELINE_NOTE,
            "responder_threshold": RESPONDER_THRESHOLD,
        }
        return pack_bundle(header, arrays)

    # ------------------------------------------------------------- layout
    def layout_bundle(self, dataset_id: str | None = None, version: str | None = None) -> tuple[bytes, str]:
        ds = self.get_dataset(dataset_id)
        if not ds.layout_bytes:
            raise LayoutVersionNotFound("layout has not been computed for this dataset")
        layout_version = str(ds.layout_header.get("layout_version", ""))
        if version and version != layout_version:
            raise LayoutVersionNotFound(
                f"layout version {version!r} not found (current: {layout_version!r})"
            )
        return ds.layout_bytes, ds.layout_etag

    # --------------------------------------------------------- evaluation
    def eval_metrics(self, model_id: str | None = None, dataset_id: str | None = None) -> dict[str, Any]:
        model = self.get_model(model_id)
        doc = model.metrics
        if not doc:
            raise ModelNotFound(f"metrics for model {model.model_id!r} are not available")
        ds = self.get_dataset(dataset_id or model.info.get("dataset_id") or self.default_dataset_id())
        if ds.meta["dataset_version"] != doc.get("dataset_version", ds.meta["dataset_version"]):
            raise ModelNotFound(
                "metrics document was computed on a different dataset version; re-run the pipeline"
            )
        metrics = doc.get("metrics", {})
        # ensure metric entries satisfy ModelMetrics required fields (fill defaults defensively)
        normalized: dict[str, Any] = {}
        for mid, m in metrics.items():
            normalized[mid] = _normalize_model_metrics(mid, m)
        return {
            "provenance": self.provenance(ds.dataset_id, model.model_id),
            "dataset_version": doc.get("dataset_version", ds.meta["dataset_version"]),
            "headline_model": doc.get("headline_model", model.model_id),
            "beats_baselines": bool(doc.get("beats_baselines", False)),
            "beat_mean": bool(doc.get("beat_mean", False)),
            "beat_ridge": bool(doc.get("beat_ridge", False)),
            "failing_baselines": list(doc.get("failing_baselines", [])),
            "failing_note": str(doc.get("failing_note", "")),
            "calibration": doc.get("calibration", {}),
            "metrics": normalized,
            "comparisons": list(doc.get("comparisons", [])),
        }

    # ----------------------------------------------------- active learning
    def simulation(self, dataset_id: str | None = None) -> dict[str, Any]:
        self._ensure()
        ds = self.get_dataset(dataset_id)
        key = ds.dataset_id
        if key in self._simulation_cache:
            return self._simulation_cache[key]
        entry = self._manifest.get("al_simulation")
        if not entry:
            raise StoreNotReady("active-learning simulation artifacts are missing; run the pipeline")
        path = self.artifact_dir / entry["path"]
        if not path.exists():
            raise StoreNotReady(f"simulation file missing: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        result = {
            "provenance": self.provenance(ds.dataset_id, self.default_model_id()),
            "dataset_version": raw.get("dataset_version", ds.meta["dataset_version"]),
            "n_seeds": int(raw.get("n_seeds", 0)),
            "budget": int(raw.get("budget", 0)),
            "batch_size": int(raw.get("batch_size", 0)),
            "hit_definition": ds.meta.get("hit_definition", ""),
            "policies": raw.get("curves", raw.get("policies", [])),
            "comparisons": raw.get("comparisons", []),
            "surrogate": raw.get("surrogate", {}),
        }
        self._simulation_cache[key] = result
        return result

    def al_candidates(
        self,
        dataset_id: str | None = None,
        model_id: str | None = None,
        symbols_filter: list[str] | None = None,
    ) -> dict[str, Any]:
        """Candidate pool from the precomputed ensemble predictions (one per perturbed target)."""
        ds = self.get_dataset(dataset_id)
        model = self.get_model(model_id)
        preds = model.predictions.get(model.model_id)
        if preds is None:
            raise ModelNotFound("headline predictions are not available for active learning")
        pert = ds.perturbations
        pert_ids = list(preds["pert_ids"])
        index_of = {pid: i for i, pid in enumerate(pert_ids)}
        layout_clusters: dict[int, np.ndarray] = {}
        if ds.layout_bytes:
            from virtualcell_ml.codec import unpack_bundle

            _, layout_arrays = unpack_bundle(ds.layout_bytes)
            layout_clusters["clusters"] = layout_arrays["clusters"]

        gene_ids: list[int] = []
        symbols: list[str] = []
        communities: list[int] = []
        clusters: list[int] = []
        effect_norm: list[float] = []
        uncertainty: list[float] = []
        effect_sigma: list[float] = []
        embeddings: list[np.ndarray] = []
        gene_community = dict(zip(ds.genes["gene_id"].astype(int), ds.genes["community"].astype(int)))

        for _, r in pert.iterrows():
            pid = str(r["perturbation_id"])
            if pid not in index_of:
                continue
            sym = str(r["target_symbol"])
            if symbols_filter is not None and sym not in symbols_filter:
                continue
            t = int(r["target_gene_id"])
            i = index_of[pid]
            mean = preds["mean"][i].astype(np.float64)
            sd_cal = preds["sd_cal"][i].astype(np.float64)
            gene_ids.append(t)
            symbols.append(sym)
            communities.append(int(gene_community.get(t, int(r["community"]))))
            if layout_clusters:
                clusters.append(int(layout_clusters["clusters"][t]))
            else:
                clusters.append(int(gene_community.get(t, 0)))
            effect_norm.append(float(np.linalg.norm(mean)))
            uncertainty.append(float(sd_cal.mean()))
            effect_sigma.append(float(np.sqrt(np.sum(sd_cal**2))))
            embeddings.append(np.concatenate([mean, sd_cal]))

        if not gene_ids:
            return {
                "gene_ids": np.zeros(0, dtype=np.int64),
                "symbols": [],
                "communities": np.zeros(0, dtype=np.int64),
                "clusters": np.zeros(0, dtype=np.int64),
                "effect_norm": np.zeros(0),
                "uncertainty": np.zeros(0),
                "effect_sigma": np.zeros(0),
                "embeddings": np.zeros((0, 2 * len(ds.gene_ids))),
                "embeddings_by_gene": {},
            }
        return {
            "gene_ids": np.asarray(gene_ids, dtype=np.int64),
            "symbols": symbols,
            "communities": np.asarray(communities, dtype=np.int64),
            "clusters": np.asarray(clusters, dtype=np.int64),
            "effect_norm": np.asarray(effect_norm, dtype=np.float64),
            "uncertainty": np.asarray(uncertainty, dtype=np.float64),
            "effect_sigma": np.asarray(effect_sigma, dtype=np.float64),
            "embeddings": np.stack(embeddings, axis=0),
            "embeddings_by_gene": {g: e for g, e in zip(gene_ids, embeddings)},
        }


def _as_str_list(value: Any) -> list[str]:
    """Coerce an annotation cell (list, ndarray, str, NaN) into a list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if str(v)]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return [str(v) for v in value if str(v)]
    return []


def _zero_ci() -> dict[str, float]:
    return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}


def _normalize_ci(value: Any) -> dict[str, float]:
    if isinstance(value, dict) and {"mean", "ci_low", "ci_high"}.issubset(value.keys()):
        return {"mean": float(value["mean"]), "ci_low": float(value["ci_low"]), "ci_high": float(value["ci_high"])}
    return _zero_ci()


def _normalize_model_metrics(model_id: str, m: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "model_id": m.get("model_id", model_id),
        "label": m.get("label", model_id),
        "available": bool(m.get("available", True)),
        "n_heldout": int(m.get("n_heldout", 0)),
        "pearson_top100": _normalize_ci(m.get("pearson_top100")),
        "pearson_top500": _normalize_ci(m.get("pearson_top500")),
        "recall_at_1": _normalize_ci(m.get("recall_at_1")),
        "recall_at_5": _normalize_ci(m.get("recall_at_5")),
        "chance_recall_at_1": float(m.get("chance_recall_at_1", 0.0)),
        "chance_recall_at_5": float(m.get("chance_recall_at_5", 0.0)),
        "direction_concordance": _normalize_ci(m.get("direction_concordance")),
        "target_check": _normalize_ci(m.get("target_check")),
        "target_reduction_pred_mean": float(m.get("target_reduction_pred_mean", 0.0)),
        "target_reduction_obs_mean": float(m.get("target_reduction_obs_mean", 0.0)),
        "coverage_90_raw": _normalize_ci(m.get("coverage_90_raw")),
        "coverage_90_calibrated": _normalize_ci(m.get("coverage_90_calibrated")),
        "by_effect_quartile": m.get("by_effect_quartile", {}),
        "per_perturbation": m.get("per_perturbation", []),
        "retrieval_histogram": m.get("retrieval_histogram", []),
    }
    return out

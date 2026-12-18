"""Central configuration for the ML pipeline. All randomness is seeded from here."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

PIPELINE_CODE_VERSION = "vcell-ml-0.1.0"


def default_artifact_dir() -> Path:
    env = os.environ.get("VCELL_ARTIFACT_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (Path(__file__).resolve().parents[3] / "artifacts").resolve()


def default_raw_dir() -> Path:
    env = os.environ.get("VCELL_RAW_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (Path(__file__).resolve().parents[3] / "data" / "raw").resolve()


def code_commit() -> str:
    return os.environ.get("VCELL_CODE_COMMIT", "dev")


@dataclass
class PipelineConfig:
    # --- fixture generation ---
    seed: int = 13
    n_genes: int = 192
    n_perturbations: int = 140
    n_control_cells: int = 96
    n_cells_per_perturbation: int = 24
    n_communities: int = 8

    # --- preprocessing ---
    target_sum: float = 1e4
    hvg_fraction: float = 0.4

    # --- dataset / model identifiers ---
    dataset_id: str = "fixture-crispr-pilot"
    model_id: str = "ensemble-v1"
    layout_version: str = "fr-v1"

    # --- splits ---
    split_fractions: dict[str, float] = field(
        default_factory=lambda: {"test": 0.17, "val": 0.10, "calib": 0.07}
    )

    # --- model ---
    ensemble_size: int = 5
    epochs: int = 200
    lr: float = 2e-3
    weight_decay: float = 1e-2
    hidden_dim: int = 64
    model_depth: int = 2
    residual_prior: bool = True  # train the ensemble on residuals over the structural prior
    batch_size: int = 24
    lambda_mse: float = 1.0
    lambda_nce: float = 0.5
    nce_temperature: float = 0.07
    lambda_sign: float = 0.3
    sign_top_k: int = 30
    sd_floor: float = 0.03

    # --- calibration ---
    conformal_level: float = 0.90
    z_value: float = 1.6448536269514722  # normal 90% two-sided

    # --- evaluation ---
    top_k_primary: int = 100
    top_k_secondary: int = 500
    bootstrap_n: int = 1000

    # --- layout ---
    layout_iters: int = 220
    layout_n_clusters: int = 64
    cell_radius: float = 0.78
    nucleus_radius: float = 0.22

    # --- active learning ---
    al_sim_seeds: int = 50
    al_sim_budget: int = 30
    al_sim_batch_size: int = 6
    al_sim_pool_size: int = 60
    al_default_budget: int = 48
    al_default_batch_size: int = 8
    al_round0_random_fraction: float = 0.30
    al_exploit_fraction: float = 0.50
    al_hit_quantile: float = 0.75

    artifact_dir: Path = field(default_factory=default_artifact_dir)
    raw_dir: Path = field(default_factory=default_raw_dir)

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["artifact_dir"] = str(self.artifact_dir)
        d["raw_dir"] = str(self.raw_dir)
        return d

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        cfg = cls()
        if os.environ.get("VCELL_SEED"):
            cfg.seed = int(os.environ["VCELL_SEED"])
        if os.environ.get("VCELL_N_GENES"):
            cfg.n_genes = int(os.environ["VCELL_N_GENES"])
        if os.environ.get("VCELL_N_PERTURBATIONS"):
            cfg.n_perturbations = int(os.environ["VCELL_N_PERTURBATIONS"])
        if os.environ.get("VCELL_N_CELLS_PER_PERTURBATION"):
            cfg.n_cells_per_perturbation = int(os.environ["VCELL_N_CELLS_PER_PERTURBATION"])
        if os.environ.get("VCELL_ENSEMBLE_SIZE"):
            cfg.ensemble_size = int(os.environ["VCELL_ENSEMBLE_SIZE"])
        if os.environ.get("VCELL_EPOCHS"):
            cfg.epochs = int(os.environ["VCELL_EPOCHS"])
        return cfg


def gene_symbol(gene_id: int) -> str:
    return f"GENE{gene_id:03d}"


def perturbation_id_for(symbol: str) -> str:
    return f"PERT_{symbol}"


def gene_index_hash(n_genes: int) -> str:
    """Deterministic fingerprint of the gene ordering contract (gene_id 0..n-1)."""
    import hashlib

    h = hashlib.sha256()
    h.update(b"gene_index:v1|")
    for i in range(n_genes):
        h.update(gene_symbol(i).encode("utf-8"))
        h.update(b",")
    return h.hexdigest()[:16]

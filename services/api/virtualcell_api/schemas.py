"""Pydantic v2 request/response schemas mirroring packages/contracts/src/index.ts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Split = Literal["train", "val", "calib", "test"]
Role = Literal["viewer", "analyst", "admin"]
ALPolicy = Literal["default_hybrid", "random", "uncertainty", "greedy_expected_effect"]
ALObjective = Literal["find_hits", "learn_model"]
ALRunStatus = Literal["active", "completed", "closing"]


class Provenance(BaseModel):
    dataset_version: str
    model_checkpoint_hash: str
    code_commit: str
    seed: int | None = None
    calibration_status: str | None = None


class MeResponse(BaseModel):
    provenance: Provenance
    subject: str
    role: Role
    auth_mode: Literal["dev", "oidc"]
    permissions: list[str]


class DatasetSummary(BaseModel):
    dataset_id: str
    version: str
    name: str
    organism: str
    description: str
    n_genes: int
    n_perturbations: int
    n_control_cells: int
    splits: dict[str, int]
    published: bool
    created_at: str


class DatasetsResponse(BaseModel):
    provenance: Provenance
    datasets: list[DatasetSummary]


class PerturbationSummary(BaseModel):
    perturbation_id: str
    target_gene_id: int
    target_symbol: str
    split: Split
    community: int
    effect_norm: float
    is_hit: bool
    is_held_out: bool
    is_target_candidate: bool


class PerturbationsResponse(BaseModel):
    provenance: Provenance
    dataset_version: str
    perturbations: list[PerturbationSummary]


class GeneSummary(BaseModel):
    gene_id: int
    symbol: str
    community: int
    is_hvg: bool = False
    is_target_candidate: bool = True
    control_mean: float = 0.0
    expression_mean: float = 0.0
    degree: int = 0
    go_cc: list[str] = Field(default_factory=list)
    go_bp: list[str] = Field(default_factory=list)


class GenesResponse(BaseModel):
    provenance: Provenance
    dataset_version: str
    genes: list[GeneSummary]


class VectorDescriptor(BaseModel):
    name: str
    label: Literal["PREDICTED", "OBSERVED", "BASELINE"]
    dtype: Literal["float32"] = "float32"
    length: int
    offset: int
    components: int | None = None
    description: str = ""


class CI(BaseModel):
    model_config = ConfigDict(extra="ignore")
    mean: float
    ci_low: float
    ci_high: float


class QuartileMetric(BaseModel):
    n: int
    pearson_top100: CI
    direction_concordance: CI


class PerPerturbationMetric(BaseModel):
    perturbation_id: str
    target_symbol: str
    effect_norm: float
    pearson_top100: float
    pearson_top500: float
    retrieval_rank: int
    direction_concordance: float
    target_pred: float
    target_obs: float
    coverage_90: float


class HistogramBin(BaseModel):
    bin_start: int
    bin_end: int
    count: int


class ModelMetrics(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model_id: str
    label: str
    available: bool
    n_heldout: int
    pearson_top100: CI
    pearson_top500: CI
    recall_at_1: CI
    recall_at_5: CI
    chance_recall_at_1: float
    chance_recall_at_5: float
    direction_concordance: CI
    target_check: CI
    target_reduction_pred_mean: float
    target_reduction_obs_mean: float
    coverage_90_raw: CI
    coverage_90_calibrated: CI
    by_effect_quartile: dict[str, QuartileMetric]
    per_perturbation: list[PerPerturbationMetric]
    retrieval_histogram: list[HistogramBin]


class Comparison(BaseModel):
    model_id: str
    baseline_id: str
    metric: str
    delta: float
    ci_low: float
    ci_high: float
    improved: bool


class EvalMetricsResponse(BaseModel):
    provenance: Provenance
    dataset_version: str
    headline_model: str
    beats_baselines: bool
    beat_mean: bool
    beat_ridge: bool
    failing_baselines: list[str]
    failing_note: str = ""
    calibration: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, ModelMetrics]
    comparisons: list[Comparison]


# ---------------------------------------------------------- active learning


class ALRunCreate(BaseModel):
    dataset_id: str
    name: str | None = None
    objective: ALObjective
    policy: ALPolicy
    budget: int = Field(ge=1, le=100000)
    batch_size: int = Field(ge=1, le=10000)
    turnaround_hours: float = Field(gt=0)
    seed: int
    candidate_symbols: list[str] | None = None

    @field_validator("batch_size")
    @classmethod
    def _batch_le_budget(cls, v: int, info) -> int:
        budget = info.data.get("budget")
        if budget is not None and v > budget:
            raise ValueError("batch_size cannot exceed budget")
        return v


class ALRun(BaseModel):
    id: str
    dataset_id: str
    name: str
    objective: ALObjective
    policy: ALPolicy
    budget: int
    batch_size: int
    turnaround_hours: float
    seed: int
    status: ALRunStatus
    budget_spent: int
    budget_remaining: int
    created_at: str
    created_by: str
    config: dict[str, Any] = Field(default_factory=dict)


class ALProposalItem(BaseModel):
    gene_id: int
    symbol: str
    score: float
    component: Literal["exploit", "random", "uncertainty", "expected_effect"]
    cluster: int
    community: int
    predicted_effect_norm: float
    uncertainty: float


class ALRound(BaseModel):
    id: str
    run_id: str
    round_index: int
    policy: ALPolicy
    objective: ALObjective
    seed: int
    config: dict[str, Any] = Field(default_factory=dict)
    proposed: list[ALProposalItem]
    budget_spent_after: int
    budget_remaining_after: int
    created_at: str
    observed: bool


class ALRunDetailResponse(BaseModel):
    provenance: Provenance
    run: ALRun
    rounds: list[ALRound]


class ALRoundResponse(BaseModel):
    provenance: Provenance
    run: ALRun
    round: ALRound


class ALObservationItem(BaseModel):
    gene_id: int
    symbol: str = Field(min_length=1)
    observed_effect_norm: float = Field(ge=0, allow_inf_nan=False)


class ALObservationsRequest(BaseModel):
    observations: list[ALObservationItem] = Field(min_length=1)
    note: str | None = None

    @field_validator("observations")
    @classmethod
    def _no_dup(cls, v: list[ALObservationItem]) -> list[ALObservationItem]:
        ids = [o.gene_id for o in v]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate gene_id in observations")
        return v


class LedgerEntry(BaseModel):
    seq: int
    run_id: str
    timestamp: str
    round_index: int
    policy: str
    seed: int
    event: Literal["proposed", "observed"]
    gene_id: int
    symbol: str
    observed_effect_norm: float | None = None
    actor: str


class ALObservationsResponse(BaseModel):
    provenance: Provenance
    accepted: int
    round: ALRound
    run: ALRun
    ledger_head: LedgerEntry | None
    ledger_entries_added: int


class ALLedgerResponse(BaseModel):
    provenance: Provenance
    run_id: str
    entries: list[LedgerEntry]


class ALSimulationPolicyResult(BaseModel):
    policy: str
    policy_label: str
    seeds: int
    budget_points: list[int]
    hit_recovery: list[CI]
    recall_at_1: list[CI]
    auc_hit_recovery: CI
    auc_recall_at_1: CI


class ALSimulationResponse(BaseModel):
    provenance: Provenance
    dataset_version: str
    n_seeds: int
    budget: int
    batch_size: int
    hit_definition: str = ""
    policies: list[ALSimulationPolicyResult]
    comparisons: list[dict[str, Any]] = Field(default_factory=list)
    surrogate: dict[str, Any] = Field(default_factory=dict)


class BlindOracleResponse(BaseModel):
    provenance: Provenance
    oracle: dict[str, Any]
    curves: dict[str, Any]
    comparisons: list[dict[str, Any]] = Field(default_factory=list)
    verdict: dict[str, Any]
    runtime_sec: float


class AuditEntry(BaseModel):
    id: int
    ts: str
    actor: str
    role: str
    action: str
    resource_type: str
    resource_id: str
    detail: dict[str, Any]


class AuditResponse(BaseModel):
    provenance: Provenance
    entries: list[AuditEntry]

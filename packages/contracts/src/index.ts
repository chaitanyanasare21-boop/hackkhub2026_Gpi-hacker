/**
 * VirtualCell3D API contract types.
 * Source of truth: packages/contracts/openapi.json + schemas/*.json.
 * The API contract tests verify that the FastAPI-generated schema exposes the
 * same paths/methods/operationIds as this contract.
 */

export const CONTRACT_VERSION = "1.0.0";

export type Split = "train" | "val" | "calib" | "test";
export type Role = "viewer" | "analyst" | "admin";
export type Mode = "predicted" | "observed" | "difference" | "uncertainty";
export type ALPolicy = "default_hybrid" | "random" | "uncertainty" | "greedy_expected_effect";
export type ALObjective = "find_hits" | "learn_model";
export type ALRunStatus = "active" | "completed" | "closing";

export const API_OPERATIONS = [
  "getMe",
  "listDatasets",
  "listPerturbations",
  "listGenes",
  "getPrediction",
  "getGeneLayout",
  "getEvalMetrics",
  "createALRun",
  "listALRuns",
  "getALRun",
  "proposeALRound",
  "submitALObservations",
  "getALLedger",
  "getALSimulation",
  "getAuditLog",
  "runBlindOracle",
  "createJob",
] as const;

export type ApiOperation = (typeof API_OPERATIONS)[number];

export interface Provenance {
  dataset_version: string;
  model_checkpoint_hash: string;
  code_commit: string;
  seed: number | null;
  calibration_status: string | null;
}

export interface MeResponse {
  provenance: Provenance;
  subject: string;
  role: Role;
  auth_mode: "dev" | "oidc";
  permissions: string[];
}

// ---------------------------------------------------------------- datasets

export interface DatasetSummary {
  dataset_id: string;
  version: string;
  name: string;
  organism: string;
  description: string;
  n_genes: number;
  n_perturbations: number;
  n_control_cells: number;
  splits: Record<Split, number>;
  published: boolean;
  created_at: string;
}

export interface DatasetsResponse {
  provenance: Provenance;
  datasets: DatasetSummary[];
}

// ------------------------------------------------------------ perturbations

export interface PerturbationSummary {
  perturbation_id: string;
  target_gene_id: number;
  target_symbol: string;
  split: Split;
  community: number;
  effect_norm: number;
  is_hit: boolean;
  is_held_out: boolean;
  is_target_candidate: boolean;
}

export interface PerturbationsResponse {
  provenance: Provenance;
  dataset_version: string;
  perturbations: PerturbationSummary[];
}

// -------------------------------------------------------------------- genes

export interface GeneSummary {
  gene_id: number;
  symbol: string;
  community: number;
  is_hvg: boolean;
  is_target_candidate: boolean;
  control_mean: number;
  expression_mean: number;
  degree: number;
  go_cc: string[];
  go_bp: string[];
}

export interface GenesResponse {
  provenance: Provenance;
  dataset_version: string;
  genes: GeneSummary[];
}

// --------------------------------------------------------------- prediction

export type VectorName =
  | "predicted_mean"
  | "predicted_sd"
  | "predicted_sd_calibrated"
  | "baseline_mean"
  | "baseline_ridge"
  | "baseline_knn"
  | "observed_delta"
  | "positions"
  | "clusters"
  | "cluster_centroids";

export type VectorLabel = "PREDICTED" | "OBSERVED" | "BASELINE";

export interface VectorDescriptor {
  name: VectorName;
  label: VectorLabel;
  dtype: "float32";
  length: number;
  /** Offset in float elements from the start of the binary payload. */
  offset: number;
  components?: number;
  description: string;
}

export interface PredictionHeader {
  header_version: 1;
  provenance: Provenance;
  dataset_version: string;
  perturbation_id: string;
  target_gene_id: number;
  target_symbol: string;
  split: Split;
  is_held_out: boolean;
  n_genes: number;
  gene_index_hash: string;
  vectors: VectorDescriptor[];
  payload_bytes: number;
  mode_availability: Record<Mode, boolean>;
  target_predicted_delta: number;
  target_observed_delta: number | null;
  predicted_effect_norm: number;
  n_responders: number;
  responder_threshold: number;
  baseline_note: string;
}

export interface LayoutHeader {
  header_version: 1;
  provenance: Provenance;
  dataset_version: string;
  layout_version: string;
  n_genes: number;
  n_clusters: number;
  gene_index_hash: string;
  vectors: VectorDescriptor[];
  payload_bytes: number;
  disclaimer: string;
}

// --------------------------------------------------------------- evaluation

export interface CI {
  mean: number;
  ci_low: number;
  ci_high: number;
}

export interface QuartileMetric {
  n: number;
  pearson_top100: CI;
  direction_concordance: CI;
}

export interface PerPerturbationMetric {
  perturbation_id: string;
  target_symbol: string;
  effect_norm: number;
  pearson_top100: number;
  pearson_top500: number;
  retrieval_rank: number;
  direction_concordance: number;
  target_pred: number;
  target_obs: number;
  coverage_90: number;
}

export interface HistogramBin {
  bin_start: number;
  bin_end: number;
  count: number;
}

export interface ModelMetrics {
  model_id: string;
  label: string;
  available: boolean;
  n_heldout: number;
  pearson_top100: CI;
  pearson_top500: CI;
  recall_at_1: CI;
  recall_at_5: CI;
  chance_recall_at_1: number;
  chance_recall_at_5: number;
  direction_concordance: CI;
  target_check: CI;
  target_reduction_pred_mean: number;
  target_reduction_obs_mean: number;
  coverage_90_raw: CI;
  coverage_90_calibrated: CI;
  by_effect_quartile: Record<"Q1" | "Q2" | "Q3" | "Q4", QuartileMetric>;
  per_perturbation: PerPerturbationMetric[];
  retrieval_histogram: HistogramBin[];
}

export interface Comparison {
  model_id: string;
  baseline_id: string;
  metric: string;
  delta: number;
  ci_low: number;
  ci_high: number;
  improved: boolean;
}

export interface EvalMetricsResponse {
  provenance: Provenance;
  dataset_version: string;
  headline_model: string;
  beats_baselines: boolean;
  beat_mean: boolean;
  beat_ridge: boolean;
  failing_baselines: string[];
  failing_note: string;
  calibration: Record<string, unknown>;
  metrics: Record<string, ModelMetrics>;
  comparisons: Comparison[];
}

// ---------------------------------------------------------- active learning

export interface ALRunCreate {
  dataset_id: string;
  name?: string;
  objective: ALObjective;
  policy: ALPolicy;
  budget: number;
  batch_size: number;
  turnaround_hours: number;
  seed: number;
  candidate_symbols?: string[];
}

export interface ALRun {
  id: string;
  dataset_id: string;
  name: string;
  objective: ALObjective;
  policy: ALPolicy;
  budget: number;
  batch_size: number;
  turnaround_hours: number;
  seed: number;
  status: ALRunStatus;
  budget_spent: number;
  budget_remaining: number;
  created_at: string;
  created_by: string;
  config: Record<string, unknown>;
}

export interface ALProposalItem {
  gene_id: number;
  symbol: string;
  score: number;
  component: "exploit" | "random" | "uncertainty" | "expected_effect";
  cluster: number;
  community: number;
  predicted_effect_norm: number;
  uncertainty: number;
}

export interface ALRound {
  id: string;
  run_id: string;
  round_index: number;
  policy: ALPolicy;
  objective: ALObjective;
  seed: number;
  config: Record<string, unknown>;
  proposed: ALProposalItem[];
  budget_spent_after: number;
  budget_remaining_after: number;
  created_at: string;
  observed: boolean;
}

export interface ALRunDetailResponse {
  provenance: Provenance;
  run: ALRun;
  rounds: ALRound[];
}

export interface ALRoundResponse {
  provenance: Provenance;
  run: ALRun;
  round: ALRound;
}

export interface ALObservationItem {
  gene_id: number;
  symbol: string;
  observed_effect_norm: number;
}

export interface ALObservationsRequest {
  observations: ALObservationItem[];
  note?: string;
}

export interface LedgerEntry {
  seq: number;
  run_id: string;
  timestamp: string;
  round_index: number;
  policy: string;
  seed: number;
  event: "proposed" | "observed";
  gene_id: number;
  symbol: string;
  observed_effect_norm: number | null;
  actor: string;
}

export interface ALObservationsResponse {
  provenance: Provenance;
  accepted: number;
  round: ALRound;
  run: ALRun;
  ledger_head: LedgerEntry | null;
  ledger_entries_added: number;
}

export interface ALLedgerResponse {
  provenance: Provenance;
  run_id: string;
  entries: LedgerEntry[];
}

export interface ALSimulationPolicyResult {
  policy: ALPolicy;
  policy_label: string;
  seeds: number;
  budget_points: number[];
  hit_recovery: CI[];
  recall_at_1: CI[];
  auc_hit_recovery: CI;
  auc_recall_at_1: CI;
}

export interface SimulationComparison {
  policy: ALPolicy;
  baseline: "random";
  metric: "auc_hit_recovery" | "auc_recall_at_1";
  delta: number;
  ci_low: number;
  ci_high: number;
  improved: boolean;
}

export interface ALSimulationResponse {
  provenance: Provenance;
  dataset_version: string;
  n_seeds: number;
  budget: number;
  batch_size: number;
  hit_definition: string;
  policies: ALSimulationPolicyResult[];
  comparisons: SimulationComparison[];
  surrogate: Record<string, unknown>;
}

// ------------------------------------------------------------ blind oracle

export interface BlindOracleCurveCI {
  mean: number[];
  ci_low: number[];
  ci_high: number[];
}

export interface BlindOracleUncertaintyCorrelation {
  n: number;
  pearson: number;
  pearson_ci_low: number;
  pearson_ci_high: number;
  spearman: number;
  spearman_ci_low: number;
  spearman_ci_high: number;
  pearson_p: number;
  spearman_p: number;
  per_seed_pearson?: number[];
  per_seed_spearman?: number[];
}

export interface BlindOracleUncertaintyFinal {
  primary: string;
  unc_vs_rmse: BlindOracleUncertaintyCorrelation;
  unc_vs_top100_error: {
    pearson: number;
    spearman: number;
    spearman_ci_low: number;
    spearman_ci_high: number;
    spearman_p: number;
  };
  per_seed_final_unc: number[][];
  per_seed_final_rmse: number[][];
}

export interface BlindOraclePolicyCurve {
  policy: string;
  label: string;
  rounds: number[];
  budget: number[];
  n_seeds: number;
  pearson_top100: BlindOracleCurveCI;
  mae: BlindOracleCurveCI;
  rmse: BlindOracleCurveCI;
  direction_concordance: BlindOracleCurveCI;
  recall_at_1: BlindOracleCurveCI;
  target_check: BlindOracleCurveCI;
  alc_auc_pearson_top100: CI;
  alc_auc_mae: CI;
  uncertainty_error_pearson_by_round: BlindOracleCurveCI;
  uncertainty_error_spearman_by_round: BlindOracleCurveCI;
  coverage_90_total_by_round: BlindOracleCurveCI;
  picked_per_round: number[][];
  uncertainty_final: BlindOracleUncertaintyFinal;
}

export interface BlindOracleComparison {
  policy: string;
  baseline: string;
  metric: "alc_auc_pearson_top100" | "pearson_top100_by_round" | string;
  delta?: number;
  ci_low?: number;
  ci_high?: number;
  improved?: boolean;
  strictly_greater?: boolean;
  per_seed_delta?: number[];
  rounds?: number[];
  delta_mean?: number[];
  delta_ci_low?: number[];
  delta_ci_high?: number[];
}

export interface BlindOracleVerdict {
  checks: {
    alc_auc_strictly_beats_random: boolean;
    alc_auc_beats_random_ci95: boolean;
    alc_auc_strictly_beats_linear: boolean;
    beats_random_rounds: number[];
    uncertainty_tracks_error_positive: boolean;
    uncertainty_tracks_error_ci95: boolean;
  };
  stage2_pass: boolean;
  uncertainty_pass: boolean;
  adaptive_alc: number;
  random_alc: number;
  linear_alc: number;
  adaptive_minus_random: number;
  adaptive_minus_random_ci: [number, number];
  adaptive_minus_linear: number;
  adaptive_minus_linear_ci: [number, number];
  pass: boolean;
}

export interface BlindOracleMeta {
  cell_line: string;
  blind_seed: number;
  blind_seeds: number[];
  n_seeds: number;
  synthetic: boolean;
  note: string;
  [key: string]: unknown;
}

export interface BlindOracleResponse {
  provenance: Provenance;
  oracle: BlindOracleMeta;
  curves: Record<string, BlindOraclePolicyCurve>;
  comparisons: BlindOracleComparison[];
  verdict: BlindOracleVerdict;
  runtime_sec: number;
}

// ------------------------------------------------------------------- audit

export interface AuditEntry {
  id: number;
  ts: string;
  actor: string;
  role: string;
  action: string;
  resource_type: string;
  resource_id: string;
  detail: Record<string, unknown>;
}

export interface AuditResponse {
  provenance: Provenance;
  entries: AuditEntry[];
}

// --------------------------------------------------------------- websocket

export interface JobEvent {
  job_id: string;
  type: "progress" | "log" | "done" | "error";
  progress?: number;
  message?: string;
  payload?: Record<string, unknown>;
  provenance: Provenance;
}

// ------------------------------------------------------------------- errors

export interface ApiError {
  detail: string;
  code?: string;
  provenance?: Provenance;
}

export const PROVENANCE_HEADER = "X-VCell-Provenance";
export const ETAG_LAYOUT_PREFIX = "vcell-layout-";

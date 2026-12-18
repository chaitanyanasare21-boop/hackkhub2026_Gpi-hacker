/** Texts that are shown verbatim in the UI and in exported reports. */

export const PREDICTED_DISCLAIMER =
  "PREDICTED = model output (deep ensemble, calibrated). Not an experimental measurement.";

export const OBSERVED_DISCLAIMER =
  "OBSERVED = measured pseudo-bulk standardized delta from the held-out screen.";

export const BASELINE_DISCLAIMER =
  "Every predicted value is shown beside baselines fitted on the same training split " +
  "(perturbation-agnostic mean delta, ridge on network embeddings, kNN transfer).";

export const SCHEMATIC_DISCLAIMER =
  "Schematic cell — geometry is illustrative, not to scale. Gene positions encode " +
  "network similarity (precomputed force-directed layout), not subcellular localization.";

export const SCATTER_NOTE =
  "Axes: OBSERVED standardized delta (x) vs PREDICTED ensemble mean (y), one point per gene. " +
  "Headline metrics are computed in the backend only; this scatter is a visualization.";

export const INTERVAL_NOTE =
  "90% interval = PREDICTED mean ± 1.645 × conformal-calibrated SD (multiplicative scale fitted " +
  "on the calibration split only).";

export const SIMULATION_NOTE =
  "Simulation only: policies run on a deterministic ridge-per-gene surrogate over paired seeds. " +
  "It does not replace wet-lab experiments; hit recovery and Recall@1 are shown with paired-seed " +
  "95% bootstrap CIs against the pure-random baseline.";

export const AL_RANDOM_FLOOR_NOTE =
  "The default hybrid policy always keeps a non-zero random share in every round " +
  "(30% community-stratified random at round 0; 50% exploit + 50% random in later rounds).";

export const TRAIN_SPLIT_NOTE =
  "OBSERVED is unavailable for training-split perturbations: the model was fitted on them. " +
  "Only held-out perturbations (val / calib / test) carry observed data.";

/** 90% two-sided normal quantile for interval display. */
export const Z90 = 1.6448536269514722;

export const METHODS_FOOTNOTE = [
  "Methods: split by perturbation (train/val/calib/test, stratified by network community); no target appears across splits.",
  "Model: deep ensemble (>=5 MLPs over pair+target features), MSE + InfoNCE + sign-agreement loss.",
  "Calibration: conformal-multiplicative SD scaling fitted on the calibration split only.",
  "Baselines on identical splits: perturbation-agnostic mean delta, ridge on network features, kNN transfer over the network.",
  "Metrics: Pearson@top100/top500, retrieval Recall@1/@5 with chance annotation, direction concordance, target check, effect-size quartiles, 90% interval coverage; 95% bootstrap CIs and paired-bootstrap comparisons.",
  "Active learning: append-only budget ledger; simulation over paired seeds; paired-seed bootstrap CIs vs pure random.",
].join(" ");

# VirtualCell3D — Methods

This document describes exactly how every number, label and chart in the UI is produced:
preprocessing, split-by-perturbation evaluation, baselines, calibration, the headline
ensemble, and the active-learning (AL) policies and simulation protocol. Where a design
choice involves a trade-off, the trade-off is stated explicitly.

Everything below is implemented in `services/ml/virtualcell_ml/` and computed **in the
backend only**. The web app (`apps/web`) renders precomputed artifacts and binary bundles;
it never computes a reported metric.

---

## 1. Conventions and non-negotiable semantics

| Label | Meaning |
| --- | --- |
| **PREDICTED** | Output of the model (deep ensemble, calibrated). Not an experimental measurement. |
| **OBSERVED** | Measured pseudo-bulk standardized delta from a **held-out** screen split (`val` / `calib` / `test`). Never shown for training-split perturbations — for those the API omits the `observed_delta` vector and sets `mode_availability.observed = false`; the UI shows "OBSERVED unavailable". |
| **BASELINE** | Prediction from a reference method fitted on the *same* training split. |
| **SCHEMATIC** | 3D cell geometry is illustrative, not to scale. Gene positions encode network similarity (precomputed force-directed layout), **not** subcellular localization. This disclaimer is in the layout header, the viewport overlay, the PDF report and the CSV metadata. |

Rules enforced by the implementation and the test suite:

- Every metric is displayed beside at least the perturbation-agnostic mean baseline
  (`baseline_mean` is always present in prediction bundles and the metrics table).
- Splits are by **perturbation**, never by cell. No target gene appears in more than one
  split (`splits.assert_no_split_leakage` raises `SplitLeakageError` otherwise).
- Fitting uses only `split == "train"`. Calibration uses only `split == "calib"`. Reported
  metrics use only `split == "test"`. `train.py` asserts this with
  `check_ids_respect_split`.
- When the headline model does not beat baselines, `beats_baselines` is `false`, the
  metrics document carries `failing_baselines` and a human-readable `failing_note`, and the
  UI renders an explicit red **Baseline failure** banner (`baseline-failure-banner`)
  instead of a success badge.

---

## 2. Fixture dataset (development, CI, demo)

`services/ml/virtualcell_ml/fixture.py` generates a synthetic CRISPRi Perturb-seq screen
(`.h5ad`) deterministically from `PipelineConfig.seed` (default `13`): 192 genes × (96
control cells + 140 perturbations × 24 cells), 8 network communities. Each perturbation
knocks down one target gene (`PERT_<symbol>`, symbol `GENE{id:03d}`), including a direct
on-target transcript reduction. Effects propagate over a modular STRING-like interaction
network through a nonlinear saturating diffusion with target-specific amplitude, which
produces non-linear structure that a linear baseline cannot capture. The generator and its
network/GO annotations are synthetic; **numbers from the fixture demonstrate the pipeline
and UI, not biology.**

The real-data path is `python -m virtualcell_ml.cli ingest --h5ad <path> --dataset-id <id>
[--edges <file> --annotations <file>]`. If no network metadata is supplied, a seeded
synthetic network is used and the dataset is marked `gene_metadata_source:
synthetic-fallback` — this caveat is recorded in `dataset.json` rather than hidden.

---

## 3. Preprocessing (`preprocess.py`)

Fixed order; all parameters are written into `dataset.json` and hashed into the dataset
version.

1. Library-size normalization to `target_sum = 1e4` (`scanpy.pp.normalize_total`).
2. `log1p`.
3. Per-gene control mean / SD (ddof = 1) over control cells (`perturbation == "control"`).
4. HVG flag: top 40 % of genes by control-cell variance ∪ all target genes. (HVG is
   recorded per gene; deltas are computed for all genes.)
5. Pseudo-bulk delta per perturbation:
   `delta[p, g] = (mean_perturbed[p, g] − mean_control[g]) / max(control_SD[g], 1e-6)`.
   Sign convention: negative = transcript reduced by knockdown.
6. Split assignment by perturbation, stratified by target network community (see §4).
7. Parquet tables (`genes`, `annotations`, `network_edges`, `perturbations`, `deltas`) +
   `dataset.json`.

`dataset_version = "<dataset_id>@v1-<sha256[:12]>"` over the source content digest, the
gene-order hash, the preprocessing parameters and the seed. A hit is defined as
`effect_norm >= quantile_0.75(effect_norm)` across all perturbations; the exact threshold
is stored in `dataset.json` (`hit_threshold`, `hit_definition`).

**Determinism.** Before control statistics and deltas are computed, `control_mean`,
`control_sd` and the network edges are quantized to the float32 dtype persisted in Parquet
and the dense adjacency is rebuilt from the persisted edge table, so a fresh run reproduces
the stored dataset tables bit-for-bit instead of depending on float64 intermediates.

---

## 4. Splits and leakage guards (`splits.py`)

- Split unit: perturbation. Fractions: `test = 0.17`, `val = 0.10`, `calib = 0.07`,
  remainder `train`; allocated per network community with a seeded shuffle
  (`seed + 1009`) and largest-remainder rounding. With the per-community guarantees, fixture
  seed 13 yields 93 train / 16 val / 8 calib / 23 test (140 perturbations).
- `assert_no_split_leakage` rejects: duplicate perturbation ids, unknown split labels, any
  target gene shared between train and a held-out split, and any target gene appearing in
  more than one split.
- `check_ids_respect_split` is called before fitting (train only) and before calibration
  (calib only).
- `val` is reserved for development/hyper-parameter inspection; reported metrics never use
  it. `calib` is used exclusively for the conformal scale. `test` is scored once, at the
  end of the pipeline.

---

## 5. Features (`features.py`)

A perturbation of unseen target `t` is represented without any learned per-target
embedding, by the concatenation of pair features for `(t, j)` and target descriptors for
`t`:

- **Pair features** `(t, j)` (10 dims): direct weighted adjacency `A`, normalized-diffusion
  powers `S, S², S³` where `S = D^{-1/2} A D^{-1/2}`, shortest-path bucket
  `1 / (1 + dist(t, j))`, same-community indicator, GO cell-component Jaccard overlap, GO
  biological-process Jaccard overlap, normalized responder control expression, self
  indicator `[t == j]`.
- **Target features** `t`: normalized degree, normalized log degree, clustering
  coefficient, one-hot community, normalized control mean, normalized control SD.

The model input for gene `j` given target `t` is `concat(pair_features[t, j],
target_features[t])`.

---

## 6. Headline model (`model.py`, `train.py`)

- **Architecture**: `PerturbationMLP` — `Linear(D, 64) → GELU → Linear(64, 64) → GELU →
  Linear(64, 1)`, applied independently to each responder gene, where `D` is the pair +
  target feature width.
- **Loss**: `L = 1.0 · MSE + 0.5 · InfoNCE(τ = 0.07) + 0.3 · sign_agreement`.
  - InfoNCE is symmetric contrastive loss between predicted and observed standardized
    delta vectors within a minibatch (cosine-normalized). It is required: without it the
    model collapses toward the mean perturbation effect on small perturbation counts.
  - Sign agreement penalizes predicted signs disagreeing with observed signs on the top-30
    observed |Δ| genes of each perturbation.
- **Optimization**: AdamW (lr 2e-3, weight decay 1e-4), cosine annealing, 60 epochs,
  batch 24, gradient clipping at norm 5.0.
- **Deep ensemble**: 5 members; member `i` has seed `seed·1000 + i·97 + 11` and is fitted
  on a bootstrap resample over perturbations (deduplicated, keeping at least half the
  perturbations). Predictive mean = ensemble mean; predictive SD = ensemble SD (ddof = 1)
  with a floor of `sd_floor = 0.03`.
- All randomness derives from `PipelineConfig.seed`; the checkpoint hash is a SHA-256
  content hash over weights and metadata (`sha256:...`), recorded in `model.json`,
  `metrics.json`, every API response header and the exported CSV/PDF.
- **CPU determinism**: each ensemble member is fitted with `torch.set_num_threads(1)`
  (previous setting restored afterwards) to remove multi-threaded reduction
  non-determinism. Combined with the float32 preprocessing quantization (§3), retraining
  seed 13 reproduces the stored checkpoint hash exactly
  (`sha256:1fafc6db4939edbee11a7be4b2b3b6b3143076365bcb06b85af6947dd1bf8d49`).

---

## 7. Calibration (`calibrate.py`)

Method: **`conformal-multiplicative`**, fitted on the **calibration split only**.

For every `(perturbation, gene)` pair in `calib`, form the nonconformity residual
`r = |obs − pred| / max(sd_raw, 1e-8)`. With finite-sample conformal quantile level
`q_level = min(1, ceil((n + 1)·0.90) / n)`, let `q` be the `q_level` empirical quantile
(higher interpolation). The multiplicative scale is `scale = max(q / z₉₀, 1e-6)` with
`z₉₀ = 1.6448536269514722`, and `sd_calibrated = scale · sd_raw`.

The UI shows the 90 % interval as `PREDICTED mean ± 1.645 · sd_calibrated`. Calibration
status string (e.g. `conformal x1.234 @ 90% (calib coverage 0.903)`) is part of the
provenance shown in the top bar and exports. Coverage on the test split is reported raw and
calibrated (`coverage_90_raw`, `coverage_90_calibrated`).

---

## 8. Mandatory baselines (`baselines.py`)

All baselines are fitted on the identical training split and evaluated on the identical
test split with the same code path as the headline model.

| Model id | Definition | Hyper-parameters |
| --- | --- | --- |
| `baseline_mean` | Perturbation-agnostic mean delta over training perturbations (non-negotiable; always displayed). | — |
| `baseline_ridge` | Multi-output ridge regression on `concat(S, S², S³, target_features)` of the target. | `alpha = 10.0` |
| `baseline_knn` | Weighted average of the `k` most cosine-similar training targets over the same network signature; a target is never its own neighbor. | `k = 5`, softmax temperature `0.1` |
| `gears` | Adapter slot for GEARS (Snap-Stanford). Available only if the `gears` package is importable. | Unavailable here: `available = false`, excluded from metrics/beat checks, never fabricated. |

Baselines produce no native predictive intervals. For the coverage columns only, each
baseline is assigned a per-gene sigma equal to its RMS residual on the **training** split
(no held-out data); its `sd_raw` and `sd_calibrated` are identical. This convention is
stated here and in the UI footnote.

---

## 9. Evaluation (`metrics.py`, `evaluate.py`)

Computed on `split == "test"` only (23 held-out test perturbations in the default fixture;
47 held-out perturbations in total across val/calib/test).

Per held-out perturbation `i` with predicted mean `p_i`, calibrated SD `s_i` and observed
`y_i`:

- **Pearson@top100 / Pearson@top500**: Pearson correlation between `p_i` and `y_i` on the
  `k` genes with largest `|y_i|` (k = 100 and 500, capped at the number of genes; the
  fixture has 192 genes so `top500` uses all genes).
- **Direction concordance**: fraction of the top-100 observed |Δ| genes whose predicted and
  observed signs agree.
- **Retrieval rank**: for each held-out perturbation, cosine similarity between `p_i` and
  every held-out observed delta `y_j`; rank = `1 + #{j : sim(i, j) > sim(i, i) + 1e-12}`
  (pessimistic on ties). Recall@1 = fraction with rank 1; Recall@5 = fraction with
  rank ≤ 5. Because the retrieval pool is the `n_heldout` test perturbations, uniform
  chance is `1 / n_heldout` for Recall@1 and `min(5, n_heldout) / n_heldout` for Recall@5;
  both are stored beside every model's recall values and annotated in the UI and the
  retrieval panel.
- **Target check**: Pearson correlation across held-out perturbations between predicted
  and observed on-target delta (`p_i[target_i]` vs `y_i[target_i]`), plus mean predicted
  and mean observed on-target reduction. The CI is a perturbation-bootstrap normal
  interval (`mean ± 1.96 · SE`, clipped to `[−1, 1]`).
- **Effect-size quartiles**: test perturbations are rank-partitioned into Q1 (weakest) …
  Q4 (strongest) by observed effect norm; Pearson@top100 and direction concordance are
  aggregated per quartile with bootstrap CIs.
- **90 % interval coverage**: per perturbation, fraction of genes with
  `|y_i − p_i| ≤ z₉₀ · s_i`, reported for raw and calibrated SD.
- **Retrieval-rank histogram**: counts of test perturbations per rank bin (≤ 20 bins).

**Aggregation and uncertainty.** Means over perturbations are reported with 95 % bootstrap
CIs (1000 resamples over perturbations, seeded from the pipeline seed; interval bounds are
widened to include the point estimate so `ci_low ≤ mean ≤ ci_high` always holds).
`SE(þ)` denominators use population variance; degenerate correlations (zero variance)
return `0.0` rather than `NaN`.

**Model-vs-baseline comparisons.** For each baseline in `{baseline_mean, baseline_ridge,
baseline_knn}` and each metric in `{pearson_top100, pearson_top500, recall_at_5,
direction_concordance}`, a **paired bootstrap** over perturbations computes the mean
difference `headline − baseline` with a 95 % CI; `improved = (delta > 0 and ci_low > 0)`.

**Verdict.** `beat_mean` / `beat_ridge` are the `improved` flags on **Pearson@top100** for
the mean and ridge baselines; `beats_baselines = beat_mean and beat_ridge`.
`failing_baselines` lists every baseline not beaten on that metric (including `baseline_knn`
when applicable) and `failing_note` names the first failing comparison. The web UI renders
`baseline-failure-banner` whenever `beats_baselines` is `false` and lists the failing
comparison; this is the single source of truth — the frontend does not recompute it.

---

## 10. Active-learning engine (`active/policies.py`, `active/ledger.py`)

### Objectives

- `find_hits`: expected improvement on effect strength.
- `learn_model`: coverage-oriented acquisition via BADGE-style embeddings / k-means++
  seeding.

### Acquisition functions

- **Random**: uniform without replacement (`component = "random"`).
- **Uncertainty**: top-k by predictive uncertainty (`component = "uncertainty"`).
- **Greedy expected effect**: top-k by predicted effect norm (`component =
  "expected_effect"`).
- **Expected improvement (EI)**: `EI(μ, σ) = (μ − best − ξ)·Φ(z) + σ·φ(z)` with
  `z = (μ − best − ξ)/σ`, `ξ = 0.01`; incumbent defaults to the 90th percentile of the
  available pool's effect norms when not supplied.
- **BADGE score**: normalized uncertainty × `(0.25 + normalized distance to the
  already-observed embedding set)`, distance normalized to the candidate pool max.
- **k-means++ seeding**: distance-weighted sampling of `k` batch elements;
  `initial_points` biases the first picks toward existing coverage.

### Default hybrid policy (`default_hybrid`)

- **Round 0**: `round(0.30 · k)` (at least 1 when `k ≥ 2`) community-stratified random
  picks; the remaining picks use the objective's exploit score with **at most one candidate
  per embedding cluster**, then backfill from leftovers (for `learn_model`, k-means++
  seeding is used for the non-random share).
- **Later rounds**: `round(0.50 · k)` exploit picks (`component = "expected_effect"` or
  `"uncertainty"`) and the rest stratified random picks **within embedding clusters**. For
  `find_hits` the exploit score is `EI × (0.25 + 0.75 · normalized uncertainty)`; for
  `learn_model` it is `BADGE × (0.3 + 0.7 · normalized effect norm)`. The exploit picks are
  de-duplicated by embedding cluster.
- **The random share is never zero**: for `k ≥ 2` later rounds allocate at least one random
  pick, so the policy can always escape an exploit-only loop. This is stated in the UI
  (`AL_RANDOM_FLOOR_NOTE`).

### Budget ledger invariants (`active/ledger.py`)

- Append-only: every proposal writes one `proposed` ledger entry per picked gene; every
  observation upload writes one `observed` entry per gene. Entries carry a monotonic `seq`,
  timestamp, round index, policy, seed and actor; the SQLAlchemy model raises
  `ImmutableRecordError` on update/delete (`db.py`), and the audit log uses the same
  append-only guard.
- **Never overspend**: the next batch size is `min(batch_size, budget_remaining, remaining
  candidates)`. Budget is also capped by the candidate pool at run creation.
- **Never repeat**: ledger genes are excluded from every later proposal; a duplicate gene
  upload is rejected (schema-level 422) and an already-observed gene/round is rejected
  (409).
- **Observation validation**: the upload must contain exactly the proposed genes for that
  round; missing genes → 409 `incomplete_observations`, wrong symbol → 409
  `symbol_mismatch`, negative values or duplicate entries → 422, unknown round → 409
  `unknown_round`, round already observed → 409 `already_observed`.
- **State machine**: `active` → (`closing` when the budget is exhausted with a pending
  round) → `completed` after those observations are submitted. Proposing while a round is
  pending → 409 `pending_observations`; proposing with no budget → 409
  `budget_exhausted`.
- **Determinism**: the RNG for round `r` is seeded with `run.seed + 1000·r + 7`; the
  round's `config` (policy, objective, rng_seed, batch size, pool composition) is stored on
  the round row and returned by the API.

---

## 11. Policy-comparison simulation (`active/simulate.py`)

**Goal.** Compare `default_hybrid`, `random`, `uncertainty` and
`greedy_expected_effect` under an identical fixed wet-lab budget with paired seeds and
report curves with CIs.

**Protocol.**

1. For each of `n_seeds` seeds (`seed_s = seed + 7919·s`, default 50 seeds), draw a random
   pool of `pool_size = 60` perturbations from the dataset and reveal `n_init =
   round(0.30 · pool_size)` of them as initially observed. All policies share the identical
   pool, initial observed set and seed. Hits are perturbations with `is_hit == true`
   (effect norm ≥ 75th percentile).
2. Spend `budget` (default 30) in batches of `batch_size` (default 6) on the hidden
   candidates. At budget checkpoint 0 and after each batch, record:
   - **Hit recovery**: fraction of the pool's hits that have been observed so far;
   - **Held-out Recall@1**: among the still-unobserved candidates, fraction whose predicted
     delta ranks their true delta first by cosine similarity.
3. **AUC** of each curve over the budget axis is the trapezoidal area divided by the budget
   span.
4. 95 % CIs for curve points and AUCs are percentile bootstrap intervals over seeds
   (widened to contain the point estimate).
5. **Comparisons** vs the pure-random baseline use **paired-seed** bootstrap CIs on the
   per-seed AUC difference; `improved = (ci_low > 0)`.

**Surrogate learner.** The simulation uses a deterministic closed-form **ridge regression
per responder gene** (`alpha = 5.0`) on the *exact same pair+target feature tensor* as the
headline model. After each revealed batch the surrogate is refitted on all observed
perturbations of that seed. Candidate features for acquisition are the surrogate mean
(used for predicted effect norm), per-gene predictive SD (uncertainty), the concatenated
`[mean, sd]` embedding, and the predictive SD of the effect norm.

**Why a surrogate instead of refitting the deep ensemble every simulated round.** The
headline model is a 5-member PyTorch ensemble trained for 60 epochs; refitting it
`4 policies × 50 seeds × 5 batched rounds = 1000` times would make the simulation
prohibitively slow and add stochastic training noise into the paired policy comparison.
The per-gene ridge surrogate is closed-form, deterministic and fast, so the comparison
isolates the *policy* rather than optimizer noise. The trade-off is that absolute hit
recovery / Recall@1 values are those of the surrogate, not of the deep ensemble; the UI
(`al-simulation-note`) and the API (`surrogate.type = "ridge-per-gene"`) state this
explicitly ("Simulation only"). The live AL run API (§10) uses the actual deployed ensemble
predictions as candidate scores.

**Reproduce.**

```bash
scripts/reproduce_al_simulation.sh
# or directly:
uv run python -m virtualcell_ml.cli al-simulate --seed 13 --seeds 50 --budget 30 \
  --batch-size 6 --pool-size 60 --dataset fixture-crispr-pilot
```

The command overwrites `artifacts/al/simulation.json` and the manifest entry served at
`GET /api/v1/al/simulation`.

---

## 12. 3D visualization (`layout.py`, `apps/web/src/components/cell`)

- **Layout**: 192 genes are seeded at community anchors (golden-spiral points on a sphere)
  with seeded jitter, then 220 iterations of a force-directed layout (repulsion, network
  attraction, community cohesion, shell projection) constrained to the spherical shell
  between `nucleus_radius · 1.12` and `0.92 · cell_radius` (`cell_radius = 0.78`,
  `nucleus_radius = 0.22`). 64 k-means clusters with centroids are stored for LOD glyphs.
- **Determinism**: layout bytes are byte-identical for the same dataset tables and seed;
  the ETag is `"vcell-layout-" + sha256(layout.bin)[:16]` and the layout endpoint supports
  `If-None-Match` → 304.
- **Disclaimer**: the layout header carries `LAYOUT_DISCLAIMER`; the viewport shows
  `SCHEMATIC_DISCLAIMER` persistently.
- **Rendering**: genes render as an `InstancedMesh` up to 20 000 nodes and switch to a
  GPU-sprite `Points` path above that; node color/scale/emissive are driven by shader
  uniforms updated in `useFrame` (no per-frame React state). Picking uses a GPU ID buffer.
  LOD: when `lodMode == "auto"` and camera distance exceeds 3.05 with more than 600 nodes,
  cluster glyphs replace individual genes.
- **Modes**: Predicted / Observed / Difference (residual, held-out only) / Uncertainty.
  Observed and Difference are disabled for training-split perturbations.
- **Performance benchmark** (`pnpm --filter web perf:benchmark`): renders 25 000 synthetic
  nodes at the shell radius and reports frame-time percentiles; the target is p95 ≤ 16.7 ms
  (60 fps), measured after a 60-frame warmup over 600 frames. The benchmark page and the
  script report the actual numbers; on software GL the script can be run with
  `VCELL_BENCH_ENFORCE=0` to record without failing.

---

## 13. Provenance and traceability

Every artifact and response is traceable through:

- `dataset_version` (content digest + gene-order hash + preprocessing + seed),
- `model_checkpoint_hash` (`sha256:` content hash of ensemble weights + calibration),
- `code_commit` (`VCELL_CODE_COMMIT`; defaults to `dev` outside CI/Docker),
- `seed`,
- `calibration_status` (scale, level and calib coverage),
- `gene_index_hash`.

These are returned in `GET /api/v1/me`, `/datasets`, `/perturbations`, the prediction
bundle header, `/eval/metrics`, `/al/simulation`, and in the `X-VCell-Provenance` header
on **every** HTTP response (set by middleware). The web top bar displays dataset version,
checkpoint hash, seed, calibration status and code commit; CSV and PDF exports embed the
same values per row/report.

---

## 14. External evaluation, blind oracle, ablations, gene activity and `outputs/`

`python -m virtualcell_ml.cli outputs [--out-dir outputs --seeds 6 --skip-ablations]`
rebuilds the self-contained audit bundle `outputs/` (`REPORT.md`, `README.md`,
`summary.json` and the per-area folders below). It is deterministic given the stored
artifacts, the pipeline seed and the pre-declared oracle seeds. The same command (or the
standalone `python -m virtualcell_ml.cli outputs-site [--out-dir]`) also compiles the static
results website in `outputs/site/` (§14.7).

### 14.1 Stage 1 — cell-eval2 (`cell_eval2_eval.py`)

- Predictions are mapped back to a synthetic count space (`control_mean + predicted_std_delta ·
  control_sd`, clip ≥ 0, `expm1`, library-size normalization) and drawn from a Gamma-Poisson
  observation model with screen-matched library size and dispersion, using **common random
  numbers** (seed `20261218`) for the headline model and the `baseline_mean`,
  `baseline_ridge`, `baseline_knn` predictions.
- Scored on the 23 held-out test perturbations with **cell-eval2** (version 0.22.0, scanpy DE
  backend): Perturbation Discrimination Score (L1/L2/cosine), Wilcoxon DE overlap/precision,
  expression MAE, delta MAE and delta Pearson.
- Verdict: `pds_l1` strictly beats `baseline_mean`; `pds_l1`, DE overlap and MAE beat
  `baseline_ridge` (paired perturbation bootstrap 95 % CI). The internal evaluator metrics
  (§9) are reported beside every cell-eval2 table for consistency.

### 14.2 Stage 2 — hidden blind oracle (`oracle.py`, `routers/oracle.py`)

- Each `(cell_line, blind_seed)` defines a deterministic **synthetic** Perturb-seq-style
  screen (288 genes, 256 perturbations, 32 never-acquired probe perturbations, 24 initial
  observations, 200 candidates, batch 20, 10 rounds). K562 and RPE1 are distinct
  parameterized cell-line contexts; **these are not real K562/RPE1 measurements**.
- Policies: `adaptive` (uncertainty × effect disagreement), `random` (uniform without
  replacement = Uniform Random Acquisition) and `linear` (ridge-linear greedy exploit).
- Metric: **ALC-AUC** = mean over rounds 1–10 of probe Pearson@top100 (probe perturbations are
  never acquired). Paired bootstrap 95 % CIs over replicate seeds `blind_seed + 7919·k`
  (default pre-declared `blind_seed = 2026`, 6 seeds). Round 10 is tied by construction
  because 24 init + 10 × 20 candidates exhausts the 200-candidate pool, so all policies are
  fit on the same observed set; the adaptive advantage is an acquisition-phase advantage in
  rounds 1–9.
- Pass rule: ALC-AUC strictly greater than `random` with paired 95 % CI lower bound > 0
  (comparison against `linear` is also reported). Uncertainty pass rule:
  Spearman(pred SD, actual RMSE) > 0 with 95 % CI lower bound > 0.
- **Live stage swap:** `GET /api/v1/oracle/blind?cell_line=K562|RPE1&blind_seed=<int>&n_seeds=<1..8>`
  runs the same 10-round loop on a freshly seeded unseen screen and returns per-round curves
  for all three policies (used by the UI live-oracle panel). `outputs/unseen_oracle/` records
  single-seed fresh runs (`blind_seed` in 777, 2027, 31415, 20261218 for both lines) and checks
  that the K562 and RPE1 screens differ for the same seed. Single fresh seeds are noisy and
  are reported as-is without cherry-picking; the headline Stage-2 verdict uses the
  pre-declared multi-seed split.

### 14.3 Uncertainty calibration vs OOD error

Per probe perturbation at the final round, predicted uncertainty is the RMS posterior SD
across genes and actual error is the RMSE against the true delta. Primary metric:
Spearman(pred SD, RMSE) pooled across probe perturbations and seeds with bootstrap 95 % CI;
also Pearson, correlation against top-100-gene error, and coverage@90. Reported in
`outputs/uncertainty/` and `outputs/REPORT.md` §3.

### 14.4 Ablations

- Stage 1 variants trained from the same split and seeds: `production` (full loss +
  residual prior), `no_residual_prior`, `no_contrastive`, `no_sign`, `only_mse`; scored with
  the internal evaluator and cell-eval2. The production row is cross-checked against the
  stored checkpoint metrics.
- Stage 2 policy variants: `production` (α = 3), `sigma2_only`, `alpha_1`, `alpha_10`;
  scored with ALC-AUC against random on both cell lines. Production is cross-checked against
  the official oracle verdict. Results are reported transparently even when a variant
  outperforms production on an individual metric.

### 14.5 Gene activity on the cell body (`gene_activity.py`)

- For **every** perturbation (140, including unseen/held-out targets) and every gene (192)
  the bundle reports the predicted standardized delta activity (`PREDICTED`), calibrated SD,
  90 % interval (`activity ± 1.6449 · sd_calibrated`), response rank/direction/responder
  flags, and the gene's fixed schematic cell-body position and shell from `layout.bin` (gene
  positions encode network similarity, **not** subcellular localization).
- `OBSERVED` activity is populated **only** for held-out splits (`val`/`calib`/`test`; empty
  for `train`) and equals the measured `delta_matrix` entry; this is asserted in the
  correctness audit.
- Files: `gene_activity/gene_activity_all.{parquet,csv}` (26 880 rows × 30+ columns),
  `per_perturbation/<perturbation_id>.csv` (140 files), `perturbation_index.csv`,
  `top_activity_by_perturbation.csv`, `gene_body_hotspots.csv`, `region_summary.csv`,
  `heldout_validation.csv` (23 test perturbations; recomputed Pearson@top100, direction
  concordance and coverage@90 are cross-checked against the stored metrics within 1e-6 to
  allow float32 Parquet round-trip), `summary.json`, `README.md`.

### 14.6 Correctness audit (`outputs/correctness_check/`)

Automated checks over saved files: checkpoint hash and provenance consistency, split
integrity / zero target leakage, prediction artifact round-trip, calibration scale,
determinism, oracle protocol (probe perturbations never acquired, round budget, seeds),
cell-eval2 comparison consistency, gene-activity validation vs stored metrics,
label/disclaimer presence, observed-activity-only-on-held-out, and fresh-seed recording.
The build verdict and per-check table are in `correctness_check.json` / `.md`.

### 14.7 Static results website (`outputs_site.py`, `site_assets/`)

`python -m virtualcell_ml.cli outputs-site [--out-dir]` (also invoked at the end of
`outputs`) compiles the saved files of `outputs/` into a self-contained static website in
`outputs/site/`:

- `index.html`, `assets/style.css`, `assets/app.js` — copied verbatim from
  `services/ml/virtualcell_ml/site_assets/`: plain HTML/CSS/vanilla JS with **no CDN or
  network dependency** (charts are hand-built SVG), so the directory can be served by any
  static file server or opened offline.
- `data/site_data.js` — `window.VCELL_SITE_DATA = {...}`: a JSON payload assembled by
  `collect_site_data` **only from files already written by the outputs build**
  (`summary.json`, `stage1/`, `stage2/`, `uncertainty/`, `unseen_oracle/`, `ablations/`,
  `gene_activity/`, `correctness_check/`). Nothing is re-evaluated or recomputed in the
  generator or the browser; the site renders the stored verdicts, metrics, tables, curves
  and check results unchanged. Per-perturbation gene-activity arrays (`a` predicted
  activity, `sd` calibrated SD, `o` observed or `null`) are emitted in canonical gene-id
  order with 4-decimal rounding; gene positions are the layout coordinates divided by the
  median radius ratio (max radius ≈ 0.78), carrying the schematic-position disclaimer of
  §14.5.
- `site_manifest.json` — `schema: "vcell-outputs-site-v1"`, `overall_pass`, `n_files`,
  `bytes`, `counts{genes, perturbations, gene_activity_rows, audit_checks, unseen_runs}`.

Page sections: overview (verdict cards, provenance, rubric evidence, caveats), Stage 1
(grouped bar chart, cell-eval2 and internal tables vs baselines, calibration), Stage 2
(learning curves for adaptive/random/linear with CI bands, ALC-AUC, paired comparisons,
round deltas, verdicts), uncertainty (scatter with policy switch, stats, calibration
table), unseen / fresh-seed / cell-line-swap oracle runs, ablations, gene activity on the
cell body (perturbation picker incl. held-out filter, predicted/observed/uncertainty modes,
gene-body SVG with 192 schematic gene positions, shells, nucleus and membrane; top-gene
table, hotspots, regions, held-out validation, per-perturbation downloads), correctness
audit (all checks with evidence), downloads (grouped links into `/outputs-files/`).

Labels follow §1: predictions are marked **PREDICTED**, held-out measurements
**OBSERVED** (the observed mode falls back to predicted and says so for train-split
perturbations), the schematic-position disclaimer is persistent, and `overall_pass` /
per-check PASS–FAIL pills are rendered from stored booleans. Timestamps use
`summary.generated_at`, so rebuilding from the same `outputs/` directory is byte-identical
(asserted in `services/ml/tests/test_outputs_site.py`).

The FastAPI app serves the site at `GET /outputs-site/` and the raw bundle at
`GET /outputs-files/{path}` for the download links, mounted with `StaticFiles` when
`VCELL_OUTPUTS_DIR` (default `./outputs`) exists (API tests in
`services/api/tests/test_api_outputs_site.py`); Vite proxies both paths in dev and preview.
In single-port mode the same process also serves the built web workbench at `GET /`
(`_SpaStaticFiles` over `VCELL_WEB_DIR`, default `./apps/web/dist`, mounted last so
`/api/v1`, `/healthz`, `/outputs-site` and `/outputs-files` win): extension-less paths that
are not reserved prefixes and missing static files keep their 404, other extension-less
paths fall back to `index.html`. The web client already uses a relative API base, so the
same build talks to whichever origin served it (API tests in
`services/api/tests/test_api_web_static.py`).

---

## 15. Limitations and honest reporting

- The default dataset is a **synthetic fixture**; its metrics demonstrate the pipeline, not
  biological validity.
- **GEARS** is an availability-checked adapter slot only; it is reported as unavailable and
  excluded from comparisons rather than approximated.
- The AL simulation uses the ridge surrogate described in §11; live runs use the deployed
  ensemble's precomputed predictions for the dataset's perturbed targets and do not retrain
  between rounds.
- Baselines have no native predictive intervals; their coverage columns use a
  training-residual sigma convention (§8).
- The 3D scene is schematic: geometry is illustrative and gene positions represent network
  similarity, not localization. The cell shell, nucleus and organelles are not derived from
  imaging data.
- With 192 genes the `Pearson@top500` metric uses all genes and therefore equals the
  genome-wide correlation for the fixture; it is kept for schema consistency with larger
  screens.
- The K562/RPE1 hidden oracle screens are deterministic synthetic constructs, not real
  cell-line measurements; they exist to test the acquisition loop end-to-end. Fresh single
  blind seeds are noisy (because Stage-2/uncertainty checks use a CI over seeds), so the
  pre-declared multi-seed split (`blind_seed=2026`, 6 seeds) is used for the headline
  verdict and the fresh-seed single runs are reported alongside without cherry-picking.
- Raw deep-ensemble SD severely undercovers (raw coverage ≈ 0.20), which is why the
  conformal multiplicative scale is large (×6.7607) and the calibrated 90 % interval is
  correspondingly wide; predicted uncertainty correlates only modestly with OOD error
  (Spearman ≈ 0.20–0.24).
- Ablations show that some variants outperform production on individual metrics (e.g.
  `only_mse` on cell-eval2 PDS, `alpha=10` on Stage-2 ALC-AUC); all ablation rows are
  reported in `outputs/ablations/` rather than hiding unfavourable comparisons.
- The results website is a static rendering of the saved `outputs/` files: it performs no
  computation and cannot disagree with `REPORT.md` / `summary.json`, but its payload
  (`outputs/site/data/site_data.js`, ~1 MB) is loaded in full on page open and targets the
  default fixture bundle. When served through the API the site and raw files are public
  (no auth), which is intended for local network review; `VCELL_DEV_AUTH=true` is not
  production authentication.
- Runtime verification was performed locally (Python 3.11 venv, Node 20/pnpm 9.12: pytest,
  typecheck/build, Vitest, live API + Vite proxy, headless-browser check of the results
  site, single-port backend serving the built workbench + results site on `:8000`, and LAN
  access over `0.0.0.0` binding); Docker Compose, Kubernetes, Playwright E2E/visual tests and
  the perf benchmark were not executed in this environment — their commands are listed in
  `README.md` and wired into `.github/workflows/ci.yml`.

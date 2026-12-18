# VirtualCell3D — Outputs report

Generated: 2026-12-18T17:16:53+00:00 (build runtime 382.1 s)

**Labels:** every model output is `PREDICTED`; measured pseudo-bulk deltas are `OBSERVED` and are only populated for held-out perturbations. No metric is shown without its baseline.

**Provenance:**
- Dataset: `fixture-crispr-pilot@v1-b8f3aca5ed56` (synthetic fixture: True), 192 genes x 140 perturbations; splits {'train': 93, 'val': 16, 'calib': 8, 'test': 23} (split unit: `perturbation`)
- Model: `ensemble-v1`, checkpoint `sha256:1fafc6db4939edbee11a7be4b2b3b6b3143076365bcb06b85af6947dd1bf8d49`
- Seed: 13; cell-eval2 common seed: 20261218

## Expected outcome — PASS / FAIL

| Requirement | Rule | Result | Verdict |
|---|---|---|---|
| Stage 1: PDS strictly beats Perturbation-Mean | pds_l1 > baseline_mean | 0.6838 vs 0.5336 | PASS |
| Stage 1: PDS beats Ridge-Linear | pds_l1 > baseline_ridge | 0.6838 vs 0.5909 | PASS |
| Stage 1: DE overlap beats Ridge-Linear | de_wilcoxon_overlap > baseline_ridge | 0.7478 vs 0.0000 | PASS |
| Stage 1: expression MAE beats Ridge-Linear | expr_mae < baseline_ridge | 0.1230 vs 0.1291 | PASS |
| Stage 1: cell-eval2 verdict | all required checks | [] | PASS |
| Stage 2 [K562]: ALC-AUC beats Uniform Random (rounds 1-10) | ALC-AUC delta > 0 with paired 95% CI above 0 | 0.3919 vs 0.3784; delta 0.0136 CI [0.0032, 0.0245]; curve ahead in rounds [1, 2, 3, 4, 5, 6, 7, 8, 9] (round 10 tied by construction after full budget) | PASS |
| Stage 2 [K562]: ALC-AUC beats Ridge-Linear greedy | ALC-AUC delta > 0 | delta 0.0120 CI [0.0049, 0.0195] | PASS |
| Uncertainty [K562]: predicted uncertainty tracks OOD error | Spearman(pred SD, actual RMSE) > 0 with 95% CI lower > 0 | Spearman 0.2000 CI [0.0492, 0.3292] (p=0.00542); coverage@90 0.9003 | PASS |
| Stage 2 [RPE1]: ALC-AUC beats Uniform Random (rounds 1-10) | ALC-AUC delta > 0 with paired 95% CI above 0 | 0.3677 vs 0.3512; delta 0.0164 CI [0.0101, 0.0230]; curve ahead in rounds [1, 2, 3, 4, 5, 6, 7, 8, 9] (round 10 tied by construction after full budget) | PASS |
| Stage 2 [RPE1]: ALC-AUC beats Ridge-Linear greedy | ALC-AUC delta > 0 | delta 0.0064 CI [0.0028, 0.0109] | PASS |
| Uncertainty [RPE1]: predicted uncertainty tracks OOD error | Spearman(pred SD, actual RMSE) > 0 with 95% CI lower > 0 | Spearman 0.2383 CI [0.0918, 0.3633] (p=0.00087); coverage@90 0.8980 | PASS |
| OVERALL | Stage 1 AND Stage 2 (both lines) AND uncertainty (both lines) |  | PASS |

**Overall expected-outcome verdict: PASS**

> Stage 2 uses the pre-declared blind split `blind_seed=2026` with `n_seeds=6` replicate seeds (`blind_seed + 7919*k`), batch size 20, 10 rounds, 32 never-acquired probe perturbations. Round-by-round deltas are reported in Section 2; the pass rule is the pre-declared ALC-AUC (mean over rounds 1-10) paired comparison, not cherry-picked rounds.

## 1. Stage 1 — perturbation prediction fidelity (cell-eval2, held-out test split)

- Evaluated perturbations: **23** (`split == 'test'`)
- Prediction-to-counts: control_mean + predicted_std_delta * control_sd -> clip>=0 -> expm1 -> normalize; Gamma-Poisson counts with screen-matched library/dispersion; common random numbers across models
- cell-eval2 engine: `cell-eval2` version `0.22.0`, DE backend `scanpy`, common random seed `20261218`

| Metric (direction) | ensemble-v1 | baseline_mean | baseline_ridge | baseline_knn |
|---|---|---|---|---|
| pds_l1 (Perturbation Discrimination Score (L1, higher better)) | 0.6838 | 0.5336 | 0.5909 | 0.5573 |
| pds_l2 (Perturbation Discrimination Score (L2, higher better)) | 0.7194 | 0.5455 | 0.5968 | 0.5929 |
| pds_cosine (Perturbation Discrimination Score (cosine, higher better)) | 0.7273 | 0.5731 | 0.6028 | 0.6186 |
| de_wilcoxon_overlap (DE overlap with Wilcoxon ground truth (higher better)) | 0.7478 | 0.0000 | 0.0000 | 0.0109 |
| de_wilcoxon_precision (DE precision (higher better)) | 0.8913 | 0.0000 | 0.0000 | 0.0181 |
| expr_mae (Expression MAE (lower better)) | 0.1230 | 0.1289 | 0.1291 | 0.1433 |
| delta_mae (Delta MAE (lower better)) | 0.1230 | 0.1289 | 0.1291 | 0.1433 |
| delta_pearson (Delta Pearson (higher better)) | 0.3959 | 0.1672 | 0.1797 | 0.1656 |

### Paired comparisons vs baselines (perturbation bootstrap 95% CI)

| Baseline | Metric | Headline | Baseline | Delta | 95% CI | Higher better | Improved (CI) |
|---|---|---|---|---|---|---|---|
| baseline_mean | pds_l1 | 0.6838 | 0.5336 | 0.1502 | [0.0692, 0.2333] | yes | yes |
| baseline_mean | de_wilcoxon_overlap | 0.7478 | 0.0000 | 0.7478 | [0.6043, 0.8804] | yes | yes |
| baseline_mean | expr_mae | 0.1230 | 0.1289 | -0.0059 | [-0.0083, -0.0038] | no | yes |
| baseline_ridge | pds_l1 | 0.6838 | 0.5909 | 0.0929 | [0.0178, 0.1759] | yes | yes |
| baseline_ridge | de_wilcoxon_overlap | 0.7478 | 0.0000 | 0.7478 | [0.6043, 0.8804] | yes | yes |
| baseline_ridge | expr_mae | 0.1230 | 0.1291 | -0.0061 | [-0.0086, -0.0039] | no | yes |
| baseline_knn | pds_l1 | 0.6838 | 0.5573 | 0.1265 | [0.0178, 0.2352] | yes | yes |
| baseline_knn | de_wilcoxon_overlap | 0.7478 | 0.0109 | 0.7370 | [0.5848, 0.8697] | yes | yes |
| baseline_knn | expr_mae | 0.1230 | 0.1433 | -0.0203 | [-0.0253, -0.0157] | no | yes |

### Internal evaluator (held-out test split, standardized deltas)

| Model | Label | Pearson@top100 | 95% CI | Direction | Recall@1 | Cov@90 raw | Cov@90 calib |
|---|---|---|---|---|---|---|---|
| ensemble-v1 | Deep ensemble (headline) | 0.6827 | [0.6547, 0.7106] | 0.7496 | 1.0000 | 0.2009 | 0.8976 |
| baseline_mean | Perturbation-agnostic mean delta | 0.4798 | [0.4470, 0.5131] | 0.7257 | 0.0435 | 0.9246 | 0.9246 |
| baseline_ridge | Ridge regression on gene-network embeddings | 0.4459 | [0.4142, 0.4763] | 0.7117 | 0.0435 | 0.9004 | 0.9004 |
| baseline_knn | Nearest-neighbor transfer over the gene network | 0.3392 | [0.2943, 0.3770] | 0.6565 | 0.0870 | 0.9216 | 0.9216 |
| gears | GEARS (if available) | n/a | n/a | n/a | n/a | n/a | n/a |

Internal `beats_baselines`: **True** (failures: []).

### Uncertainty calibration (Stage 1 conformal scale)

- Method: `conformal-multiplicative`, scale **6.7607**, level 0.9, target z=1.6449
- Calibration-split coverage: raw 0.2057 -> calibrated 0.9017 over 1536 pairs
- Held-out test coverage@90: raw 0.2009 -> calibrated 0.8976 CI [0.8859, 0.9106]

> Note: the raw deep-ensemble SD severely undercovers (calib raw ~0.21); the multiplicative conformal scale fitted on `split == calib` brings calibration coverage to ~0.90 while held-out test coverage is reported above. Full files: `stage1/cell_eval2.json`, `stage1/cell_eval2_comparisons.csv`, `stage1/cell_eval2_per_perturbation.csv`, `stage1/internal_metrics.json`, `stage1/verdict.json`.

## 2. Stage 2 — active learning with the hidden blind oracle (10 rounds, batch 20)

> **Honesty note:** the K562 and RPE1 blind-oracle screens are deterministic *synthetic* Perturb-seq-style screens (parameterized cell-line contexts), not real cell-line measurements. They exist to test the acquisition loop end-to-end and can be swapped live in the API/UI.

| Cell line | Policy | ALC-AUC Pearson@top100 | 95% CI | Final-round Pearson | Final Cov@90 | Unc Spearman |
|---|---|---|---|---|---|---|
| K562 | adaptive | 0.3919 | [0.3553, 0.4255] | 0.4226 | 0.9003 | 0.2000 |
| K562 | random | 0.3784 | [0.3469, 0.4140] | 0.4226 | 0.9003 | 0.2000 |
| K562 | linear | 0.3800 | [0.3459, 0.4112] | 0.4226 | 0.9003 | 0.2000 |
| RPE1 | adaptive | 0.3677 | [0.3542, 0.3793] | 0.4045 | 0.8980 | 0.2383 |
| RPE1 | random | 0.3512 | [0.3392, 0.3631] | 0.4045 | 0.8980 | 0.2383 |
| RPE1 | linear | 0.3612 | [0.3483, 0.3730] | 0.4045 | 0.8980 | 0.2383 |

### Adaptive vs baselines (paired across seeds)

| Cell line | Comparison | Delta ALC-AUC | 95% CI | Strictly greater | Per-seed deltas |
|---|---|---|---|---|---|
| K562 | adaptive vs random | 0.0136 | [0.0032, 0.0245] | yes | 0.00363502;-0.00200343;-0.000532402;0.0315482;0.028236;0.020428 |
| K562 | adaptive vs linear | 0.0120 | [0.0049, 0.0195] | yes | 0.00857512;0.0139037;-0.00369402;0.0117724;0.0146326;0.0266865 |
| K562 | random vs linear | -0.0016 | [-0.0113, 0.0081] | no | 0.00494009;0.0159072;-0.00316161;-0.0197758;-0.0136035;0.00625853 |
| RPE1 | adaptive vs random | 0.0164 | [0.0101, 0.0230] | yes | 0.0310058;0.00791128;0.01476;0.0205417;0.0183795;0.00586378 |
| RPE1 | adaptive vs linear | 0.0064 | [0.0028, 0.0109] | yes | 0.0064195;-7.80221e-05;0.00481936;0.0165532;0.00649515;0.00421662 |
| RPE1 | random vs linear | -0.0100 | [-0.0166, -0.0046] | no | -0.0245863;-0.0079893;-0.00994068;-0.00398851;-0.0118844;-0.00164717 |

### Round-by-round adaptive minus Uniform Random (Pearson@top100, mean over seeds)

> Round 10 is tied by construction: after 10 rounds every candidate has been acquired (24 init + 10 x 20), so all three policies are fit on the same complete observed set. The acquisition-phase rounds are 1-9; ALC-AUC averages rounds 1-10.

**K562**

| Round | Adaptive - Random | 95% CI | Adaptive ahead |
|---|---|---|---|
| 0 | 0.0000 | [0.0000, 0.0000] | no |
| 1 | 0.0118 | [-0.0026, 0.0254] | yes |
| 2 | 0.0275 | [0.0092, 0.0456] | yes |
| 3 | 0.0277 | [0.0061, 0.0507] | yes |
| 4 | 0.0185 | [-0.0045, 0.0426] | yes |
| 5 | 0.0181 | [0.0037, 0.0337] | yes |
| 6 | 0.0099 | [-0.0015, 0.0215] | yes |
| 7 | 0.0106 | [0.0015, 0.0214] | yes |
| 8 | 0.0090 | [0.0022, 0.0195] | yes |
| 9 | 0.0023 | [-0.0033, 0.0077] | yes |
| 10 | 0.0000 | [0.0000, 0.0000] | no |

- Rounds where adaptive mean > random mean: **[1, 2, 3, 4, 5, 6, 7, 8, 9]** (round 0 is before any acquisition; rounds 1-10 are acquisition rounds)
- Stage-2 pass (ALC-AUC strictly > random and CI95 lower > 0): **True**; beats linear strictly: **True**

**RPE1**

| Round | Adaptive - Random | 95% CI | Adaptive ahead |
|---|---|---|---|
| 0 | 0.0000 | [0.0000, 0.0000] | no |
| 1 | 0.0097 | [-0.0050, 0.0258] | yes |
| 2 | 0.0295 | [0.0180, 0.0412] | yes |
| 3 | 0.0344 | [0.0167, 0.0480] | yes |
| 4 | 0.0347 | [0.0180, 0.0489] | yes |
| 5 | 0.0207 | [0.0120, 0.0287] | yes |
| 6 | 0.0142 | [0.0059, 0.0223] | yes |
| 7 | 0.0114 | [0.0038, 0.0197] | yes |
| 8 | 0.0063 | [-0.0009, 0.0130] | yes |
| 9 | 0.0032 | [-0.0036, 0.0095] | yes |
| 10 | 0.0000 | [0.0000, 0.0000] | no |

- Rounds where adaptive mean > random mean: **[1, 2, 3, 4, 5, 6, 7, 8, 9]** (round 0 is before any acquisition; rounds 1-10 are acquisition rounds)
- Stage-2 pass (ALC-AUC strictly > random and CI95 lower > 0): **True**; beats linear strictly: **True**

Files: `stage2/blind_oracle_*_seed2026_6seeds.json`, `stage2/learning_curves.csv`, `stage2/alc_auc_summary.csv`, `stage2/comparisons.csv`, `stage2/pairwise_round_delta.csv`, `stage2/verdicts.json`.

## 3. Uncertainty calibration — predicted uncertainty vs actual OOD error

Primary metric: Spearman(per-probe RMS posterior SD, per-probe RMSE) at final round (round 10) (pooled across probe perturbations and seeds at the final round).

| Cell line | Policy | n | Spearman | 95% CI | p | Pearson | Alt: vs top-100 error (Pearson) | Final coverage@90 | CI lower > 0 |
|---|---|---|---|---|---|---|---|---|---|
| K562 | adaptive | 192 | 0.2000 | [0.0492, 0.3292] | 0.00542 | 0.3664 | 0.2333 | 0.9003 [0.8982, 0.9023] | yes |
| K562 | random | 192 | 0.2000 | [0.0383, 0.3277] | 0.00542 | 0.3664 | 0.2333 | 0.9003 [0.8980, 0.9024] | yes |
| K562 | linear | 192 | 0.2000 | [0.0495, 0.3425] | 0.00542 | 0.3664 | 0.2333 | 0.9003 [0.8982, 0.9024] | yes |
| RPE1 | adaptive | 192 | 0.2383 | [0.0918, 0.3633] | 0.00087 | 0.1818 | 0.0245 | 0.8980 [0.8943, 0.9012] | yes |
| RPE1 | random | 192 | 0.2383 | [0.0935, 0.3794] | 0.00087 | 0.1818 | 0.0245 | 0.8980 [0.8942, 0.9011] | yes |
| RPE1 | linear | 192 | 0.2383 | [0.0950, 0.3722] | 0.00087 | 0.1818 | 0.0245 | 0.8980 [0.8946, 0.9010] | yes |

- **K562**: per-seed Spearman = 0.427786;0.0791789;0.145528;0.420821;-0.0960411;0.257331; Spearman CI [0.0492, 0.3292]. Positive but modest correlation — uncertainty is informative, not a perfect error predictor.
- **RPE1**: per-seed Spearman = 0.0956745;0.269062;0.204179;0.185117;0.184384;0.317082; Spearman CI [0.0918, 0.3633]. Positive but modest correlation — uncertainty is informative, not a perfect error predictor.

Files: `uncertainty/uncertainty_calibration.csv`, `uncertainty/uncertainty_by_round.csv`, `uncertainty/uncertainty_vs_error_points.csv`, `uncertainty/uncertainty_summary.json`.

## 4. Unseen data — fresh blind seeds and K562 <-> RPE1 swap (live stage test)

Fresh single-seed blind runs for both cell lines at seeds [777, 2027, 31415, 20261218] (each seed defines a new synthetic screen). Every run is reported below; single-seed runs are noisy and no cherry-picking is applied.

- Fresh runs: 8; full pass: 2; Stage-2 pass: 6; uncertainty pass: 3; adaptive strictly > random: 6; adaptive > random with 95% CI: 6

| Cell line | Blind seed | Adaptive ALC | Random ALC | Linear ALC | Adaptive-Random (CI) | Round wins | Unc Spearman | Stage2 | Unc | Pass |
|---|---|---|---|---|---|---|---|---|---|---|
| K562 | 777 | 0.3659 | 0.3681 | 0.3553 | -0.0023 [-0.0023, -0.0023] | 5;6;8;9 | 0.4699 | FAIL | PASS | FAIL |
| K562 | 2027 | 0.3793 | 0.3572 | 0.3687 | 0.0221 [0.0221, 0.0221] | 1;2;3;4;5;6;7;8;9 | 0.3057 | PASS | FAIL | FAIL |
| K562 | 31415 | 0.3803 | 0.3646 | 0.3552 | 0.0157 [0.0157, 0.0157] | 1;2;3;4;5;6;7;8 | 0.3655 | PASS | PASS | PASS |
| K562 | 20261218 | 0.3316 | 0.3212 | 0.3305 | 0.0104 [0.0104, 0.0104] | 1;2;3;4;5;6;7;8;9 | 0.2658 | PASS | FAIL | FAIL |
| RPE1 | 777 | 0.3647 | 0.3701 | 0.3780 | -0.0054 [-0.0054, -0.0054] | 2;3;8;9 | 0.2111 | FAIL | FAIL | FAIL |
| RPE1 | 2027 | 0.3683 | 0.3606 | 0.3506 | 0.0077 [0.0077, 0.0077] | 1;2;3;4;5;6;7;8;9 | 0.5059 | PASS | PASS | PASS |
| RPE1 | 31415 | 0.3543 | 0.3487 | 0.3524 | 0.0055 [0.0055, 0.0055] | 1;3;4;5;6;7;8;9 | 0.1514 | PASS | FAIL | FAIL |
| RPE1 | 20261218 | 0.3651 | 0.3601 | 0.3688 | 0.0050 [0.0050, 0.0050] | 1;3;4;5;6;7;8;9 | -0.1547 | PASS | FAIL | FAIL |

### Cell-line swap: K562 <-> RPE1 generate different screens for the same seed

| Blind seed | Generative seed K562/RPE1 | Network seed K562/RPE1 | Screens differ | K562 ALC | RPE1 ALC | K562 A-R | RPE1 A-R | K562 pass | RPE1 pass |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | 1517829713 / 568655402 | 1467853100 / 104072997 | yes | 0.3919 | 0.3677 | 0.0136 | 0.0164 | PASS | PASS |
| 777 | 533013705 / 150578244 | 1079138470 / 740687449 | yes | 0.3659 | 0.3647 | -0.0023 | -0.0054 | FAIL | FAIL |
| 2027 | 1870163513 / 312436729 | 474659180 / 612320518 | yes | 0.3793 | 0.3683 | 0.0221 | 0.0077 | FAIL | PASS |
| 31415 | 982651379 / 2094988305 | 770237945 / 1736648496 | yes | 0.3803 | 0.3543 | 0.0157 | 0.0055 | PASS | FAIL |
| 20261218 | 2072331367 / 2079793613 | 279346243 / 964133091 | yes | 0.3316 | 0.3651 | 0.0104 | 0.0050 | FAIL | FAIL |

All K562/RPE1 screens differ for the same seed: **True**. The official Stage-2 verdict for the expected outcome uses the pre-declared multi-seed `blind_seed=2026` (Section 2); the fresh single-seed table above demonstrates live swapping on unseen splits. API: `GET /api/v1/oracle/blind?cell_line=K562|RPE1&blind_seed=<int>&n_seeds=<int>`; UI: `LiveOraclePanel` in the web app lets you switch cell line and blind seed live and plots the 10-round curve vs Random and Linear.

Files: `unseen_oracle/unseen_blind_seeds.csv`, `unseen_oracle/cell_line_swap.csv`, `unseen_oracle/runs/<line>_seed<seed>.json`, `unseen_oracle/unseen_runs.json`.

## 5. Ablations — what drove performance

### Stage 1 ablations (same split, trained in memory; stored artifacts untouched)

| Variant | Description | Internal Pearson@top100 | cell-eval2 PDS L1 | DE overlap | MAE | Delta Pearson | Stage1 pass |
|---|---|---|---|---|---|---|---|
| production | Production headline: structural prior + residual ensemble (MSE + InfoNCE + sign) | 0.6827 | 0.6838 | 0.7478 | 0.1230 | 0.3959 | yes |
| no_residual_prior | No structural prior (direct pair MLP, same losses) | 0.5009 | 0.6996 | 0.6826 | 0.1299 | 0.2477 | no |
| no_contrastive | MSE + sign only (InfoNCE contrastive term removed) | 0.6854 | 0.7055 | 0.7587 | 0.1232 | 0.4006 | yes |
| no_sign | MSE + InfoNCE only (sign-agreement term removed) | 0.6843 | 0.6838 | 0.7370 | 0.1242 | 0.3907 | yes |
| only_mse | MSE only (both auxiliary terms removed) | 0.6930 | 0.7332 | 0.7261 | 0.1231 | 0.4079 | yes |

Production variant reproduces stored checkpoint hash `sha256:1fafc6db4939edbee11a7be4b2b3b6b3143076365bcb06b85af6947dd1bf8d49`: **True**.

### Stage 2 acquisition ablations (adaptive variants + baseline references)

| Cell line | Variant | Kind | Description | ALC-AUC | 95% CI | vs Random | 95% CI | vs Linear | Improved vs Random |
|---|---|---|---|---|---|---|---|---|---|
| K562 | adaptive_production | adaptive_variant | Effect-weighted transductive V-optimal (production) | 0.3919 | [0.3563, 0.4255] | 0.0136 | [0.0032, 0.0243] | 0.0120 | yes |
| K562 | adaptive_sigma2_only | adaptive_variant | V-optimal without probe-response effect weighting (sigma^2 only) | 0.3891 | [0.3524, 0.4244] | 0.0107 | [-0.0006, 0.0229] | 0.0091 | no |
| K562 | adaptive_alpha_1 | adaptive_variant | Effect-weighted V-optimal, ridge alpha=1.0 | 0.3839 | [0.3491, 0.4179] | 0.0055 | [-0.0050, 0.0170] | 0.0039 | no |
| K562 | adaptive_alpha_10 | adaptive_variant | Effect-weighted V-optimal, ridge alpha=10.0 | 0.4049 | [0.3708, 0.4376] | 0.0265 | [0.0159, 0.0369] | 0.0249 | yes |
| K562 | random_baseline | baseline | Uniform random acquisition (baseline) | 0.3784 | [0.3469, 0.4140] | 0.0000 | [0.0000, 0.0000] | -0.0016 | no |
| K562 | linear_baseline | baseline | Ridge-linear greedy expected effect (baseline) | 0.3800 | [0.3459, 0.4112] | 0.0016 | [-0.0076, 0.0105] | 0.0000 | no |
| RPE1 | adaptive_production | adaptive_variant | Effect-weighted transductive V-optimal (production) | 0.3677 | [0.3531, 0.3804] | 0.0164 | [0.0101, 0.0233] | 0.0064 | yes |
| RPE1 | adaptive_sigma2_only | adaptive_variant | V-optimal without probe-response effect weighting (sigma^2 only) | 0.3685 | [0.3531, 0.3834] | 0.0172 | [0.0108, 0.0237] | 0.0072 | yes |
| RPE1 | adaptive_alpha_1 | adaptive_variant | Effect-weighted V-optimal, ridge alpha=1.0 | 0.3562 | [0.3426, 0.3684] | 0.0050 | [-0.0004, 0.0117] | -0.0050 | no |
| RPE1 | adaptive_alpha_10 | adaptive_variant | Effect-weighted V-optimal, ridge alpha=10.0 | 0.3831 | [0.3695, 0.3952] | 0.0319 | [0.0278, 0.0378] | 0.0219 | yes |
| RPE1 | random_baseline | baseline | Uniform random acquisition (baseline) | 0.3512 | [0.3392, 0.3631] | 0.0000 | [0.0000, 0.0000] | -0.0100 | no |
| RPE1 | linear_baseline | baseline | Ridge-linear greedy expected effect (baseline) | 0.3612 | [0.3483, 0.3730] | 0.0100 | [0.0045, 0.0169] | 0.0000 | yes |

Custom production adaptive loop matches official Stage-2 adaptive curve/ALC exactly: **{'K562': True, 'RPE1': True}**.

Files: `ablations/stage1_ablations.csv`, `ablations/stage1_ablation_comparisons.csv`, `ablations/stage1_ablations.json`, `ablations/stage2_ablations.csv`, `ablations/stage2_ablation_curves.csv`, `ablations/stage2_ablations.json`.

## 6. If we change a gene in the cell, what happens to every gene on the cell body?

For every perturbation (CRISPRi knockdown of `target_symbol`), the headline model predicts a standardized transcriptome shift over all 192 genes. Each gene is placed at its precomputed 3D gene-layout coordinate in the schematic cell body, giving **26,880** perturbation x gene rows and **140** per-perturbation CSV files.

**Labels and units:**
- `PREDICTED`: `predicted_activity` (deep-ensemble mean standardized delta), `predicted_sd_raw`, `predicted_sd_calibrated`, `ci90_low`, `ci90_high`, `predicted_direction`, `is_responder` (`|activity| >= 0.5`), `response_rank`, `uncertainty_rank`.
- `OBSERVED`: `observed_activity` / `observed_direction` from the measured pseudo-bulk delta, populated **only** for held-out perturbations (`split != 'train'`); blank for training perturbations and never mixed with predicted values.
- Units: Standardized delta: (perturbed pseudo-bulk log1p-normalized expression - control mean) / control SD (ddof=1). predicted_activity is the PREDICTED ensemble mean; observed_activity is the OBSERVED pseudo-bulk delta on held-out perturbations.
- Geometry: Schematic layout: gene positions encode similarity in the STRING gene-network two-dimensional layout projected into 3D, not true subcellular localization. Cell geometry (membrane, nucleus, organelles) is schematic and not to scale. `inner_shell / mid_shell / outer_shell` are equal radial thirds of the schematic shell, not nucleus/cytoplasm/membrane localization.

### Files

| File | Contents |
|---|---|
| `gene_activity/gene_activity_all.parquet` / `.csv` | Combined table (26,880 rows) with coordinates and PREDICTED/OBSERVED activity |
| `gene_activity/per_perturbation/<perturbation_id>.csv` | One file per knockdown (140 files), sorted by predicted activity magnitude |
| `gene_activity/perturbation_index.csv` | Per-knockdown summary: target activity + 90% CI, effect norm, responders, top up/down genes, most uncertain gene, held-out scores |
| `gene_activity/top_activity_by_perturbation.csv` | Top-10 up and top-10 down genes per knockdown |
| `gene_activity/gene_body_hotspots.csv` | Per-gene hotspots across all knockdowns with coordinates and cluster |
| `gene_activity/region_summary.csv` | Activity/uncertainty aggregated by schematic shell |
| `gene_activity/heldout_validation.csv` | PREDICTED vs OBSERVED per held-out test perturbation (23 rows) |
| `gene_activity/summary.json`, `gene_activity/README.md` | Provenance, column dictionary, validation summary, top hotspots |

### Held-out validation of the exported table (test split, 23 unseen perturbations)

| Metric | Exported table | Stored metrics.json | Match |
|---|---|---|---|
| Pearson@top100 | 0.6827 | 0.6827 | yes |
| Direction concordance@top100 | 0.7496 | 0.7496 | yes |
| Calibrated coverage@90 | 0.8976 | 0.8976 | yes |
| MAE (all genes) | 0.1727 | n/a |  |
| RMSE (all genes) | 0.2183 | n/a |  |

### Example knockdowns (held-out test split, strongest predicted effect norm)

| Perturbation | Target knocked down | Target PREDICTED activity | 90% CI | Effect norm | Predicted responders | Top up gene | Top down gene | Most uncertain gene | OBSERVED Pearson@top100 |
|---|---|---|---|---|---|---|---|---|---|
| PERT_GENE075 | GENE075 | -2.1932 | -2.8068 to -1.5795 | 2.9229 | 2 | GENE039 (0.524) | GENE075 (-2.193) | GENE092 | 0.7031 |
| PERT_GENE132 | GENE132 | -2.1224 | -2.8739 to -1.3708 | 2.8105 | 2 | GENE149 (0.531) | GENE132 (-2.122) | GENE116 | 0.8071 |
| PERT_GENE002 | GENE002 | -2.0310 | -3.0059 to -1.0560 | 2.7383 | 1 | GENE190 (0.322) | GENE002 (-2.031) | GENE002 | 0.7611 |
| PERT_GENE100 | GENE100 | -2.1273 | -2.8622 to -1.3924 | 2.7212 | 1 | GENE022 (0.366) | GENE100 (-2.127) | GENE022 | 0.7360 |
| PERT_GENE041 | GENE041 | -1.9849 | -3.0437 to -0.9262 | 2.6820 | 1 | GENE093 (0.403) | GENE041 (-1.985) | GENE041 | 0.7440 |

### Top predicted gene-body hotspots (averaged across all knockdowns)

| Rank | Gene | Mean abs activity | Max abs activity | Knockdown with max | Mean unc SD | Responder fraction | (x, y, z) | Schematic region | Cluster |
|---|---|---|---|---|---|---|---|---|---|
| 1 | GENE096 | 0.3447 | 0.4179 | GENE002 | 0.2171 | 0.0000 | (-0.21, 0.06, 0.12) | inner_shell | 7 |
| 2 | GENE079 | 0.3075 | 1.1176 | GENE079 | 0.2233 | 0.0286 | (-0.20, 0.14, -0.01) | inner_shell | 55 |
| 3 | GENE177 | 0.2960 | 0.3572 | GENE138 | 0.2115 | 0.0000 | (0.33, -0.26, -0.42) | outer_shell | 33 |
| 4 | GENE149 | 0.2915 | 1.5097 | GENE149 | 0.2258 | 0.0214 | (0.35, 0.11, 0.14) | inner_shell | 2 |
| 5 | GENE182 | 0.2491 | 1.8970 | GENE182 | 0.2305 | 0.0071 | (0.16, -0.26, 0.10) | inner_shell | 58 |
| 6 | GENE142 | 0.2378 | 0.3777 | GENE059 | 0.2180 | 0.0000 | (-0.01, 0.39, 0.09) | inner_shell | 59 |
| 7 | GENE080 | 0.2372 | 2.0493 | GENE080 | 0.2201 | 0.0071 | (0.54, -0.20, -0.11) | outer_shell | 17 |
| 8 | GENE106 | 0.2336 | 1.8424 | GENE106 | 0.2196 | 0.0071 | (0.12, 0.42, -0.18) | mid_shell | 56 |
| 9 | GENE047 | 0.2296 | 0.3230 | GENE132 | 0.2211 | 0.0000 | (0.22, -0.15, -0.16) | inner_shell | 12 |
| 10 | GENE122 | 0.2240 | 0.5360 | GENE182 | 0.2430 | 0.0214 | (0.05, -0.13, 0.20) | inner_shell | 28 |

## 7. Correctness / honesty audit

**37/37 checks passed** — failed checks: none.

| Category | Passed | Total | Verdict |
|---|---|---|---|
| stage1 | 8 | 8 | PASS |
| stage2 | 5 | 5 | PASS |
| uncertainty | 4 | 4 | PASS |
| leakage | 6 | 6 | PASS |
| reproducibility | 3 | 3 | PASS |
| artifacts | 3 | 3 | PASS |
| gene_activity | 5 | 5 | PASS |
| unseen_oracle | 1 | 1 | PASS |
| honesty | 2 | 2 | PASS |

Full audit table with evidence: `correctness_check/correctness_check.md` / `.json` / `audit_checks.csv`.

Caveats (also in `correctness_check.json`):
- Dataset is the deterministic synthetic fixture (fixture-crispr-pilot), not real Perturb-seq data.
- Blind oracle K562/RPE1 screens are parameterized synthetic screens, not real cell-line measurements.
- Single-seed blind-oracle runs are noisy; official verdict uses pre-declared multi-seed blind_seed=2026 (n_seeds=6 replicates +7919*k).
- Uncertainty-error correlation is positive but modest (Spearman ~0.2); coverage is calibrated on the calibration split and verified on held-out test.
- Gene positions are schematic network-layout coordinates, not subcellular localization.

## 8. Reproduce

```powershell
cd C:\Users\CCC\Desktop\project\VirtualCell3D
$env:PYTHONPATH = 'services/ml'
$env:PYTHONIOENCODING = 'utf-8'
.venv\Scripts\python.exe -m virtualcell_ml.cli pipeline          # deterministic dataset/model/eval artifacts
.venv\Scripts\python.exe -m virtualcell_ml.cli outputs           # rebuild this outputs/ folder
.venv\Scripts\pytest services/ml/tests -q                         # ML regression tests (incl. fresh-retrain hash check)
```

Live oracle API (switch cell line or blind seed on stage):

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/oracle/blind?cell_line=RPE1&blind_seed=2027&n_seeds=1'
```

## 9. Honest limitations

- The perturbation dataset is the deterministic synthetic fixture `fixture-crispr-pilot` (192 genes, 140 perturbations, 23 held-out test perturbations), not real Perturb-seq data.
- The K562/RPE1 Stage-2 screens are parameterized synthetic screens; results test the method/protocol, not biology.
- The uncertainty-error correlation is positive and CI-supported but modest (~0.2); coverage@90 is calibrated on the calibration split.
- The raw ensemble SD undercovers without conformal scaling (scale ~6.76); both raw and calibrated coverage are reported everywhere.
- Single-seed fresh blind runs are noisy; the fresh-seed table above reports every run. The official Stage-2 verdict uses the pre-declared multi-seed split.
- Gene positions are schematic network-layout coordinates, not subcellular localization.


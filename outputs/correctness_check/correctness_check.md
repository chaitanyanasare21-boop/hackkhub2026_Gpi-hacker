# Correctness check

Generated: 2026-12-18T17:16:53+00:00

**37/37 checks passed**

| Check | Category | Result | Evidence |
|---|---|---|---|
| `stage1_pds_beats_mean` | stage1 | PASS | {"baseline_mean_pds_l1": 0.5335968379446641, "ci": [0.0691699604743083, 0.23325098814229245], "delta": 0.15019762845849802, "headline_pds_l1": 0.683794466403162, "improved_with_95ci": true} |
| `stage1_pds_beats_ridge` | stage1 | PASS | {"baseline_ridge_pds_l1": 0.5909090909090908, "ci": [0.017786561264822122, 0.1758893280632411], "delta": 0.09288537549407117, "headline_pds_l1": 0.683794466403162, "improved_with_95ci": true} |
| `stage1_des_beats_mean` | stage1 | PASS | {"baseline_mean_overlap": 0.0, "ci": [0.6042934782608697, 0.8804347826086957], "delta": 0.7478260869565218, "headline_overlap": 0.7478260869565218} |
| `stage1_des_beats_ridge` | stage1 | PASS | {"baseline_ridge_overlap": 0.0, "ci": [0.6042934782608697, 0.8804347826086957], "delta": 0.7478260869565218, "headline_overlap": 0.7478260869565218} |
| `stage1_mae_beats_mean` | stage1 | PASS | {"baseline_mean_expr_mae": 0.12888901735225836, "ci": [-0.008270239361178147, -0.0037635656483927193], "delta": -0.005887714808349663, "headline_expr_mae": 0.12300130254390869} |
| `stage1_mae_beats_ridge` | stage1 | PASS | {"baseline_ridge_expr_mae": 0.12911628812383355, "ci": [-0.008619822495495205, -0.003882834659519593], "delta": -0.006114985579924867, "headline_expr_mae": 0.12300130254390869} |
| `stage1_internal_beats_baselines` | stage1 | PASS | {"baseline_knn": 0.3392290500968143, "baseline_mean": 0.4798057143283358, "baseline_ridge": 0.4459296356640904, "beats_baselines": true, "delta_vs_mean_ci": [0.16392419600351682, 0.24104005702065953], "delta_vs_ridge_... |
| `stage1_verdict_pass` | stage1 | PASS | {"des_beats_mean": true, "des_beats_ridge": true, "mae_beats_mean": true, "mae_beats_ridge": true, "pds_beats_ridge": true, "pds_strictly_beats_mean": true} |
| `stage2_k562_alc_beats_random` | stage2 | PASS | {"adaptive_alc": 0.39194954950833555, "adaptive_minus_linear": 0.01197939561072602, "adaptive_minus_random": 0.013551909838624754, "blind_seed": 2026, "ci": [0.0031652267569617365, 0.024545358934438016], "linear_alc":... |
| `stage2_k562_beats_linear` | stage2 | PASS | {"ci": [0.004871114180706422, 0.019528504525719626], "delta": 0.01197939561072602, "strictly_greater": true} |
| `uncertainty_k562_tracks_ood_error` | uncertainty | PASS | {"alt_top100_error_pearson": 0.23334320639185396, "coverage_90_final": 0.9002640335648148, "n_points": 192, "pearson": 0.3663825212171171, "per_seed_spearman": "0.427786;0.0791789;0.145528;0.420821;-0.0960411;0.257331... |
| `uncertainty_k562_coverage_calibrated` | uncertainty | PASS | {"coverage_90_final": 0.9002640335648148, "nominal": 0.9} |
| `stage2_rpe1_alc_beats_random` | stage2 | PASS | {"adaptive_alc": 0.3676533551420624, "adaptive_minus_linear": 0.006404299400328273, "adaptive_minus_random": 0.016410347894320953, "blind_seed": 2026, "ci": [0.010114948072207206, 0.022967051059708282], "linear_alc": ... |
| `stage2_rpe1_beats_linear` | stage2 | PASS | {"ci": [0.0028162011054348826, 0.010852820104881044], "delta": 0.006404299400328273, "strictly_greater": true} |
| `uncertainty_rpe1_tracks_ood_error` | uncertainty | PASS | {"alt_top100_error_pearson": 0.024455829248979738, "coverage_90_final": 0.8980215567129629, "n_points": 192, "pearson": 0.18177351813991455, "per_seed_spearman": "0.0956745;0.269062;0.204179;0.185117;0.184384;0.317082... |
| `uncertainty_rpe1_coverage_calibrated` | uncertainty | PASS | {"coverage_90_final": 0.8980215567129629, "nominal": 0.9} |
| `stage2_both_lines_pass` | stage2 | PASS | {"K562": {"adaptive_alc": 0.39194954950833555, "adaptive_minus_linear": 0.01197939561072602, "adaptive_minus_linear_ci": [0.004871114180706422, 0.019528504525719626], "adaptive_minus_random": 0.013551909838624754, "ad... |
| `leakage_split_partition` | leakage | PASS | {"meta_splits": {"calib": 8, "test": 23, "train": 93, "val": 16}, "split_counts": {"calib": 8, "test": 23, "train": 93, "val": 16}, "split_unit": "perturbation"} |
| `leakage_training_boundary` | leakage | PASS | {"calib_equals_split_calib": true, "n_calib_ids": 8, "n_test_ids": 23, "n_train_ids": 93, "train_equals_split_train": true} |
| `leakage_metrics_test_only` | leakage | PASS | {"n_heldout_per_model": {"baseline_knn": 23, "baseline_mean": 23, "baseline_ridge": 23, "ensemble-v1": 23}, "n_test": 23} |
| `leakage_cell_eval2_test_only` | leakage | PASS | {"common_seed": 20261218, "eval_ids_match_test": true, "n_eval_perturbations": 23, "split": "test"} |
| `leakage_oracle_protocol` | leakage | PASS | {"K562": {"checks": {"budget_fits_pool": true, "policy_batches_full": true, "policy_budget_exhausts_pool": true, "policy_no_duplicates": true, "policy_picks_from_candidates": true, "policy_probe_never_selected": true,... |
| `leakage_selection_api_no_labels` | leakage | PASS | {"forbidden_tokens": ["delta", "label", "obs", "target", "y"], "signatures": {"_select_adaptive": ["surrogate", "X_aug", "cand_idx", "probe_idx", "k", "probe_pred_mean"], "_select_linear": ["surrogate", "X_aug", "cand... |
| `reproducible_oracle_deterministic` | reproducibility | PASS | {"curves_sha256_16": "045eac7346ce92bd", "different_blind_seed_changes_screen": true, "identical_rerun": true, "seed_7_generative_seed": 1463991690, "seed_8_generative_seed": 96389889, "small_spec": {"batch_size": 4, ... |
| `reproducible_retrain_checkpoint_hash` | reproducibility | PASS | {"fresh_retrain_checkpoint_hash": "sha256:1fafc6db4939edbee11a7be4b2b3b6b3143076365bcb06b85af6947dd1bf8d49", "stored_checkpoint_hash": "sha256:1fafc6db4939edbee11a7be4b2b3b6b3143076365bcb06b85af6947dd1bf8d49"} |
| `reproducible_stage2_ablation_equals_official` | reproducibility | PASS | {"K562": true, "RPE1": true} |
| `artifacts_checkpoint_hash_consistent` | artifacts | PASS | {"manifest_hash": "sha256:1fafc6db4939edbee11a7be4b2b3b6b3143076365bcb06b85af6947dd1bf8d49", "metrics_json_hash": "sha256:1fafc6db4939edbee11a7be4b2b3b6b3143076365bcb06b85af6947dd1bf8d49", "model_json_hash": "sha256:1... |
| `artifacts_predictions_alignment` | artifacts | PASS | {"calibrated_sd_rule_ok": true, "calibration_scale": 6.7607100936671465, "expected_rows": 107520, "n_models": 4, "n_rows": 107520} |
| `artifacts_layout_consistent` | artifacts | PASS | {"disclaimer_present": true, "etag": "vcell-layout-ed951a35190edfa3", "gene_index_hash": "d918faecdb8a308e", "layout_json_etag": "vcell-layout-ed951a35190edfa3", "manifest_layout_etag": "vcell-layout-ed951a35190edfa3"... |
| `gene_activity_counts_and_files` | gene_activity | PASS | {"expected_rows": 26880, "n_genes": 192, "n_per_perturbation_files": 140, "n_perturbations": 140, "n_rows": 26880} |
| `gene_activity_matches_model_predictions` | gene_activity | PASS | {"max_abs_diff_predicted_activity": 0.0, "max_abs_diff_sd_calibrated": 0.0} |
| `gene_activity_observed_only_heldout` | gene_activity | PASS | {"heldout_observed_all_finite": true, "max_abs_diff_vs_dataset_delta": 0.0, "n_held_out_perturbations": 47, "train_observed_all_nan": true} |
| `gene_activity_coordinates_valid` | gene_activity | PASS | {"coordinates_finite": true, "max_abs_coord_diff": 0.0} |
| `gene_activity_heldout_validation_matches_stored` | gene_activity | PASS | {"coverage_90": 0.8976449275362318, "direction_concordance": 0.7495652173913044, "n_test_perturbations": 23, "pearson_top100": 0.6826675107550149, "stored_pearson_top100": 0.6826675111296341} |
| `unseen_oracle_fresh_seeds_recorded` | unseen_oracle | PASS | {"cell_line_swap_all_screens_differ": true, "fresh_pass_count": 2, "fresh_single_seed_runs": 8, "fresh_stage2_pass_count": 6, "fresh_uncertainty_pass_count": 3, "unseen_seeds": [777, 2027, 31415, 20261218]} |
| `honesty_labels_and_disclaimers` | honesty | PASS | {"dataset_is_fixture": true, "gene_activity_labels": {"observed": "OBSERVED", "predicted": "PREDICTED"}, "layout_disclaimer": "Schematic layout: gene positions encode similarity in the STRING gene-network two-dimensio... |
| `honesty_baselines_reported` | honesty | PASS | {"stage1_baselines": ["baseline_knn", "baseline_mean", "baseline_ridge"], "stage2_baselines": ["random", "linear"]} |

## Caveats

- Dataset is the deterministic synthetic fixture (fixture-crispr-pilot), not real Perturb-seq data.
- Blind oracle K562/RPE1 screens are parameterized synthetic screens, not real cell-line measurements.
- Single-seed blind-oracle runs are noisy; official verdict uses pre-declared multi-seed blind_seed=2026 (n_seeds=6 replicates +7919*k).
- Uncertainty-error correlation is positive but modest (Spearman ~0.2); coverage is calibrated on the calibration split and verified on held-out test.
- Gene positions are schematic network-layout coordinates, not subcellular localization.

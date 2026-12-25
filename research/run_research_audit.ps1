param(
    [switch]$RunDense,
    [switch]$RunAppTests
)

$ErrorActionPreference = 'Stop'

# Fail fast before launching any long-running benchmark if an official model
# preprocessing dependency is unavailable.
python research/check_official_model_dependencies.py

if ($RunDense) {
    python research/score_dense_benchmark.py --data research-data --run all
}

python research/score_fair_local_blend.py
python research/score_endpoint_yaw_ordered.py
python research/score_endpoint_symmetry_head.py
python research/score_joint_endpoint_bundle.py
python research/score_endpoint_real_holdout.py
python research/score_endpoint_pairwise_head.py
python research/score_endpoint_pairwise_cohort_holdout.py
python research/score_endpoint_external_lambda_sweep.py
python research/score_learned_multiview_correction.py
python research/score_ratio_aware_endpoint_ablation.py
python research/score_endpoint_crop_cues.py
python research/export_ratio_aware_endpoint_mlp.py
python research/score_realdenseface_to_panshot.py
python research/score_pooled_scan_ratio_transfer.py
python research/score_dense_sparse_fusion.py
python research/score_nonlinear_shape_correction.py
python research/score_multiface_fixed_frame.py --dataset multiface-holdout
python research/score_realdenseface_unsupervised_alignment.py
python research/score_realdenseface_uncertainty_shrinkage.py
python research/score_realdenseface_correction_selective.py
python research/score_realdenseface_adaptation_models.py
python research/plot_realdenseface_adaptation_models.py
python research/test_hierarchical_endpoint_adaptation.py
python research/statistical_benchmark_report.py
python research/build_experiment_summary.py
python research/build_final_comparison_table.py
python research/plot_final_comparison.py
python research/plot_runtime_comparison.py
python research/build_reproducibility_manifest.py

python research/test_materialize_facescape_inputs.py
python research/test_facescape_benchmark.py
python research/test_ratio_geometry.py
python research/test_ratio_view_reliability.py
python research/test_dense_benchmark.py
python research/test_endpoint_symmetry_head.py
python research/test_joint_endpoint_bundle.py
python research/test_fair_local_blend.py
python research/test_statistical_benchmark_report.py
python research/test_endpoint_real_holdout.py
python research/test_endpoint_pairwise_head.py
python research/test_endpoint_crop_cues.py
if (Test-Path research-data/ratio-aware-endpoint-mlp-checkpoint.json) {
    npx vitest run src/research/ratioAwareEndpointMlp.run.test.ts
}
python research/test_endpoint_pairwise_cohort_holdout.py
python research/test_endpoint_external_lambda_sweep.py
python research/test_counterfactual_utility_predictability.py
python research/test_dinov2_eye_utility.py
python research/test_pairwise_eye_utility.py
python research/test_visibility_utility_predictability.py
python research/test_regional_visibility_mesh_blend.py
python research/test_detector_regional_blend_multiface.py
python research/test_uncertainty_aware_visibility_blend.py
python research/plot_visibility_transfer_comparison.py
python research/test_ood_gated_visibility_blend.py
python research/test_ratio_aware_counterfactual_selector.py
python research/test_calibrated_visibility_blend.py
python research/test_detector_visibility_utility.py
python research/test_build_final_comparison_table.py
python research/test_prepare_h3ds_benchmark.py
python research/test_prepare_nersemble_benchmark.py
python research/test_prepare_uea_benchmark.py
python research/test_prepare_now_validation.py
python research/test_check_official_model_dependencies.py
python research/test_verify_research_deliverables.py
python -m compileall -q research

if ($RunAppTests) {
    npm run typecheck
    npm run build
    npm test -- --run
}

Write-Output 'Research audit completed.'

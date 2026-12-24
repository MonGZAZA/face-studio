"""Build a machine-readable provenance manifest for the final benchmark."""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_value(root, *args):
    try:
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main(root=Path("research-data")):
    data = Path(root)
    repo = data.parent
    uv_inputs = json.loads((data / "dense-benchmark/uvfacefusion/all/inputs.json").read_text())
    vgg_inputs = json.loads((data / "dense-benchmark/vggtface/all/inputs.json").read_text())
    uv_coverage = json.loads((data / "dense-benchmark/uvfacefusion/all/coverage.json").read_text())
    vgg_coverage = json.loads((data / "dense-benchmark/vggtface/all/coverage.json").read_text())
    dense_results = json.loads((data / "dense-benchmark/all/results.json").read_text())
    output_files = [
        "dense-benchmark/all/results.json",
        "dense-benchmark/all/matched-frames.json",
        "fair-local-blend.json",
        "endpoint-yaw-ordered-external.json",
        "endpoint-symmetry-head.json",
        "joint-endpoint-bundle.json",
        "dense-benchmark/statistical-report.json",
        "endpoint-real-holdout.json",
        "endpoint-pairwise-head.json",
        "endpoint-pairwise-cohort-holdout.json",
        "endpoint-external-lambda-sweep.json",
        "single-image/dense-sparse-fusion.json",
        "single-image/nonlinear-shape-correction.json",
        "single-image/benchmark.json",
        "endpoint-centered.json",
        "endpoint-log-blend.json",
        "original-learned-blend.json",
        "quality-conditioned-calibration.json",
        "multitask-component-adaptation.json",
        "spiga-cross-cohort-calibration.json",
        "multiface-fresh-v2/spiga-ratio-results.json",
        "multiface-expansion/spiga-ratio-results.json",
        "pixelface-public/ratio-results.json",
        "realdenseface-av256-comparison.json",
        "realdenseface-av256-validation-comparison.json",
        "realdenseface-av256-validation-comparison.png",
        "realdenseface-av256-endpoint-transfer.json",
        "realdenseface-av256-endpoint-loso.json",
        "realdenseface-av256-fewshot-adaptation.json",
        "realdenseface-av256-adaptation.png",
        "realdenseface-av256-unsupervised-alignment.json",
        "realdenseface-av256-uncertainty-shrinkage.json",
        "realdenseface-av256-selective-correction.json",
        "realdenseface-av256-adaptation-models.json",
        "realdenseface-av256-adaptation-models.png",
        "realdenseface-av256-train/input-manifest.json",
        "realdenseface-av256-train/reference-ratios.json",
        "RealDenseFace-Ava256/training-download-manifest.json",
        "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/inputs.json",
        "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/coverage.json",
        "realdenseface-243-train-model-selection.json",
        "realdenseface-243-train-model-selection-repeat-check.json",
        "realdenseface-243-comparison-summary.json",
        "pixel3dmm-prior-smoke.json",
        "pixel3dmm-uv-replay-verification.json",
        "pixel3dmm-uv-ast-correspondence.json",
        "realdenseface-anchor-corrected-uv-cues-predictions.json",
        "realdenseface-anchor-corrected-uv-cues-surface-score.json",
        "realdenseface-anchor-corrected-dense-shape-cues-predictions.json",
        "realdenseface-anchor-corrected-dense-shape-cues-surface-score.json",
        "3dmdlab-dense-shape-correction-transfer.json",
        "realdenseface-two-view-shape-inputs.json",
        "realdenseface-two-view-shape-targets.json",
        "realdenseface-two-view-dense-shape-correction-predictions.json",
        "realdenseface-two-view-scan-comparison.json",
        "3dmdlab-two-view-dense-shape-correction-transfer.json",
        "two-view-uvbase-component-ratio-hybrid.json",
        "two-view-uvbase-component-ratio-hybrid-sigma012.json",
        "realdenseface-two-view-anatomical-balanced-predictions.json",
        "3dmdlab-two-view-anatomical-balanced-transfer.json",
        "realdenseface-view-subset-scan-ablation.json",
        "realdenseface-view-subset-scan-ablation-scores.json",
        "realdenseface-median-dense-correction-predictions.json",
        "realdenseface-median-dense-correction-surface-score.json",
        "realdenseface-median-dense-correction-nasal-metric-comparison.json",
        "realdenseface-median-correction-correspondence-score.json",
        "realdenseface-dense-cue-multiobjective-sweep.json",
        "3dwf-face-crop-grid-scan1.json",
        "3dwf-auto-crop-registration-scan1.json",
        "3dwf-registration-start-selection-scan1.json",
        "3dwf-fpfh-global-registration-scan1.json",
        "realdenseface-multiobjective-uv-blend-ablation.json",
        "3dmdlab-realdenseface-multiobjective-transfer.json",
        "realdenseface-rank100-multiface-raw.json",
        "realdenseface-rank100-multiface-transfer-score.json",
        "realdenseface-shape-correction-multiface-predictions.json",
        "realdenseface-shape-correction-multiface-score.json",
        "uvfacefusion-native-mesh-correction-results.json",
        "uvfacefusion-local-alar-refinement-results.json",
        "realdenseface-mesh-measurement-ratio-study.json",
        "multiface-fixed-anchor-nasal-surface-score.json",
        "mixed-vs-rank100-multiface-mesh-transfer.json",
        "multiface-fixed-anchor-nasal-surface-score.json",
        "two-view-uvfacefusion-native-alar-3dmdlab-results.json",
        "david-base-realdenseface-normal-eval.json",
        "david-base-realdenseface-validation-normals.npz",
        "skullptor-normal-estimator/normal-guided-mesh-train-default.json",
        "skullptor-normal-estimator/normal-guided-mesh-train-light-regularization.json",
        "skullptor-normal-estimator/normal-guided-mesh-train-strong-regularization.json",
        "skullptor-normal-estimator/normal-guided-mesh-validation-corrected-init-fixed-metrics.json",
        "skullptor-normal-estimator/camera_normal_unet_report.json",
        "skullptor-normal-estimator/camera_normal_unet_validation_diagnostics.json",
        "../research/run_mixed_shape_correction_multiface.mjs",
        "../research/score_mixed_vs_rank100_multiface_mesh_transfer.py",
        "../research/score_multiface_fixed_anchor_nasal_surface.py",
        "../research/experiment_uvfacefusion_native_mesh_correction.py",
        "../research/experiment_two_view_uvfacefusion_native_alar_3dmdlab.py",
        "../docs/FACE_STUDIO_MESH_AND_RATIO_RESEARCH_PLAN.md",
        "realdenseface-rank100-multiface-meshes/multiface-holdout-0.ply",
        "realdenseface-rank100-multiface-meshes/multiface-holdout-2.ply",
        "realdenseface-rank100-multiface-meshes/multiface-expansion-3.ply",
        "realdenseface-rank100-multiface-meshes/multiface-expansion-4.ply",
        "realdenseface-rank100-multiface-meshes/multiface-fresh-v2-8.ply",
        "realdenseface-rank100-multiface-meshes/multiface-fresh-v2-9.ply",
        "../research/run_realdenseface_rank100_multiface_transfer.mjs",
        "../research/score_realdenseface_rank100_multiface_transfer.py",
        "realdenseface-two-view-dense-cue-rank-sweep.json",
        "dense-benchmark/3dmdlab-face-studio-surface-comparison.json",
        "realdenseface-anchor-corrected-dense-shape-cues-surface-score-rescored.json",
        "skullptor-realdenseface/manifest.json",
        "dense-benchmark/3dmdlab-face-studio-surface-comparison.json",
        "final-comparison-table.csv",
        "final-comparison-table.json",
        "experiment-summary.json",
        "final-comparison.png",
        "runtime-comparison.png",
        "../research-output/face-studio-research-v11.pptx",
        "../.codex-deck-build/face-studio-research-v11-validation.json",
        "../research-output/face-studio-research-v12.pptx",
        "../.codex-deck-build/face-studio-research-v12-validation.json",
        "../research-output/face-studio-research-v13.pptx",
        "../.codex-deck-build/face-studio-research-v13-validation.json",
        "../research-output/face-studio-research-v14.pptx",
        "../.codex-deck-build/face-studio-research-v14-validation.json",
        "../research-output/face-studio-research-v15.pptx",
        "../.codex-deck-build/face-studio-research-v15-validation.json",
        "../research-output/face-studio-research-v16.pptx",
        "../.codex-deck-build/face-studio-research-v16-validation.json",
        "../research-output/face-studio-research-v17.pptx",
        "../.codex-deck-build/face-studio-research-v17-validation.json",
        "../research-output/face-studio-research-v18.pptx",
        "../.codex-deck-build/face-studio-research-v18-validation.json",
        "../src/research/fivePhotoEndpointCorrection.ts",
        "../src/research/fivePhotoEndpointCorrection.run.test.ts",
        "../src/research/hierarchicalEndpointAdaptation.ts",
        "../src/research/hierarchicalEndpointAdaptation.run.test.ts",
        "../docs/DF_MVR_REPRODUCTION_STATUS.md",
        "../docs/GLVD_REPRODUCTION_STATUS.md",
        "../docs/EXTERNAL_DATA_ACCESS_CHECKLIST.md",
        "../docs/LITERATURE_SEARCH_LOG.md",
        "../docs/MODEL_SELECTION_AND_NEXT_DESIGN.md",
        "../research/audit_panshot_fold_median.py",
        "endpoint-panshot-subject-cv.json",
        "endpoint-panshot-fold-median-audit.json",
        "../docs/FRONTIER_RECONSTRUCTION_METHODS_AND_GAP.md",
        "../docs/REALDENSEFACE_TWO_VIEW_DENSE_SHAPE_EXPERIMENT.md",
        "../docs/TWO_VIEW_UVBASE_COMPONENT_RATIO_HYBRID.md",
        "../docs/FRONTIER_RECONSTRUCTION_METHODS_AND_GAP.md",
        "../research/experiment_two_view_uvbase_component_ratio_hybrid.py",
        "../research/prepare_realdenseface_two_view_protocol.py",
        "../research/run_realdenseface_two_view_fusion.mjs",
        "../research/prepare_realdenseface_two_view_shape_targets.py",
        "../research/score_realdenseface_two_view_dense_shape_correction.py",
        "../research/score_realdenseface_two_view_scan_comparison.py",
        "../research/transfer_realdenseface_two_view_correction_to_3dmdlab.py",
        "../research/run_realdenseface_view_subset_scan_ablation.mjs",
        "../research/score_realdenseface_view_subset_scan_ablation.py",
        "../research/experiment_realdenseface_subset_median_dense_correction.py",
        "../research/score_realdenseface_median_dense_correction_nasal_metrics.py",
        "../research/score_realdenseface_median_correction_correspondence.py",
        "../research/experiment_realdenseface_dense_cue_multiobjective_sweep.py",
        "../research/score_realdenseface_dense_surface_shape_cues.py",
        "../research/audit_3dwf_face_crop_grid.py",
        "../research/audit_3dwf_auto_crop_registration_scan1.py",
        "../research/audit_3dwf_registration_start_selection_scan1.py",
        "../research/audit_3dwf_fpfh_global_registration_scan1.py",
        "../docs/EXTERNAL_DATASET_AUDIT.md",
        "../docs/RESEARCH_NOSE_MESH_CORRECTION_RESULTS.md",
        "../research/experiment_realdenseface_multiobjective_uv_blend.py",
        "../research/transfer_realdenseface_multiobjective_to_3dmdlab.py",
        "../research/experiment_realdenseface_two_view_dense_cue_rank_sweep.py",
        "../research/score_3dmdlab_face_studio_surface.py",
        "../research/score_realdenseface_shape_correction_surface.py",
        "../research/prepare_skullptor_realdenseface.py",
        "../docs/FACE_STUDIO_MESH_AND_RATIO_RESEARCH_PLAN.md",
        "../docs/SKULLPTOR_REALDENSEFACE_RESEARCH.md",
        "../docs/realdenseface-243-model-comparison.svg",
        "../research/score_realdenseface_243_train.py",
        "../research/summarize_realdenseface_243_results.py",
        "../research/audit_realdenseface_split.py",
        "../research/verify_research_deliverables.py",
        "../research/prepare_uea_benchmark.py",
        "../research/test_prepare_uea_benchmark.py",
    ]
    output_files.extend(str(path.relative_to(data)).replace("\\", "/") for path in sorted(
        (data / "uvfacefusion-native-mesh-correction-meshes").glob("*.ply")))
    output_files.extend(str(path.relative_to(data)).replace("\\", "/") for path in sorted(
        (data / "mixed-multiface-corrected-meshes").rglob("*.ply")))
    mesh_root = data / "realdenseface-view-subset-scan-meshes"
    if mesh_root.is_dir():
        output_files.extend(str(path.relative_to(data)) for path in sorted(mesh_root.rglob("*.ply")))
    median_mesh_root = data / "realdenseface-median-dense-correction-meshes"
    if median_mesh_root.is_dir():
        output_files.extend(str(path.relative_to(data)) for path in sorted(median_mesh_root.rglob("*.ply")))
    multiobjective_mesh_root = data / "realdenseface-dense-cue-multiobjective-meshes"
    if multiobjective_mesh_root.is_dir():
        output_files.extend(str(path.relative_to(data)) for path in sorted(multiobjective_mesh_root.rglob("*.ply")))
    two_view_rank_mesh_root = data / "realdenseface-two-view-dense-cue-rank-sweep-meshes"
    if two_view_rank_mesh_root.is_dir():
        output_files.extend(str(path.relative_to(data)) for path in sorted(two_view_rank_mesh_root.rglob("*.ply")))
    two_view_alar_mesh_root = data / "two-view-uvfacefusion-native-alar-3dmdlab-meshes"
    if two_view_alar_mesh_root.is_dir():
        output_files.extend(str(path.relative_to(data)) for path in sorted(two_view_alar_mesh_root.rglob("*.ply")))
    multiobjective_external_mesh_root = data / "3dmdlab-realdenseface-multiobjective-meshes"
    if multiobjective_external_mesh_root.is_dir():
        output_files.extend(str(path.relative_to(data)) for path in sorted(multiobjective_external_mesh_root.rglob("*.ply")))
    manifest = {
        "git": {
            "branch": git_value(repo, "branch", "--show-current"),
            "commit": git_value(repo, "rev-parse", "HEAD"),
            "worktree_status": git_value(repo, "status", "--short"),
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {name: package_version(name) for name in (
                "numpy", "scipy", "opencv-python", "onnxruntime", "matplotlib", "libigl", "pyarrow", "torch",
            )},
        },
        "frozen_inputs": {
            "baseline_manifest_sha256": uv_inputs["baseline_sha256"],
            "uvfacefusion_vggtface_same_manifest": uv_inputs["baseline_sha256"] == vgg_inputs["baseline_sha256"],
            "uvfacefusion_vggtface_same_images": uv_inputs["input_images"] == vgg_inputs["input_images"],
            "subject_count": len(uv_inputs["subjects"]),
            "photo_count": len(uv_inputs["input_images"]),
        },
        "coverage": {
            "uvfacefusion_completed": len(uv_coverage["completed"]),
            "uvfacefusion_missing": uv_coverage["missing"],
            "uvfacefusion_inference_errors": uv_coverage["inference_errors"],
            "vggtface_completed": len(vgg_coverage["completed"]),
            "vggtface_missing": vgg_coverage["missing"],
            "vggtface_inference_errors": vgg_coverage["inference_errors"],
        },
        "headline_metrics": {
            "uvfacefusion_ast_raw_mape_percent": dense_results["uvfacefusion"]["metrics"]["mape"],
            "vggtface_ast_raw_mape_percent": dense_results["vggtface"]["metrics"]["mape"],
        },
        "realdenseface_243_training": {
            "training_subjects": 243,
            "validation_subjects": 13,
            "pan_shot_subjects": 15,
            "uvfacefusion_completed": len(json.loads((data / "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/coverage.json").read_text())["completed"]),
            "skipped_training_subjects": len(json.loads((data / "realdenseface-243-train-model-selection.json").read_text())["training_skipped_subjects"]),
            "selected_mlp": json.loads((data / "realdenseface-243-train-model-selection.json").read_text())["mlp_selection"]["selected"],
            "validation_raw_mape_percent": json.loads((data / "realdenseface-243-train-model-selection.json").read_text())["validation"]["raw_uvfacefusion"]["mape_percent"],
            "validation_ridge_mape_percent": json.loads((data / "realdenseface-243-train-model-selection.json").read_text())["validation"]["ridge_endpoint_head"]["mape_percent"],
            "validation_mlp_mape_percent": json.loads((data / "realdenseface-243-train-model-selection.json").read_text())["validation"]["ratio_aware_mlp_5_seed_mean"]["mape_percent"],
            "pan_original_face_studio_mape_percent": json.loads((data / "realdenseface-243-train-model-selection.json").read_text())["pan_shot"]["original_face_studio"]["mape_percent"],
            "pan_mlp_mape_percent": json.loads((data / "realdenseface-243-train-model-selection.json").read_text())["pan_shot"]["ratio_aware_mlp_5_seed_mean"]["mape_percent"],
        },
        "sha256": {path: sha256(data / path) for path in output_files},
        "reproduction_commands": [
            "python research/score_dense_benchmark.py --data research-data --run all",
            "python research/score_fair_local_blend.py",
            "python research/score_endpoint_yaw_ordered.py",
            "python research/score_endpoint_symmetry_head.py",
            "python research/score_learned_multiview_correction.py",
            "python research/score_ratio_aware_endpoint_ablation.py",
            "python research/score_dense_sparse_fusion.py",
            "python research/score_nonlinear_shape_correction.py",
            "python research/score_endpoint_centered.py",
            "python research/score_endpoint_log_blend.py",
            "python research/score_original_learned_blend.py",
            "python research/score_quality_conditioned_calibration.py",
            "python research/score_multitask_component_adaptation.py",
            "python research/score_spiga_ratio.py --dataset multiface-fresh-v2",
            "python research/score_spiga_ratio.py --dataset multiface-expansion",
            "python research/score_spiga_cross_cohort.py",
            "python research/score_pixelface_sample.py",
            "python research/prepare_realdenseface_av256_sample.py --yaw-offsets -40 -20 0 30 50",
            "node research/render-ratio-data.mjs <Chrome> --capture-set research-data/realdenseface-av256-sample --exact-frames",
            "python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/realdenseface-av256-sample",
            "python research/run_dense_benchmark.py vggtface --capture-set research-data/realdenseface-av256-sample",
            "python research/score_realdenseface_av256_sample.py",
            "python research/prepare_realdenseface_av256_validation.py",
            "python research/score_realdenseface_av256_validation.py",
            "python research/plot_realdenseface_av256_validation.py",
            "python research/score_realdenseface_endpoint_transfer.py",
            "python research/score_realdenseface_endpoint_loso.py",
            "python research/score_realdenseface_fewshot_adaptation.py",
            "python research/score_realdenseface_unsupervised_alignment.py",
            "python research/score_realdenseface_uncertainty_shrinkage.py",
            "python research/score_realdenseface_correction_selective.py",
            "python research/audit_realdenseface_split.py",
            "python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/realdenseface-av256-train --batch-size 8",
            "python research/score_realdenseface_243_train.py",
            "python research/audit_panshot_fold_median.py",
            "python research/summarize_realdenseface_243_results.py",
            "python research/score_realdenseface_adaptation_models.py",
            "python research/plot_realdenseface_adaptation_models.py",
            "python research/test_hierarchical_endpoint_adaptation.py",
            "python research/plot_realdenseface_adaptation.py",
            "python research/score_joint_endpoint_bundle.py",
            "python research/test_statistical_benchmark_report.py",
            "python research/statistical_benchmark_report.py",
            "python research/test_endpoint_real_holdout.py",
            "python research/score_endpoint_real_holdout.py",
            "python research/test_endpoint_pairwise_head.py",
            "python research/score_endpoint_pairwise_head.py",
            "python research/test_endpoint_pairwise_cohort_holdout.py",
            "python research/score_endpoint_pairwise_cohort_holdout.py",
            "python research/test_endpoint_external_lambda_sweep.py",
            "python research/score_endpoint_external_lambda_sweep.py",
            "python research/test_build_final_comparison_table.py",
            "python research/build_final_comparison_table.py",
            "python research/plot_runtime_comparison.py",
            "powershell -ExecutionPolicy Bypass -File research/run_research_audit.ps1",
            "python research/build_experiment_summary.py",
            "python research/plot_final_comparison.py",
            "python research/test_prepare_now_validation.py",
            "python research/prepare_now_validation.py --dataset <registered-NoW-dataset>",
            "python research/test_prepare_h3ds_benchmark.py",
            "python research/prepare_h3ds_benchmark.py --root <approved-H3DS-v2-root>",
            "python research/run_realdenseface_prior_smoke.py --image <face-image>",
            "python research/score_realdenseface_endpoint.py",
            "python research/score_realdenseface_multiface.py",
            "python research/run_pixel3dmm_prior_smoke.py",
            "python research/verify_pixel3dmm_uv_replay.py",
            "python research/score_pixel3dmm_uv_ast_correspondence.py",
            "python research/score_realdenseface_anchor_corrected_uv_cues.py",
            "python research/score_realdenseface_shape_correction_surface.py research-data/realdenseface-anchor-corrected-uv-cues-predictions.json research-data/realdenseface-anchor-corrected-uv-cues-surface-score.json",
            "python research/score_realdenseface_dense_surface_shape_cues.py",
            "node research/run_realdenseface_rank100_multiface_transfer.mjs",
            "python research/score_realdenseface_rank100_multiface_transfer.py",
            "python research/prepare_realdenseface_two_view_protocol.py",
            "node research/run_realdenseface_two_view_fusion.mjs",
            "python research/prepare_realdenseface_two_view_shape_targets.py",
            "research-data/uvff-venv/Scripts/python.exe research/run_dense_benchmark.py uvfacefusion --data research-data --capture-set research-data/realdenseface-two-view-train --batch-size 2",
            "research-data/uvff-venv/Scripts/python.exe research/run_dense_benchmark.py uvfacefusion --data research-data --capture-set research-data/realdenseface-two-view-validation --batch-size 2",
            "python research/score_realdenseface_two_view_dense_shape_correction.py",
            "python research/experiment_realdenseface_two_view_anatomical_balanced.py",
            "python research/transfer_realdenseface_two_view_anatomical_balanced_3dmdlab.py",
            "node research/run_realdenseface_view_subset_scan_ablation.mjs",
            "python research/score_realdenseface_view_subset_scan_ablation.py",
            "python research/score_realdenseface_two_view_scan_comparison.py",
            "python research/transfer_realdenseface_two_view_correction_to_3dmdlab.py",
            "python research/experiment_two_view_uvbase_component_ratio_hybrid.py",
            "python research/score_realdenseface_shape_correction_surface.py research-data/realdenseface-anchor-corrected-dense-shape-cues-predictions.json research-data/realdenseface-anchor-corrected-dense-shape-cues-surface-score.json",
            "python research/transfer_dense_shape_correction_to_3dmdlab.py",
            "python research/score_3dmdlab_face_studio_surface.py",
            "python research/experiment_uvfacefusion_local_alar_endpoint_refinement.py",
            "research-data/dense-cuda-build-venv/Scripts/python.exe research/score_realdenseface_mesh_measurement_ratios.py",
            "research-data/dense-cuda-build-venv/Scripts/python.exe research/experiment_realdenseface_normal_guided_mesh_refinement.py --split train --silhouette-weight 0.15 --displacement-weight 0.08 --smoothness-weight 0.025",
            "research-data/dense-cuda-build-venv/Scripts/python.exe research/experiment_realdenseface_normal_guided_mesh_refinement.py --split train --silhouette-weight 0.15 --displacement-weight 0.04 --smoothness-weight 0.01",
            "research-data/dense-cuda-build-venv/Scripts/python.exe research/experiment_realdenseface_normal_guided_mesh_refinement.py --split train --silhouette-weight 0.15 --displacement-weight 0.16 --smoothness-weight 0.05",
            "research-data/dense-cuda-build-venv/Scripts/python.exe research/experiment_realdenseface_normal_guided_mesh_refinement.py --split validation --initial-mesh-correction --silhouette-weight 0.15 --displacement-weight 0.16 --smoothness-weight 0.05",
            "python research/evaluate_david_base_normals_realdenseface.py",
            "python research/score_multiface_fixed_frame.py --dataset multiface-holdout",
            "python research/score_multiface_fixed_frame.py --dataset multiface-holdout --model vggtface",
            "python research/fetch_hsrd_subset.py --members A01 A02 A03 A04 A05 --output research-data/hsrd100-subset-v4",
            "python research/check_hsrd_face_detection.py --input research-data/hsrd100-subset-v4 --output research-data/hsrd100-subset-v4/detector.json",
            "python research/triangulate_hsrd_landmarks.py --use-short-side-focal --output research-data/hsrd100-subset-v4/triangulated-short-fixed.json",
            "python research/score_hsrd_silhouette.py --output research-data/hsrd100-subset-v5/silhouette-fixed.json",
            "python research/test_prepare_uea_benchmark.py",
            "python research/prepare_uea_benchmark.py --root <approved-UEA-root> --manifest <uea-subjects.csv> --output research-data/uea-five-view/manifest.json",
            "npx vitest run src/research/fivePhotoEndpointCorrection.run.test.ts",
            "npx vitest run src/research/hierarchicalEndpointAdaptation.run.test.ts",
        ],
    }
    output = data / "reproducibility-manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()

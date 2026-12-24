"""Verify the research deliverables against generated artifacts.

This is intentionally an artifact-presence/content check, not a claim that
unavailable gated benchmarks were completed. It validates that the executed
comparison, reports, plots, source modules, and explicit limitation records are
present and internally consistent.
"""

import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]


REQUIRED_FILES = (
    "docs/RESEARCH_PAPER_DRAFT.md",
    "docs/FACE_STUDIO_MESH_AND_RATIO_RESEARCH_PLAN.md",
    "docs/RESEARCH_COMPLETION_AUDIT.md",
    "docs/LITERATURE_SEARCH_LOG.md",
    "docs/LITERATURE_GAP.md",
    "docs/PAPER_READINESS.md",
    "docs/FINAL_HANDOFF.md",
    "docs/MODEL_SELECTION_AND_NEXT_DESIGN.md",
    "docs/REALDENSEFACE_SPATIAL_SHRINKAGE_ABLATION.md",
    "docs/REALDENSEFACE_VIEW_UNCERTAINTY_ABLATION.md",
    "docs/REALDENSEFACE_DENSE_UV_CONFIDENCE_ABLATION.md",
    "docs/REALDENSEFACE_CALIBRATED_UV_TRIANGULATION.md",
    "docs/REALDENSEFACE_NASAL_WEIGHT_REFINEMENT.md",
    "docs/REALDENSEFACE_SMOOTH_NASAL_BLEND.md",
    "docs/REALDENSEFACE_LEARNED_LOCAL_NASAL_RESIDUAL.md",
    "docs/REALDENSEFACE_ANCHOR_CORRECTED_SUPERVISION.md",
    "research/score_realdenseface_dense_uv_correction.py",
    "research/score_realdenseface_calibrated_uv_triangulation.py",
    "research/score_realdenseface_triangulation_conditioned_correction.py",
    "research/score_realdenseface_shape_correction_surface.py",
    "research/score_realdenseface_nasal_weight_refinement.py",
    "research/score_realdenseface_smooth_nasal_blend.py",
    "research/score_realdenseface_learned_local_nasal_residual.py",
    "research/audit_realdenseface_ratio_reference_transfer.py",
    "research/score_realdenseface_anchor_corrected_shape.py",
    "research/score_realdenseface_anchor_corrected_uv_cues.py",
    "research/score_realdenseface_dense_surface_shape_cues.py",
    "research/transfer_dense_shape_correction_to_3dmdlab.py",
    "research-data/realdenseface-dense-uv-correction-predictions.json",
    "research-data/realdenseface-dense-uv-correction-surface-score.json",
    "research-data/realdenseface-calibrated-uv-triangulation-predictions.json",
    "research-data/realdenseface-calibrated-uv-triangulation-surface-score.json",
    "research-data/realdenseface-triangulation-conditioned-correction-predictions.json",
    "research-data/realdenseface-triangulation-conditioned-correction-surface-score.json",
    "research-data/realdenseface-nasal-weight-refinement-predictions.json",
    "research-data/realdenseface-nasal-weight-refinement-surface-score.json",
    "research-data/realdenseface-smooth-nasal-blend-predictions.json",
    "research-data/realdenseface-smooth-nasal-blend-surface-score.json",
    "research-data/realdenseface-learned-local-nasal-residual-predictions.json",
    "research-data/realdenseface-learned-local-nasal-residual-surface-score.json",
    "research-data/realdenseface-ratio-reference-transfer-audit.json",
    "research-data/realdenseface-anchor-corrected-shape-predictions.json",
    "research-data/realdenseface-anchor-corrected-shape-surface-score.json",
    "research-data/realdenseface-anchor-corrected-uv-cues-predictions.json",
    "research-data/realdenseface-anchor-corrected-uv-cues-surface-score.json",
    "research-data/realdenseface-anchor-corrected-dense-shape-cues-predictions.json",
    "research-data/realdenseface-anchor-corrected-dense-shape-cues-surface-score.json",
    "research/prepare_realdenseface_two_view_protocol.py",
    "research/run_realdenseface_two_view_fusion.mjs",
    "research/prepare_realdenseface_two_view_shape_targets.py",
    "research/score_realdenseface_two_view_dense_shape_correction.py",
    "research/score_realdenseface_two_view_scan_comparison.py",
    "research/transfer_realdenseface_two_view_correction_to_3dmdlab.py",
    "research-data/realdenseface-two-view-shape-inputs.json",
    "research-data/realdenseface-two-view-shape-targets.json",
    "research-data/realdenseface-two-view-dense-shape-correction-predictions.json",
    "research-data/realdenseface-two-view-scan-comparison.json",
    "research-data/3dmdlab-two-view-dense-shape-correction-transfer.json",
    "docs/REALDENSEFACE_TWO_VIEW_DENSE_SHAPE_EXPERIMENT.md",
    "research/experiment_two_view_uvbase_component_ratio_hybrid.py",
    "research-data/two-view-uvbase-component-ratio-hybrid.json",
    "research-data/two-view-uvbase-component-ratio-hybrid-sigma012.json",
    "docs/TWO_VIEW_UVBASE_COMPONENT_RATIO_HYBRID.md",
    "research/run_realdenseface_view_uncertainty_correction.mjs",
    "research-data/realdenseface-view-uncertainty-predictions.json",
    "research-data/realdenseface-view-uncertainty-surface-score.json",
    "research-data/realdenseface-view-uncertainty-comparison.png",
    "research/run_realdenseface_spatial_shrinkage.mjs",
    "research-data/realdenseface-spatial-shrinkage-predictions.json",
    "research-data/realdenseface-spatial-shrinkage-surface-score.json",
    "research-data/realdenseface-spatial-shrinkage-comparison.png",
    "research/score_endpoint_mlp_loso.py",
    "research-data/endpoint-mlp-loso.json",
    "research/score_endpoint_mlp_external.py",
    "research-data/endpoint-mlp-pan-shot.json",
    "research/score_endpoint_shared_set_encoder.py",
    "research/score_endpoint_shared_set_encoder_external.py",
    "research-data/endpoint-shared-set-encoder-loso.json",
    "research-data/endpoint-shared-set-encoder-pan-shot.json",
    "research/score_endpoint_robust_geometry.py",
    "research-data/endpoint-robust-geometry.json",
    "research/score_endpoint_models_other_external.py",
    "research-data/endpoint-models-other-external.json",
    "research/score_endpoint_ratio_loss.py",
    "research/score_endpoint_ratio_loss_external.py",
    "research-data/endpoint-ratio-loss.json",
    "research-data/endpoint-ratio-loss-pan-shot.json",
    "research/score_realdenseface_mlp_loso.py",
    "research-data/realdenseface-ratio-mlp-loso.json",
    "research/score_realdenseface_huber_ratio.py",
    "research-data/realdenseface-huber-ratio.json",
    "research/score_realdenseface_blend_nested.py",
    "research-data/realdenseface-ridge-huber-blend.json",
    "research/score_endpoint_crop_cues.py",
    "research/test_endpoint_crop_cues.py",
    "research-data/endpoint-local-crop-cues.json",
    "research/export_ratio_aware_endpoint_mlp.py",
    "research-data/ratio-aware-endpoint-mlp-checkpoint.json",
    "src/research/ratioAwareEndpointMlp.ts",
    "src/research/ratioAwareEndpointMlp.run.test.ts",
    "research/score_realdenseface_to_panshot.py",
    "research-data/realdenseface-to-panshot.json",
    "research/score_pooled_scan_ratio_transfer.py",
    "research-data/pooled-scan-ratio-transfer.json",
    "research/score_realdenseface_243_train.py",
    "research/summarize_realdenseface_243_results.py",
    "research/audit_realdenseface_split.py",
    "research-data/realdenseface-243-train-model-selection.json",
    "research-data/realdenseface-243-train-model-selection-repeat-check.json",
    "research-data/realdenseface-243-comparison-summary.json",
    "research/audit_panshot_fold_median.py",
    "research-data/endpoint-panshot-fold-median-audit.json",
    "docs/realdenseface-243-model-comparison.svg",
    "src/research/setInvariantEndpointHead.ts",
    "src/research/setInvariantEndpointHead.run.test.ts",
    "research-data/final-comparison-table.json",
    "research-data/final-comparison.png",
    "research-data/runtime-comparison.png",
    "research-data/reproducibility-manifest.json",
    "src/research/fivePhotoEndpointCorrection.ts",
    "src/research/hierarchicalEndpointAdaptation.ts",
    "src/research/fiveViewMeshBenchmark.run.test.ts",
    "src/research/alarWidthCorrection.ts",
    "research-data/five-view-mesh-benchmark.json",
    "research-data/five-view-mesh-predictions.json",
    "research/score_face_studio_dense_surface_ast.py",
    "research-data/dense-benchmark/face-studio-matched-surface-diagnostic.json",
    "research-data/dense-benchmark/face-studio-matched-surface-diagnostic.png",
    "research/prepare_3dmdlab_face_studio_inputs.py",
    "src/research/threeDmDLabFaceStudio.run.test.ts",
    "research/score_3dmdlab_face_studio_surface.py",
    "research/transfer_anchor_corrected_to_3dmdlab.py",
    "src/research/astShapeTransfer3dmdlab.run.test.ts",
    "research-data/3dmdlab-face-studio-landmarks.json",
    "research-data/3dmdlab-face-studio-meshes.json",
    "research-data/3dmdlab-anchor-corrected-transfer.json",
    "research-data/3dmdlab-dense-shape-correction-transfer.json",
    "research-data/3dmdlab-face-studio-ast-shape-transfer.json",
    "research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json",
    "docs/REALDENSEFACE_FACE_STUDIO_EXTERNAL.md",
    "research/prepare_realdenseface_face_studio_inputs.py",
    "src/research/realDenseFaceFaceStudio.run.test.ts",
    "research/score_realdenseface_face_studio.py",
    "research-data/realdenseface-face-studio-landmarks.json",
    "research-data/realdenseface-face-studio-meshes.json",
    "research-data/dense-benchmark/realdenseface-face-studio-ratio-comparison.json",
    "research/prepare_realdenseface_train_face_studio_inputs.py",
    "src/research/realDenseFaceTrainRatio.run.test.ts",
    "research/score_realdenseface_face_studio_same_domain_ratio.py",
    "research-data/realdenseface-train-face-studio-landmarks.json",
    "research-data/realdenseface-face-studio-all-ratios.json",
    "research-data/dense-benchmark/realdenseface-face-studio-same-domain-ratio.json",
    "research/score_3dmdlab_component_ratio_transfer.py",
    "research-data/dense-benchmark/3dmdlab-realdenseface-component-ratio-transfer.json",
    "research/prepare_nersemble_benchmark.py",
)


def verify(root: Path = ROOT) -> dict:
    missing = [path for path in REQUIRED_FILES if not (root / path).is_file()]
    if missing:
        raise AssertionError(f"missing required deliverables: {missing}")

    table = json.loads((root / "research-data/final-comparison-table.json").read_text(encoding="utf-8"))
    rows = table.get("rows", [])
    methods = {row.get("method") for row in rows}
    required_methods = {
        "Face Studio",
        "UVFaceFusion",
        "VGGTFace",
        "MICA + five-mesh mean",
        "UVFaceFusion + fold calibration",
        "Endpoint head (RealDenseFace-trained)",
    }
    missing_methods = sorted(required_methods - methods)
    if missing_methods:
        raise AssertionError(f"comparison table missing methods: {missing_methods}")

    ast_rows = [row for row in rows if row.get("dataset") == "AST-Face"]
    if not ast_rows or any(row.get("subjects", 0) <= 0 for row in ast_rows):
        raise AssertionError("AST-Face comparison rows are missing or empty")

    crop = json.loads((root / "research-data/endpoint-local-crop-cues.json").read_text(encoding="utf-8"))
    if crop.get("protocol", "").find("five photos per subject") < 0:
        raise AssertionError("local crop ablation protocol is missing its five-photo constraint")
    if crop["geometry_plus_local_gradient_crops"]["pan_shot"]["mape_percent"] <= 0:
        raise AssertionError("local crop ablation has no measured Pan Shot score")

    mlp = json.loads((root / "research-data/ratio-aware-endpoint-mlp-checkpoint.json").read_text(encoding="utf-8"))
    if len(mlp.get("members", [])) != 5 or len(mlp.get("pan_subjects", [])) != 9:
        raise AssertionError("ratio-aware endpoint MLP checkpoint does not contain the five-seed Pan Shot run")

    real_transfer = json.loads((root / "research-data/realdenseface-to-panshot.json").read_text(encoding="utf-8"))
    if "RealDenseFace" not in real_transfer.get("training_dataset", "") or len(real_transfer.get("subjects", [])) != 9:
        raise AssertionError("RealDenseFace-to-Pan transfer cohort or protocol is missing")

    pooled = json.loads((root / "research-data/pooled-scan-ratio-transfer.json").read_text(encoding="utf-8"))
    if pooled.get("selected_model_by_training_loso") != "pooled_multiface_mass_0.25" or len(pooled.get("candidates", {})) != 5:
        raise AssertionError("pooled scan-cohort transfer comparison is incomplete")

    realdense_coverage = json.loads((root / "research-data/dense-benchmark/uvfacefusion/realdenseface-av256-train-all/coverage.json").read_text(encoding="utf-8"))
    realdense = json.loads((root / "research-data/realdenseface-243-train-model-selection.json").read_text(encoding="utf-8"))
    repeat = json.loads((root / "research-data/realdenseface-243-train-model-selection-repeat-check.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "research-data/realdenseface-243-comparison-summary.json").read_text(encoding="utf-8"))
    if len(realdense_coverage.get("completed", [])) != 243 or realdense_coverage.get("missing") or realdense_coverage.get("inference_errors"):
        raise AssertionError("expanded RealDenseFace UVFaceFusion inference is incomplete")
    if realdense.get("training_subjects") != 243 or realdense.get("training_skipped_subjects"):
        raise AssertionError("expanded RealDenseFace model did not score all 243 training subjects")
    if not realdense.get("training_runtime", {}).get("pytorch_deterministic_algorithms"):
        raise AssertionError("expanded RealDenseFace model training is not marked deterministic")
    for section, key in (("validation", "ratio_aware_mlp_5_seed_mean"), ("pan_shot", "ratio_aware_mlp_5_seed_mean")):
        actual = realdense[section][key]["mape_percent"]
        repeated = repeat[section][key]["mape_percent"]
        if actual != repeated:
            raise AssertionError(f"deterministic repeated RealDenseFace result differs in {section}")
    if summary["validation_face_studio_same_frame"]["n"] != 11:
        raise AssertionError("exact-frame Face Studio validation intersection changed")

    pan_audit = json.loads((root / "research-data/endpoint-panshot-fold-median-audit.json").read_text(encoding="utf-8"))
    if pan_audit.get("subjects") != 15 or abs(pan_audit["fold_median_mape_percent"] - 10.5000751278) > 1e-8:
        raise AssertionError("leave-one-subject-out Pan Shot median correction result changed")
    if pan_audit["fold_median_minus_face_studio_reference_interval_ci95_pp"][0] >= 0 or pan_audit["fold_median_minus_face_studio_reference_interval_ci95_pp"][1] <= 0:
        raise AssertionError("Pan Shot reference-interval comparison should retain its uncertainty")

    mesh = json.loads((root / "research-data/five-view-mesh-benchmark.json").read_text(encoding="utf-8"))
    if mesh.get("subjects") != 96 or mesh.get("availableRegisteredSubjects") != 98:
        raise AssertionError("exact-frame five-view mesh cohort or AST-Face denominator changed")
    methods = mesh.get("methods", {})
    fusion = methods.get("currentFiveViewFusion", {})
    correction = methods.get("heldOutShapeCorrection", {})
    if not (correction.get("vertexMm", float("inf")) < fusion.get("vertexMm", 0)):
        raise AssertionError("nested exact-frame shape correction no longer improves the registered-mesh vertex score")
    if not (correction.get("noseRegionMm", float("inf")) < fusion.get("noseRegionMm", 0)):
        raise AssertionError("nested exact-frame shape correction no longer improves the nose-group score")
    ratio_comparisons = mesh.get("sameFrameRatioComparisons", {})
    raw_delta = ratio_comparisons.get("correctionVsRawUVFaceFusion", {}).get("candidateMinusBaselinePp", 0)
    calibrated_delta = ratio_comparisons.get("correctionVsFoldCalibratedUVFaceFusion", {}).get("candidateMinusBaselinePp", 0)
    if not (raw_delta < 0 < calibrated_delta):
        raise AssertionError("five-view correction must remain between raw and fold-calibrated UVFaceFusion on ratio MAPE")
    measurement_aware = methods.get("measurementAwareAlarCorrection", {})
    if not (measurement_aware.get("alarWidthAbsErrorMm", 0) > correction.get("alarWidthAbsErrorMm", float("inf"))):
        raise AssertionError("explicit alar-width head no longer records its measured regression")
    aware_delta = mesh.get("pairedDeltaMeasurementAwareMinusShapeCorrection", {}).get("ratioMapePercent", {}).get("meanDelta", 0)
    if aware_delta <= 0:
        raise AssertionError("measurement-aware alar head did not reproduce the observed ratio regression")
    smooth = methods.get("smoothNasalBlend", {})
    smooth_ratio_delta = mesh.get("pairedDeltaSmoothNasalBlendMinusShapeCorrection", {}).get("ratioMapePercent", {}).get("meanDelta", 0)
    if not (smooth.get("ratioAbsRelativeErrorPercent", float("inf")) < correction.get("ratioAbsRelativeErrorPercent", 0) and smooth_ratio_delta < 0):
        raise AssertionError("smooth nasal blend no longer reproduces its held-out ratio gain")
    if {row.get("selectedNasalAlpha") for row in mesh.get("rows", [])} != {0.75}:
        raise AssertionError("nested smooth nasal blend selection changed from alpha=0.75")
    ratio_selected = mesh["methods"]["ratioSelectedShapeCorrection"]
    selected_settings = {(row["selectedRatioRank"], row["selectedRatioLambda"]) for row in mesh["rows"]}
    if abs(ratio_selected["ratioAbsRelativeErrorPercent"] - 4.1726371851) > 1e-8 or selected_settings != {(10, 1), (20, 1), (20, 10), (30, 10)}:
        raise AssertionError("AST-Face ratio-focused nested shape selection changed")

    dense_surface = json.loads((root / "research-data/dense-benchmark/face-studio-matched-surface-diagnostic.json").read_text(encoding="utf-8"))
    dense_methods = dense_surface.get("methods", {})
    correction_delta = dense_surface.get("pairedComparisons", {}).get("heldOutShapeCorrectionMinusUVFaceFusion", {})
    if dense_surface.get("subjects") != 96 or dense_surface.get("protocol", "").find("3 independent sampling repeats") < 0:
        raise AssertionError("matched Face Studio dense-surface cohort or sampling protocol changed")
    if not (dense_methods.get("heldOutShapeCorrection", {}).get("meanChamferL1Mm", float("inf")) < dense_methods.get("UVFaceFusion", {}).get("meanChamferL1Mm", 0)):
        raise AssertionError("held-out shape correction no longer improves matched AST dense-surface Chamfer")
    if correction_delta.get("subjects") != 96 or correction_delta.get("bootstrapCI95Mm", [0, 0])[1] >= 0:
        raise AssertionError("matched AST dense-surface improvement interval no longer excludes zero")
    ratio_mesh = methods.get("ratioCalibratedMeshCorrection", {})
    if not (ratio_mesh.get("ratioAbsRelativeErrorPercent", float("inf")) < correction.get("ratioAbsRelativeErrorPercent", 0)
            and ratio_mesh.get("alarWidthAbsErrorMm", float("inf")) < correction.get("alarWidthAbsErrorMm", 0)):
        raise AssertionError("nested ratio-guided mesh correction no longer improves ratio and alar width over shape correction")
    uv_ratio_comparison = mesh.get("sameFrameRatioComparisons", {}).get("ratioCalibratedMeshVsSevenFoldCalibratedUVFaceFusion", {})
    ci = uv_ratio_comparison.get("pairedSubjectBootstrapCi95Pp", [1, 1])
    if uv_ratio_comparison.get("candidateMinusBaselinePp", float("inf")) < 0 or not (ci[0] < 0 < ci[1]):
        raise AssertionError("ratio-guided mesh candidate should remain near, without claiming a win over, calibrated UVFaceFusion")
    if dense_methods.get("ratioCalibratedMeshCorrection", {}).get("meanChamferL1Mm", float("inf")) >= dense_methods.get("UVFaceFusion", {}).get("meanChamferL1Mm", 0):
        raise AssertionError("ratio-guided mesh no longer improves matched AST dense-surface Chamfer over UVFaceFusion")
    stacked = methods.get("stackedRatioMeshCorrection", {})
    stacked_ratio = mesh.get("sameFrameRatioComparisons", {}).get("stackedRatioMeshVsSevenFoldCalibratedUVFaceFusion", {})
    stacked_ci = stacked_ratio.get("pairedSubjectBootstrapCi95Pp", [1, 1])
    stacked_dense = dense_methods.get("stackedRatioMeshCorrection", {}).get("meanChamferL1Mm", float("inf"))
    stacked_dense_delta = dense_surface.get("pairedComparisons", {}).get("stackedRatioMeshCorrectionMinusUVFaceFusion", {})
    if abs(stacked.get("ratioAbsRelativeErrorPercent", 0) - 3.2675520453) > 1e-8 or stacked_ratio.get("candidateMinusBaselinePp", 0) <= 0 or not (stacked_ci[0] < 0 < stacked_ci[1]):
        raise AssertionError("cross-fitted log-ratio stacker score or near-tie with calibrated UVFaceFusion changed")
    if stacked_dense >= dense_methods.get("UVFaceFusion", {}).get("meanChamferL1Mm", 0) or stacked_dense_delta.get("bootstrapCI95Mm", [0, 0])[1] >= 0:
        raise AssertionError("stacker matched dense-surface diagnostic no longer favors it over UVFaceFusion")

    external = json.loads((root / "research-data/dense-benchmark/3dmdlab-face-studio-surface-comparison.json").read_text(encoding="utf-8"))
    if external.get("subjects") != 4 or external.get("scanReferences") != 8 or external.get("officialMetric") is not False:
        raise AssertionError("3dMDLab external surface comparison cohort or limitation label changed")
    fs_mape = external["results"]["ratio"]["Face Studio"]["mapePercent"]
    uv_mape = external["results"]["ratio"]["UVFaceFusion"]["mapePercent"]
    paired_ci = external["pairedComparisons"]["Face Studio vs UVFaceFusion"]["ratioMape"]["subjectBootstrapCi95"]
    if abs(fs_mape - 6.8244451851) > 1e-8 or abs(uv_mape - 9.2018666456) > 1e-8 or not (paired_ci[0] < 0 < paired_ci[1]):
        raise AssertionError("3dMDLab ratio result or uncertainty interval changed")
    fs_surface = external["results"]["noseSurface"]["Face Studio"]["meanSubjectSurfaceErrorPercentIwd"]
    uv_surface = external["results"]["noseSurface"]["UVFaceFusion"]["meanSubjectSurfaceErrorPercentIwd"]
    surface_delta = external["pairedComparisons"]["Face Studio vs UVFaceFusion"]["noseSurface"]
    if abs(fs_surface - 8.1462402217) > 1e-8 or abs(uv_surface - 7.4761709613) > 1e-8 or surface_delta["subjectBootstrapCi95"][0] <= 0:
        raise AssertionError("3dMDLab non-nasal-aligned surface comparison changed")
    fs_face_surface = external["results"]["faceSurface"]["Face Studio"]["meanSubjectSurfaceErrorPercentIwd"]
    uv_face_surface = external["results"]["faceSurface"]["UVFaceFusion"]["meanSubjectSurfaceErrorPercentIwd"]
    face_surface_delta = external["pairedComparisons"]["Face Studio vs UVFaceFusion"]["faceSurface"]
    if abs(fs_face_surface - 21.0102391428) > 1e-8 or abs(uv_face_surface - 18.0175377114) > 1e-8 or face_surface_delta["subjectBootstrapCi95"][0] <= 0:
        raise AssertionError("3dMDLab scan-masked central-face surface comparison changed")
    ast_transfer = external["externalCorrectionTransfer"]
    ast_corrected = "Face Studio + AST-Face shape correction"
    ast_blended = "Face Studio + AST-Face shape correction + nasal blend"
    ast_ratio = external["results"]["ratio"][ast_corrected]["mapePercent"]
    ast_nose_surface = external["results"]["noseSurface"][ast_corrected]["meanSubjectSurfaceErrorPercentIwd"]
    ast_face_surface = external["results"]["faceSurface"][ast_corrected]["meanSubjectSurfaceErrorPercentIwd"]
    ast_vs_uv = external["pairedComparisons"][f"{ast_corrected} vs UVFaceFusion"]
    blend_vs_uv_ratio = external["pairedComparisons"][f"{ast_blended} vs UVFaceFusion"]["ratioMape"]["subjectBootstrapCi95"]
    if ast_transfer.get("trainingSubjects") != 96 or ast_transfer.get("3dmdLabAdaptation") is not False:
        raise AssertionError("3dMDLab AST shape transfer used unexpected training or adaptation provenance")
    if abs(ast_ratio - 3.6574470110) > 1e-8 or abs(ast_nose_surface - 12.9908389489) > 1e-8 or abs(ast_face_surface - 28.0596496712) > 1e-8:
        raise AssertionError("AST-Face shape transfer no longer shows the observed ratio/geometry trade-off")
    if not (ast_vs_uv["ratioMape"]["subjectBootstrapCi95"][0] < 0 < ast_vs_uv["ratioMape"]["subjectBootstrapCi95"][1]) or ast_vs_uv["faceSurface"]["subjectBootstrapCi95"][0] <= 0 or not (blend_vs_uv_ratio[1] < 0):
        raise AssertionError("AST-Face transfer uncertainty or ratio-only pilot signal changed")
    nose_protocol = external.get("noseLandmarkProtocol", "")
    if "anterior/pronasale tip (4)" not in nose_protocol or "bridge root (MediaPipe 168)" not in nose_protocol:
        raise AssertionError("3dMDLab nose metric does not use the documented Face Studio bridge/tip/base correspondence")
    required_nose_metrics = {"noseLength", "nasalHeight", "tipProtrusion"}
    if set(external["results"]["noseMeasurements"]["Face Studio"]) != required_nose_metrics:
        raise AssertionError("3dMDLab sparse nose diagnostics are missing")
    mesh_output = json.loads((root / "research-data/3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))
    if not mesh_output.get("rows") or not mesh_output["rows"][0].get("geometry", {}).get("positionsCm") or not mesh_output["rows"][0].get("measurements", {}).get("alarWidthOverInnerCanthal"):
        raise AssertionError("Face Studio external output does not contain both mesh geometry and a derived ratio")
    corrected_transfer = json.loads((root / "research-data/3dmdlab-anchor-corrected-transfer.json").read_text(encoding="utf-8"))
    if corrected_transfer.get("trainingSubjects") != 232 or corrected_transfer.get("adaptedOn3dMDLab") is not False or len(corrected_transfer.get("rowsByMethod", {}).get("rank50_ridge10", [])) != 4:
        raise AssertionError("anchor-corrected 3dMDLab transfer provenance or mesh rows changed")
    if any(len(row.get("positionsCm", [])) != 1404 or not row.get("ratio") or not (root / "research-data" / row.get("meshPly", "missing")).is_file()
           for row in corrected_transfer["rowsByMethod"]["rank50_ridge10"]):
        raise AssertionError("external corrected outputs must retain a 468-vertex mesh, its derived ratio and PLY")
    for method, expected_ratio, expected_nose in (
        ("Face Studio + RealDenseFace anchor-corrected rank50 ridge10", 10.9587502028, 12.5368372660),
        ("Face Studio + RealDenseFace anchor-corrected rank75 ridge10", 10.8121195340, 13.5951814471),
    ):
        result = external["results"]
        if (abs(result["ratio"][method]["mapePercent"] - expected_ratio) > 1e-8 or
                abs(result["noseSurface"][method]["meanSubjectSurfaceErrorPercentIwd"] - expected_nose) > 1e-8):
            raise AssertionError(f"external anchor-corrected transfer result changed for {method}")
    if external["results"]["ratio"]["Face Studio + RealDenseFace anchor-corrected rank50 ridge10"]["mapePercent"] <= fs_mape:
        raise AssertionError("anchor-corrected 3dMDLab pilot no longer records negative transfer")

    real_face_studio = json.loads((root / "research-data/dense-benchmark/realdenseface-face-studio-ratio-comparison.json").read_text(encoding="utf-8"))
    real_results = real_face_studio["results"]
    if real_face_studio.get("subjects") != [1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13]:
        raise AssertionError("RealDenseFace exact-frame detector-failure intersection changed")
    expected = {
        "Face Studio": (15.0866857383, 4.3735043732),
        "Face Studio + AST geometry correction": (8.4416000984, 2.4995304045),
        "Face Studio + AST ratio correction": (8.2145766359, 2.4927671171),
        "UVFaceFusion": (7.8225971024, 2.3740884044),
        "VGGTFace": (12.9321367644, 4.1349174751),
    }
    for method, (mape, width_mae) in expected.items():
        row = real_results[method]
        if row.get("subjects") != 11 or abs(row["ratioMapePercent"] - mape) > 1e-8 or abs(row["alarWidthMaeMm"] - width_mae) > 1e-8:
            raise AssertionError(f"RealDenseFace Face Studio comparison changed for {method}")
    corrected_vs_uv = real_face_studio["pairedAgainstFaceStudio"]["Face Studio + AST ratio correction minus UVFaceFusion"]
    if abs(corrected_vs_uv["ratioMapeDeltaPp"] - 0.3919795336) > 1e-8 or not (corrected_vs_uv["ratioMapeCi95Pp"][0] < 0 < corrected_vs_uv["ratioMapeCi95Pp"][1]):
        raise AssertionError("RealDenseFace corrected Face Studio vs UVFaceFusion uncertainty should cross zero")

    spatial = json.loads((root / "research-data/realdenseface-spatial-shrinkage-surface-score.json").read_text(encoding="utf-8"))
    spatial_model = json.loads((root / "research-data/realdenseface-spatial-shrinkage-predictions.json").read_text(encoding="utf-8"))
    spatial_vs_global = []
    for candidate in spatial["rows"]:
        previous = next(row for row in json.loads((root / "research-data/realdenseface-shape-correction-surface-score.json").read_text(encoding="utf-8"))["rows"] if row["subject"] == candidate["subject"])
        spatial_vs_global.append(candidate["correction"]["surface"]["mean_mm"] - previous["correction"]["surface"]["mean_mm"])
    # Fixed values and held-out cohort protect the documented negative finding.
    if spatial.get("validationSubjects") != 11 or spatial_model.get("trainingSubjects") != 232 or spatial_model.get("selected", {}).get("smoothSteps") != 0:
        raise AssertionError("spatial shrinkage split or selected smoothing changed")
    if abs(spatial["methods"]["correction"]["meanSurfaceErrorMm"] - 42.9586684185) > 1e-8 or abs(spatial["methods"]["correction"]["ratioMapePercent"] - 11.9923904790) > 1e-8:
        raise AssertionError("spatial shrinkage validation metric changed")
    if not (min(spatial_vs_global) < 0 < max(spatial_vs_global)):
        raise AssertionError("spatial shrinkage paired surface comparison should remain mixed across validation subjects")

    view_uncertainty = json.loads((root / "research-data/realdenseface-view-uncertainty-surface-score.json").read_text(encoding="utf-8"))
    view_model = json.loads((root / "research-data/realdenseface-view-uncertainty-predictions.json").read_text(encoding="utf-8"))
    if view_uncertainty.get("validationSubjects") != 11 or view_model.get("trainingSubjects") != 232 or view_model.get("selected", {}).get("mode") != "magnitude":
        raise AssertionError("view-uncertainty split or selected representation changed")
    if abs(view_uncertainty["methods"]["correction"]["meanSurfaceErrorMm"] - 43.0165998130) > 1e-8 or abs(view_uncertainty["methods"]["correction"]["ratioMapePercent"] - 11.5995132379) > 1e-8:
        raise AssertionError("view-uncertainty held-out metric changed")

    dense_uv = json.loads((root / "research-data/realdenseface-dense-uv-correction-predictions.json").read_text(encoding="utf-8"))
    dense_uv_score = json.loads((root / "research-data/realdenseface-dense-uv-correction-surface-score.json").read_text(encoding="utf-8"))
    if dense_uv.get("trainingSubjects") != 232 or dense_uv.get("validationSubjects") != 11 or len(dense_uv.get("rows", [])) != 11:
        raise AssertionError("dense UV experiment no longer uses the 232/11 subject split")
    if dense_uv.get("selected", {}).get("mode") != "coordinates" or dense_uv.get("selected", {}).get("ridge") != 10.0:
        raise AssertionError("dense UV experiment no longer records the training-selected coordinate-only model")
    candidate_by_mode = {}
    for row in dense_uv["candidates"]:
        candidate_by_mode[row["mode"]] = min(candidate_by_mode.get(row["mode"], float("inf")), row["meanVertexErrorMm"])
    if not (candidate_by_mode["coordinates"] < candidate_by_mode["uv_mean"] < candidate_by_mode["uv_full"]):
        raise AssertionError("dense UV cues no longer underperform the coordinate-only cross-validation control")
    if abs(dense_uv_score["methods"]["correction"]["meanSurfaceErrorMm"] - 43.0309815584) > 1e-8 or abs(dense_uv_score["methods"]["correction"]["ratioMapePercent"] - 11.6007835611) > 1e-8:
        raise AssertionError("dense UV experiment held-out metrics changed")
    if len(dense_uv_score["rows"]) != 11 or not all("coordinateCorrection" in row for row in dense_uv_score["rows"]):
        raise AssertionError("dense UV experiment is missing its paired coordinate-only control")
    for row in dense_uv["rows"]:
        if len(row["positionsCm"]) != 1404 or len(row["triangles"]) != 898 or "denseUvSelected" not in row["meshMeasurements"]:
            raise AssertionError("dense UV prediction is missing its mesh or mesh-derived measurements")
        ply = root / "research-data" / row["meshPly"]
        if not ply.is_file():
            raise AssertionError(f"dense UV mesh PLY is missing: {ply}")
        header = ply.read_text(encoding="ascii").split("end_header", 1)[0]
        if "element vertex 468" not in header or "element face 898" not in header:
            raise AssertionError(f"dense UV mesh PLY topology changed: {ply}")

    triangulated = json.loads((root / "research-data/realdenseface-calibrated-uv-triangulation-predictions.json").read_text(encoding="utf-8"))
    triangulated_score = json.loads((root / "research-data/realdenseface-calibrated-uv-triangulation-surface-score.json").read_text(encoding="utf-8"))
    if triangulated.get("trainingSubjects") != 232 or triangulated.get("validationSubjects") != 11:
        raise AssertionError("calibrated triangulation train/validation split changed")
    if triangulated.get("selected", {}).get("uvResidualCutoff") != 0.006 or triangulated.get("selected", {}).get("reprojectionCutoffPx") != 16.0 or triangulated.get("selected", {}).get("subjectsScored") != 203:
        raise AssertionError("calibrated triangulation training-only selection changed")
    if abs(triangulated_score["methods"]["correction"]["meanSurfaceErrorMm"] - 43.2927133937) > 1e-8 or abs(triangulated_score["methods"]["correction"]["ratioMapePercent"] - 13.9018831842) > 1e-8:
        raise AssertionError("calibrated UV triangulation validation scores changed")
    if len(triangulated["rows"]) != 11:
        raise AssertionError("calibrated UV triangulation did not export all held-out subjects")
    for row in triangulated["rows"]:
        if len(row["triangles"]) != 898 or row["triangulationDiagnostics"]["triangulatedVertices"] < 400:
            raise AssertionError("calibrated UV triangulation mesh is incomplete")
        ply = root / "research-data" / row["meshPly"]
        if not ply.is_file():
            raise AssertionError(f"calibrated triangulation PLY is missing: {ply}")

    conditioned = json.loads((root / "research-data/realdenseface-triangulation-conditioned-correction-predictions.json").read_text(encoding="utf-8"))
    conditioned_score = json.loads((root / "research-data/realdenseface-triangulation-conditioned-correction-surface-score.json").read_text(encoding="utf-8"))
    if conditioned.get("trainingSubjects") != 232 or conditioned.get("validationSubjects") != 11 or conditioned.get("selected", {}).get("mode") != "coordinates":
        raise AssertionError("triangulation-conditioned correction selection/split changed")
    best_by_mode = {}
    for row in conditioned["candidates"]:
        best_by_mode[row["mode"]] = min(best_by_mode.get(row["mode"], float("inf")), row["meanVertexErrorMm"])
    if not (best_by_mode["coordinates"] < best_by_mode["delta_magnitude"] < best_by_mode["delta_xyz"]):
        raise AssertionError("triangulated displacement cue no longer underperforms coordinate-only CV")
    if abs(conditioned_score["methods"]["correction"]["meanSurfaceErrorMm"] - 43.0309815584) > 1e-8 or abs(conditioned_score["methods"]["correction"]["ratioMapePercent"] - 11.6007835611) > 1e-8:
        raise AssertionError("triangulation-conditioned correction validation scores changed")
    for row in conditioned["rows"]:
        if len(row["triangles"]) != 898 or "triangulationConditioned" not in row["meshMeasurements"]:
            raise AssertionError("triangulation-conditioned output is missing mesh-derived measurements")
        if not (root / "research-data" / row["meshPly"]).is_file():
            raise AssertionError("triangulation-conditioned PLY is missing")

    nasal = json.loads((root / "research-data/realdenseface-nasal-weight-refinement-predictions.json").read_text(encoding="utf-8"))
    nasal_score = json.loads((root / "research-data/realdenseface-nasal-weight-refinement-surface-score.json").read_text(encoding="utf-8"))
    if nasal.get("trainingSubjects") != 232 or nasal.get("validationSubjects") != 11 or nasal.get("nasalMaskVertexCount", 0) <= 0:
        raise AssertionError("nasal weighting split or region mask changed")
    if nasal["geometrySelected"]["nasalRegionWeight"] != 0 or nasal["ratioSelected"]["nasalRegionWeight"] != 0:
        raise AssertionError("nasal-region reweighting should be rejected by train-only selection")
    if not all(a["meanAlignedVertexErrorMm"] < b["meanAlignedVertexErrorMm"] and
               a["mappedTargetNoseWidthRatioMapePercent"] < b["mappedTargetNoseWidthRatioMapePercent"]
               for a, b in zip(nasal["candidateScores"], nasal["candidateScores"][1:])):
        raise AssertionError("nonzero nasal weights no longer worsen both training criteria")
    if abs(nasal_score["methods"]["nasalWeightSelected"]["meanSurfaceErrorMm"] - 44.3127333740) > 1e-8 or abs(nasal_score["methods"]["nasalWeightSelected"]["ratioMapePercent"] - 9.9192366572) > 1e-8:
        raise AssertionError("nasal weighting held-out scores changed")
    for row in nasal["rows"]:
        if len(row["triangles"]) != 898 or len(row["nasalWeightPositionsCm"]) != 1404:
            raise AssertionError("nasal weighting output is missing full mesh coordinates")
        if not (root / "research-data" / row["meshPly"]).is_file():
            raise AssertionError("nasal weighting PLY is missing")

    smooth_nasal = json.loads((root / "research-data/realdenseface-smooth-nasal-blend-predictions.json").read_text(encoding="utf-8"))
    smooth_score = json.loads((root / "research-data/realdenseface-smooth-nasal-blend-surface-score.json").read_text(encoding="utf-8"))
    if smooth_nasal.get("trainingSubjects") != 232 or smooth_nasal.get("validationSubjects") != 11 or len(smooth_nasal.get("candidateScores", [])) != 20:
        raise AssertionError("smooth nasal blend training split or grid changed")
    if smooth_nasal["selected"]["rawMeshRetention"] != 0 or smooth_nasal["geometrySelected"]["rawMeshRetention"] != 0 or smooth_nasal["noseSelected"]["rawMeshRetention"] != 0:
        raise AssertionError("smooth nasal blend no longer selects the unmodified scan-trained corrector")
    if abs(smooth_score["methods"]["smoothJointSelected"]["meanSurfaceErrorMm"] - 43.0309815584) > 1e-8 or abs(smooth_score["methods"]["smoothJointSelected"]["ratioMapePercent"] - 11.6007835611) > 1e-8:
        raise AssertionError("smooth nasal blend held-out score changed")
    for row in smooth_nasal["rows"]:
        if len(row["triangles"]) != 898 or len(row["jointSelectedPositionsCm"]) != 1404:
            raise AssertionError("smooth nasal blend omitted a complete mesh")
        if not (root / "research-data" / row["meshPly"]).is_file():
            raise AssertionError("smooth nasal blend PLY is missing")

    learned_nasal = json.loads((root / "research-data/realdenseface-learned-local-nasal-residual-predictions.json").read_text(encoding="utf-8"))
    learned_score = json.loads((root / "research-data/realdenseface-learned-local-nasal-residual-surface-score.json").read_text(encoding="utf-8"))
    if learned_nasal.get("trainingSubjects") != 232 or learned_nasal.get("validationSubjects") != 11 or learned_nasal.get("candidateCount") != 324:
        raise AssertionError("learned local nasal residual split or candidate grid changed")
    if learned_nasal["selected"]["sigmaCm"] != .6 or learned_nasal["selected"]["residualRank"] != 20 or learned_nasal["selected"]["ridgePenalty"] != 1. or learned_nasal["selected"]["correctionScale"] != .5:
        raise AssertionError("learned local nasal residual train-only selection changed")
    if abs(learned_score["methods"]["smoothJointSelected"]["meanSurfaceErrorMm"] - 43.0666728650) > 1e-8 or abs(learned_score["methods"]["smoothJointSelected"]["ratioMapePercent"] - 11.8301490623) > 1e-8:
        raise AssertionError("learned local nasal residual validation score changed")
    if abs(learned_score["referenceMappingAudit"]["mappedTargetVsScanReferenceRatioMapePercent"] - 8.5136156226) > 1e-8:
        raise AssertionError("learned local nasal residual ratio-reference mismatch changed")
    for row in learned_nasal["rows"]:
        if len(row["triangles"]) != 898 or len(row["jointSelectedPositionsCm"]) != 1404:
            raise AssertionError("learned local nasal residual output omitted mesh coordinates")
        if not (root / "research-data" / row["meshPly"]).is_file():
            raise AssertionError("learned local nasal residual PLY is missing")

    transfer_audit = json.loads((root / "research-data/realdenseface-ratio-reference-transfer-audit.json").read_text(encoding="utf-8"))
    anchor_shape = json.loads((root / "research-data/realdenseface-anchor-corrected-shape-predictions.json").read_text(encoding="utf-8"))
    anchor_score = json.loads((root / "research-data/realdenseface-anchor-corrected-shape-surface-score.json").read_text(encoding="utf-8"))
    if transfer_audit["train"]["subjects"] != 232 or transfer_audit["validation"]["subjects"] != 11:
        raise AssertionError("scan-anchor transfer audit subject splits changed")
    if abs(transfer_audit["validation"]["ratioApeMeanPercent"] - 8.5136156226) > 1e-8:
        raise AssertionError("scan-anchor ratio transfer discrepancy changed")
    if anchor_shape.get("trainingSubjects") != 232 or anchor_shape.get("validationSubjects") != 11 or anchor_shape.get("selected", {}).get("ridge") != 10.:
        raise AssertionError("anchor-corrected shape split or frozen ridge setting changed")
    if anchor_shape["selected"] != {"mode": "coordinates", "rank": 75, "ridge": 10.0}:
        raise AssertionError("anchor-corrected shape train-only hyperparameter selection changed")
    if abs(anchor_shape["ratioSelected"]["officialRatioMapePercent"] - 6.3538912954) > 1e-8 or abs(anchor_shape["trainingOof"]["fixedRank50Ridge10"]["officialRatioMapePercent"] - 6.5047450748) > 1e-8:
        raise AssertionError("anchor-corrected target CV candidate scores changed")
    if abs(anchor_score["methods"]["anchorCorrected"]["meanSurfaceErrorMm"] - 43.0337541034) > 1e-8 or abs(anchor_score["methods"]["anchorCorrected"]["ratioMapePercent"] - 10.0532080414) > 1e-8:
        raise AssertionError("anchor-corrected shape held-out scores changed")
    if abs(anchor_score["methods"]["anchorFixed"]["meanSurfaceErrorMm"] - 43.0190892114) > 1e-8 or abs(anchor_score["methods"]["anchorFixed"]["ratioMapePercent"] - 8.7523742613) > 1e-8:
        raise AssertionError("fixed rank-50 anchor-target control score changed")
    for row in anchor_shape["rows"]:
        if len(row["triangles"]) != 898 or len(row["anchorCorrectedPositionsCm"]) != 1404:
            raise AssertionError("anchor-corrected shape output omitted the 468-point mesh")
        if not (root / "research-data" / row["meshPly"]).is_file():
            raise AssertionError("anchor-corrected shape PLY is missing")
        if not (root / "research-data" / row["anchorFixedMeshPly"]).is_file() or not (root / "research-data" / row["anchorGeometryMeshPly"]).is_file():
            raise AssertionError("anchor-corrected control PLY is missing")

    anchor_uv = json.loads((root / "research-data/realdenseface-anchor-corrected-uv-cues-predictions.json").read_text(encoding="utf-8"))
    anchor_uv_score = json.loads((root / "research-data/realdenseface-anchor-corrected-uv-cues-surface-score.json").read_text(encoding="utf-8"))
    if anchor_uv.get("trainingSubjects") != 232 or anchor_uv.get("validationSubjects") != 11 or len(anchor_uv.get("candidateScores", [])) != 12:
        raise AssertionError("anchor-corrected UV cue subject split or CV search changed")
    if anchor_uv.get("selected", {}).get("mode") != "coordinates" or anchor_uv.get("selected", {}).get("ridge") != 10.:
        raise AssertionError("anchor-corrected UV cues should retain the coordinate-only CV winner")
    best_mean = min(r["oofWholeVertexErrorMm"] for r in anchor_uv["candidateScores"] if r["mode"] == "uv_mean")
    best_full = min(r["oofWholeVertexErrorMm"] for r in anchor_uv["candidateScores"] if r["mode"] == "uv_full")
    if abs(best_mean - 4.048260) > 1e-5 or abs(best_full - 4.901252) > 1e-5:
        raise AssertionError("anchor-corrected dense UV cue CV scores changed")
    if (abs(anchor_uv_score["methods"]["correction"]["meanSurfaceErrorMm"] - 43.0190892114) > 1e-8 or
            abs(anchor_uv_score["methods"]["correction"]["ratioMapePercent"] - 8.7523742613) > 1e-8):
        raise AssertionError("anchor-corrected UV cue held-out score changed")
    for row in anchor_uv["rows"]:
        if len(row["denseUvSelectedPositionsCm"]) != 1404 or len(row["triangles"]) != 898 or not (root / "research-data" / row["meshPly"]).is_file():
            raise AssertionError("anchor-corrected UV cue output lost its mesh or PLY")

    dense_shape = json.loads((root / "research-data/realdenseface-anchor-corrected-dense-shape-cues-predictions.json").read_text(encoding="utf-8"))
    dense_shape_score = json.loads((root / "research-data/realdenseface-anchor-corrected-dense-shape-cues-surface-score.json").read_text(encoding="utf-8"))
    if dense_shape.get("trainingSubjects") != 232 or dense_shape.get("validationSubjects") != 11 or len(dense_shape.get("candidateScores", [])) != 12:
        raise AssertionError("dense-shape correction training or CV split changed")
    if dense_shape.get("selected", {}).get("mode") != "coordinates_plus_dense_shape" or dense_shape.get("selected", {}).get("ridge") != 100.:
        raise AssertionError("dense-shape correction CV selection changed")
    if (abs(dense_shape_score["methods"]["correction"]["meanSurfaceErrorMm"] - 42.5858772858) > 1e-8 or
            abs(dense_shape_score["methods"]["correction"]["ratioMapePercent"] - 4.7606950974) > 1e-8):
        raise AssertionError("dense-shape correction validation result changed")
    dense_vs_uv = dense_shape_score["pairedCorrectionComparisons"]["UVFaceFusion"]
    if not (dense_vs_uv["surfaceDeltaBootstrap95Mm"][1] < 0 and dense_vs_uv["ratioDeltaBootstrap95Pp"][1] < 0):
        raise AssertionError("dense-shape correction no longer beats UVFaceFusion on both held-out metrics")
    for row in dense_shape["rows"]:
        if len(row["denseShapeCuePositionsCm"]) != 1404 or len(row["triangles"]) != 898 or not (root / "research-data" / row["meshPly"]).is_file():
            raise AssertionError("dense-shape correction omitted its 468-vertex mesh")
    dense_transfer = json.loads((root / "research-data/3dmdlab-dense-shape-correction-transfer.json").read_text(encoding="utf-8"))
    if dense_transfer.get("trainingSubjects") != 232 or dense_transfer.get("adaptedOn3dMDLab") is not False or len(dense_transfer.get("rows", [])) != 4:
        raise AssertionError("dense-shape 3dMDLab transfer provenance changed")
    dense_external_name = "Face Studio + frozen RealDenseFace direct-anchor dense-shape correction"
    dense_external = external["results"]
    if (abs(dense_external["ratio"][dense_external_name]["mapePercent"] - 6.8579249866) > 1e-8 or
            abs(dense_external["noseSurface"][dense_external_name]["meanSubjectSurfaceErrorPercentIwd"] - 10.4026180047) > 1e-8):
        raise AssertionError("dense-shape external transfer finding changed")

    same_domain = json.loads((root / "research-data/dense-benchmark/realdenseface-face-studio-same-domain-ratio.json").read_text(encoding="utf-8"))
    same_validation = same_domain["validation"]
    if same_domain.get("trainingSubjects") != 232 or same_domain.get("selectedModel") != "combined_ridge:1":
        raise AssertionError("same-domain RealDenseFace training cohort or selected view calibrator changed")
    if abs(same_validation["calibratedFaceStudioMapePercent"] - 8.7031065255) > 1e-8 or abs(same_validation["uvFaceFusionMapePercent"] - 7.8225971024) > 1e-8:
        raise AssertionError("same-domain Face Studio calibration validation score changed")
    if not (same_validation["calibratedMinusUVFaceFusionPairedSubjectBootstrapCi95Pp"][0] < 0 < same_validation["calibratedMinusUVFaceFusionPairedSubjectBootstrapCi95Pp"][1]):
        raise AssertionError("same-domain ratio calibrator vs UVFaceFusion uncertainty should cross zero")
    if abs(same_validation["astShapeCorrectedCalibratedMapePercent"] - 8.2862444898) > 1e-8:
        raise AssertionError("same-domain calibration of AST shape correction score changed")

    transfer3d = json.loads((root / "research-data/dense-benchmark/3dmdlab-realdenseface-component-ratio-transfer.json").read_text(encoding="utf-8"))
    if transfer3d["results"]["transferred"]["subjects"] != 4 or abs(transfer3d["results"]["transferred"]["mapePercent"] - 5.6264852077) > 1e-8:
        raise AssertionError("RealDenseFace component model transfer to 3dMDLab ratio score changed")
    if not (transfer3d["transferredMinusUVFaceFusionSubjectBootstrapCi95Pp"][0] < 0 < transfer3d["transferredMinusUVFaceFusionSubjectBootstrapCi95Pp"][1]):
        raise AssertionError("3dMDLab component transfer vs UVFaceFusion uncertainty should cross zero")
    transfer_surface = external["results"]["noseSurface"]["Face Studio + RealDenseFace component ratio transfer"]["meanSubjectSurfaceErrorPercentIwd"]
    paired_surface = external["pairedComparisons"]["Face Studio + RealDenseFace component ratio transfer vs Face Studio"]["noseSurface"]
    if abs(transfer_surface - 8.1539280107) > 1e-8 or not (paired_surface["subjectBootstrapCi95"][0] < 0 < paired_surface["subjectBootstrapCi95"][1]):
        raise AssertionError("3dMDLab local mesh warp surface result changed or no longer retains uncertainty")

    two_view = json.loads((root / "research-data/realdenseface-two-view-scan-comparison.json").read_text(encoding="utf-8"))
    if two_view.get("subjects") != 11 or "two-view" not in two_view.get("dataset", ""):
        raise AssertionError("matched two-view validation cohort changed")
    dense_two = two_view["results"]["Dense-shape correction"]
    if (abs(dense_two["surfaceMeanMm"]["mean"] - 42.3829836602) > 1e-8 or
            abs(dense_two["ratioMapePercent"]["mean"] - 5.5156357053) > 1e-8 or
            abs(dense_two["noseSurfaceMeanPercentIwd"] - 8.9114857286) > 1e-8):
        raise AssertionError("matched two-view held-out dense-shape score changed")
    for name in ("Face Studio", "UVFaceFusion"):
        if (two_view["pairedRatioDeltas"][f"Dense-shape correction minus {name} surfaceMeanMm"]["subjectBootstrapCi95"][1] >= 0 or
                two_view["pairedRatioDeltas"][f"Dense-shape correction minus {name} ratioApePercent"]["subjectBootstrapCi95"][1] >= 0):
            raise AssertionError(f"matched two-view improvement versus {name} no longer has a paired CI below zero")
    two_view_external = external["pairedComparisons"]["Face Studio + frozen two-view RealDenseFace dense-shape correction vs Face Studio"]
    if (two_view_external["noseSurface"]["subjectBootstrapCi95"][0] <= 0 or
            not (two_view_external["ratioMape"]["subjectBootstrapCi95"][0] < 0 < two_view_external["ratioMape"]["subjectBootstrapCi95"][1])):
        raise AssertionError("two-view external transfer regression or ratio uncertainty changed")

    hybrid = json.loads((root / "research-data/two-view-uvbase-component-ratio-hybrid.json").read_text(encoding="utf-8"))
    hybrid_val = json.loads((root / "research-data/realdenseface-two-view-scan-comparison.json").read_text(encoding="utf-8"))
    hybrid_ext_name = "Face Studio + UV-projected surface blend + component ratio warp"
    hybrid_external = external["results"]
    if (hybrid.get("trainSubjects") != 232 or hybrid.get("validationSubjects") != 11 or hybrid.get("externalSubjects") != 4 or
            hybrid["selected"].get("ridge") != 100. or hybrid["selected"].get("sigmaEyeWidth") != 0.04):
        raise AssertionError("two-view UV-surface plus ratio hybrid provenance or selection changed")
    hybrid_val_row = hybrid_val["results"]["UV surface blend + component ratio warp"]
    if (abs(hybrid_val_row["surfaceMeanMm"]["mean"] - 43.9107845383) > 1e-8 or
            abs(hybrid_val_row["ratioMapePercent"]["mean"] - 8.0067291714) > 1e-8):
        raise AssertionError("hybrid RealDenseFace held-out tradeoff changed")
    if (abs(hybrid_external["ratio"][hybrid_ext_name]["mapePercent"] - 4.7126738892) > 1e-8 or
            abs(hybrid_external["noseSurface"][hybrid_ext_name]["meanSubjectSurfaceErrorPercentIwd"] - 7.6045579190) > 1e-8):
        raise AssertionError("hybrid 3dMDLab result changed")
    hybrid_vs_raw = external["pairedComparisons"][hybrid_ext_name + " vs Face Studio"]
    hybrid_vs_uv = external["pairedComparisons"][hybrid_ext_name + " vs UVFaceFusion"]
    if (hybrid_vs_raw["noseSurface"]["subjectBootstrapCi95"][1] >= 0 or
            hybrid_vs_uv["faceSurface"]["subjectBootstrapCi95"][0] <= 0 or
            not (hybrid_vs_uv["ratioMape"]["subjectBootstrapCi95"][0] < 0 < hybrid_vs_uv["ratioMape"]["subjectBootstrapCi95"][1])):
        raise AssertionError("hybrid no longer shows a tradeoff without joint superiority")

    audit = (root / "docs/RESEARCH_COMPLETION_AUDIT.md").read_text(encoding="utf-8")
    comparison = (root / "docs/FINAL_COMPARISON.md").read_text(encoding="utf-8")
    required_limitations = ("NoW", "Publication-level generalization claim", "Partial")
    missing_limitations = [term for term in required_limitations if term not in audit]
    if missing_limitations:
        raise AssertionError(f"completion audit no longer records limitations: {missing_limitations}")
    required_cafca_disclosure = ("four valid cases", "extreme-profile", "non-official mask")
    missing_cafca = [term for term in required_cafca_disclosure if term not in comparison]
    if missing_cafca:
        raise AssertionError(f"CaFCA denominator/failure disclosure missing: {missing_cafca}")

    return {
        "required_files": len(REQUIRED_FILES),
        "comparison_rows": len(rows),
        "methods_present": sorted(required_methods),
        "ast_face_rows": len(ast_rows),
        "limitations_recorded": True,
        "cafca_failure_disclosed": True,
        "realdenseface_243_complete": True,
        "realdenseface_repeat_exact": True,
        "realdenseface_phone_mape_percent": summary["metrics"]["Pan Shot phone photos"]["Ratio-aware endpoint MLP"]["mape_percent"],
        "panshot_fold_median_mape_percent": pan_audit["fold_median_mape_percent"],
        "panshot_fold_median_reference_ci_crosses_zero": True,
        "five_view_mesh_benchmark_subjects": mesh["subjects"],
        "five_view_mesh_baseline_mm": fusion["vertexMm"],
        "five_view_mesh_corrected_mm": correction["vertexMm"],
        "five_view_mesh_corrected_ratio_mape_percent": ratio_comparisons["correctionVsCurrentFaceStudio"]["candidateMapePercent"],
        "five_view_mesh_stacked_ratio_mape_percent": stacked["ratioAbsRelativeErrorPercent"],
        "five_view_mesh_stacked_dense_chamfer_l1_mm": stacked_dense,
        "measurement_aware_alar_width_mae_mm": measurement_aware["alarWidthAbsErrorMm"],
        "measurement_aware_ratio_mape_percent": measurement_aware["ratioAbsRelativeErrorPercent"],
        "smooth_nasal_ratio_mape_percent": smooth["ratioAbsRelativeErrorPercent"],
        "3dmdlab_face_studio_ratio_mape_percent": fs_mape,
        "3dmdlab_uvfacefusion_ratio_mape_percent": uv_mape,
        "3dmdlab_ratio_comparison_ci_crosses_zero": True,
        "3dmdlab_face_studio_nose_surface_percent_iwd": fs_surface,
        "3dmdlab_uvfacefusion_nose_surface_percent_iwd": uv_surface,
        "3dmdlab_surface_face_studio_minus_uv_percent_iwd": surface_delta["candidateMinusBaselineMean"],
        "3dmdlab_face_studio_central_face_surface_percent_iwd": fs_face_surface,
        "3dmdlab_uvfacefusion_central_face_surface_percent_iwd": uv_face_surface,
        "3dmdlab_face_surface_face_studio_minus_uv_percent_iwd": face_surface_delta["candidateMinusBaselineMean"],
        "3dmdlab_ast_shape_transfer_ratio_mape_percent": ast_ratio,
        "3dmdlab_ast_shape_transfer_nose_surface_percent_iwd": ast_nose_surface,
        "3dmdlab_ast_shape_transfer_face_surface_percent_iwd": ast_face_surface,
        "realdenseface_face_studio_ratio_mape_percent": real_results["Face Studio"]["ratioMapePercent"],
        "realdenseface_ast_geometry_corrected_ratio_mape_percent": real_results["Face Studio + AST geometry correction"]["ratioMapePercent"],
        "realdenseface_ast_ratio_corrected_ratio_mape_percent": real_results["Face Studio + AST ratio correction"]["ratioMapePercent"],
        "realdenseface_uvfacefusion_ratio_mape_percent": real_results["UVFaceFusion"]["ratioMapePercent"],
        "realdenseface_spatial_shrinkage_surface_mm": spatial["methods"]["correction"]["meanSurfaceErrorMm"],
        "realdenseface_spatial_shrinkage_ratio_mape_percent": spatial["methods"]["correction"]["ratioMapePercent"],
        "realdenseface_view_uncertainty_surface_mm": view_uncertainty["methods"]["correction"]["meanSurfaceErrorMm"],
        "realdenseface_view_uncertainty_ratio_mape_percent": view_uncertainty["methods"]["correction"]["ratioMapePercent"],
        "realdenseface_dense_uv_selected_mode": dense_uv["selected"]["mode"],
        "realdenseface_dense_uv_best_coordinate_oof_mm": candidate_by_mode["coordinates"],
        "realdenseface_dense_uv_best_uv_mean_oof_mm": candidate_by_mode["uv_mean"],
        "realdenseface_dense_uv_best_uv_full_oof_mm": candidate_by_mode["uv_full"],
        "realdenseface_dense_uv_surface_mm": dense_uv_score["methods"]["correction"]["meanSurfaceErrorMm"],
        "realdenseface_dense_uv_ratio_mape_percent": dense_uv_score["methods"]["correction"]["ratioMapePercent"],
        "realdenseface_dense_uv_meshes": len(dense_uv["rows"]),
        "realdenseface_calibrated_triangulation_surface_mm": triangulated_score["methods"]["correction"]["meanSurfaceErrorMm"],
        "realdenseface_calibrated_triangulation_ratio_mape_percent": triangulated_score["methods"]["correction"]["ratioMapePercent"],
        "realdenseface_calibrated_triangulation_median_reprojection_px": float(median([r["triangulationDiagnostics"]["medianReprojectionPx"] for r in triangulated["rows"]])),
        "realdenseface_triangulation_conditioned_selected_mode": conditioned["selected"]["mode"],
        "realdenseface_triangulation_conditioned_best_magnitude_oof_mm": best_by_mode["delta_magnitude"],
        "realdenseface_triangulation_conditioned_best_xyz_oof_mm": best_by_mode["delta_xyz"],
        "realdenseface_corrected_vs_uv_ci_crosses_zero": True,
        "realdenseface_same_domain_selected_calibration_mape_percent": same_validation["calibratedFaceStudioMapePercent"],
        "realdenseface_same_domain_calibration_vs_uv_ci_crosses_zero": True,
        "realdenseface_ast_shape_calibrated_mape_percent": same_validation["astShapeCorrectedCalibratedMapePercent"],
        "3dmdlab_component_transfer_ratio_mape_percent": transfer3d["results"]["transferred"]["mapePercent"],
        "3dmdlab_component_transfer_vs_uv_ci_crosses_zero": True,
        "3dmdlab_component_transfer_surface_percent_iwd": transfer_surface,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))

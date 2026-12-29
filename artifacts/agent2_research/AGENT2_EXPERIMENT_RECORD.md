# Agent 2 campaign experiment record

This appendix preserves the campaign state entries in their recorded order, including older notes kept as plain text. See the [consolidated findings](AGENT2_FINDINGS_REPORT.md), [backlog](HYPOTHESIS_BACKLOG.md), and [leaderboard](LIVE_LEADERBOARD.md).

## 1. agent2_w143_upweight_crossview_distinct_views

completed on Colab L4; partial development gains; strict gate failed

Weighted-minus-raw scan -0.1834 mm [-0.3192,-0.0524], whole -0.1543 mm, nose -0.2188 mm, refRatio -0.2984 pp; baryRef +0.1332 pp [-0.1270,+0.3747]. Scan versus permuted null -0.1220 mm [-0.2718,+0.0290]. Zero flips/696; gate failed.

- Job id — 20261229_040919_agent2_w143_upweight_crossview_distinct_views
- Exit code — 0
- Gpu — NVIDIA L4
- Runtime sec — 99.83
- Subjects — 232
- [W143_PROTOCOL.md](W143_PROTOCOL.md)
- [W143_REPORT.md](W143_REPORT.md)
- [agent2_w143_upweight_crossview_distinct_views_result.json](../agent2_colab_explorer/agent2_w143_upweight_crossview_distinct_views_result.json)

## 2. agent2_w142_crossview_residual_surface_error_association

completed on Colab L4; residual penalty proxy rejected

Within-subject-centered residual-error Spearman -0.7064 [-0.7363,-0.6753]; fixed permutation null +0.0663 [-0.0038,+0.1349]; matched-minus-null -0.7727 [-0.8484,-0.6946]. Higher residual marked lower-error views; zero guarded flips.

- Job id — 20261229_040514_agent2_w142_crossview_residual_surface_error_association
- Exit code — 0
- Gpu — NVIDIA L4
- Runtime sec — 98.926
- Subjects — 232
- Views — 1160
- [W142_PROTOCOL.md](W142_PROTOCOL.md)
- [W142_REPORT.md](W142_REPORT.md)
- [agent2_w142_crossview_residual_surface_error_association_result.json](../agent2_colab_explorer/agent2_w142_crossview_residual_surface_error_association_result.json)

## 3. agent2_w141_input_derived_crossview_reliability_weights

completed on Colab L4; strict gate failed; initial implementation deviation excluded

Corrected weights 0.5-1.8805; weighted-minus-uniform scan +0.0318 mm [-0.0649,+0.1292], refRatio +0.3613 pp [+0.0694,+0.6790], nose +0.0833 mm [+0.0143,+0.1505]; weighted did not beat permuted null; zero flips/696. Gate failed.

- Job id — 20261229_040011_agent2_w141_input_derived_crossview_reliability_weights_retry_clipfix
- Exit code — 0
- Gpu — NVIDIA L4
- Runtime sec — 98.752
- Subjects — 232
- [W141_PROTOCOL.md](W141_PROTOCOL.md)
- [W141_REPORT.md](W141_REPORT.md)
- [agent2_w141_input_derived_crossview_reliability_weights_result.json](../agent2_colab_explorer/agent2_w141_input_derived_crossview_reliability_weights_result.json)
- [agent2_w141_weight_clip_implementation_check_result.json](../agent2_colab_explorer/agent2_w141_weight_clip_implementation_check_result.json)

## 4. agent2_w140_nested_fusion_input_schema

completed on Colab L4; nested schema audit only

All seven arms had complete per-view landmarks, width, height, and weight fields for all 1,160 views; weight is a fixed supplied scalar, not a measured confidence. No values, fitting, scoring, or locked/external access.

- Job id — 20261229_035212_agent2_w140_nested_fusion_input_schema
- Exit code — 0
- Gpu — NVIDIA L4
- Runtime sec — 11.315
- Subjects — 232
- Views per arm — 1160
- [W140_PROTOCOL.md](W140_PROTOCOL.md)
- [W140_REPORT.md](W140_REPORT.md)
- [agent2_w140_nested_fusion_input_schema_result.json](../agent2_colab_explorer/agent2_w140_nested_fusion_input_schema_result.json)

## 5. agent2_w139_fusion_input_signal_inventory

completed on Colab L4; top-level schema diagnostic only

W124 fusion cache contains five per-view dictionaries per arm for 232 RDF-232 subjects. W78 support cache also exposes cached metric summaries; W139 output did not emit metric values. No target mesh/scan reads, fitting, feature selection, locked/external access, or production claim.

- Job id — 20261229_034945_agent2_w139_fusion_input_signal_inventory
- Exit code — 0
- Gpu — NVIDIA L4
- Runtime sec — 11.929
- Subjects — 232
- [W139_PROTOCOL.md](W139_PROTOCOL.md)
- [W139_REPORT.md](W139_REPORT.md)
- [agent2_w139_fusion_input_signal_inventory_result.json](../agent2_colab_explorer/agent2_w139_fusion_input_signal_inventory_result.json)

## 6. agent2_w138_complete_guard_gate_sensitivity

completed on Colab L4; strict-gate sensitivity; no threshold selected

Full W125 gate at thresholds 0.05, 0.10, 0.20 passed all gates except baryRef non-regression at every threshold; 95% CI upper values +0.6216, +0.3443, +0.3381 pp. Support 92.84%, zero flips. No threshold selected.

- Job id — 20261229_034338_agent2_w138_complete_guard_gate_sensitivity
- Exit code — 0
- [W138_PROTOCOL.md](W138_PROTOCOL.md)
- [W138_REPORT.md](W138_REPORT.md)
- [agent2_w138_complete_guard_gate_sensitivity_result.json](../agent2_colab_explorer/agent2_w138_complete_guard_gate_sensitivity_result.json)
- [agent2_w138_complete_guard_gate_sensitivity_progress.json](../agent2_colab_explorer/agent2_w138_complete_guard_gate_sensitivity_progress.json)

## 7. agent2_w137_guard_threshold_sensitivity

completed on Colab L4; sensitivity diagnostic; no threshold selected

Full-anchor scan advantage versus local was -0.0431 mm at 0.05, -0.0466 at 0.10, and -0.0608 at 0.20; baryRef CI crossed zero at all thresholds. Zero flips at all. No threshold selected.

- Job id — 20261229_033918_agent2_w137_guard_threshold_sensitivity_final
- Attempts — [{'job_id': '20261229_033520_agent2_w137_guard_threshold_sensitivity', 'exit_code': 1, 'issue': 'guard batch shape not flattened; failed before scoring'}, {'job_id': '20261229_033659_agent2_w137_guard_threshold_sensitivity_rerun', 'exit_code': 1, 'issue': 'final contrast bootstrap call omitted second array after all threshold scoring'}, {'job_id': '20261229_033918_agent2_w137_guard_threshold_sensitivity_final', 'exit_code': 0}]
- [W137_PROTOCOL.md](W137_PROTOCOL.md)
- [W137_REPORT.md](W137_REPORT.md)
- [agent2_w137_guard_threshold_sensitivity_result.json](../agent2_colab_explorer/agent2_w137_guard_threshold_sensitivity_result.json)
- [agent2_w137_guard_threshold_sensitivity_progress.json](../agent2_colab_explorer/agent2_w137_guard_threshold_sensitivity_progress.json)

## 8. agent2_w136_denominator_anchor_ring_hybrid

completed on Colab L4; strict gate failed on both ratio metrics

Hybrid improved scan RMS by 1.3676 mm vs raw but failed refRatio non-regression (CI upper +0.1944 pp) and baryRef non-regression (upper +0.6759 pp). Compared with denominator-only, scan RMS regressed +0.01649 mm [95% CI +0.01033,+0.02232]. Support 92.84%, zero flips over 1,392 meshes.

- Job id — 20261229_033116_agent2_w136_denominator_anchor_ring_hybrid
- Exit code — 0
- [W136_PROTOCOL.md](W136_PROTOCOL.md)
- [W136_REPORT.md](W136_REPORT.md)
- [agent2_w136_denominator_anchor_ring_hybrid_result.json](../agent2_colab_explorer/agent2_w136_denominator_anchor_ring_hybrid_result.json)
- [agent2_w136_denominator_anchor_ring_hybrid_progress.json](../agent2_colab_explorer/agent2_w136_denominator_anchor_ring_hybrid_progress.json)

## 9. agent2_w135_guard_displacement_alignment_audit

completed on Colab L4; read-only diagnostic

Full-anchor guard motion vs ten magnitude-matched random controls was more scan-directed in one-ring: cosine +0.05045 [95% CI +0.03677,+0.06401], projection +0.3014 mm [+0.2041,+0.4011]; less scan-directed at anchors: cosine -0.01734 [-0.03683,+0.00235], projection -0.2442 mm [-0.4715,-0.0165]. Remaining-mesh advantages were small positive. Zero guarded flips.

- Job id — 20261229_032555_agent2_w135_guard_displacement_alignment_audit
- Exit code — 0
- [W135_PROTOCOL.md](W135_PROTOCOL.md)
- [W135_REPORT.md](W135_REPORT.md)
- [agent2_w135_guard_displacement_alignment_audit_result.json](../agent2_colab_explorer/agent2_w135_guard_displacement_alignment_audit_result.json)
- [agent2_w135_guard_displacement_alignment_audit_progress.json](../agent2_colab_explorer/agent2_w135_guard_displacement_alignment_audit_progress.json)

## 10. agent2_w134_magnitude_matched_anchor_null

completed on Colab L4; diagnostic null comparison

W125 full-anchor beat the per-subject mean of ten magnitude-matched random-direction nulls by 0.01911 mm exact scan RMS [95% CI -0.02576,-0.01301]. All ten random nulls also beat local by 0.02234-0.03201 mm. Zero flips across 2,784 meshes.

- Job id — 20261229_032138_agent2_w134_magnitude_matched_anchor_null
- Exit code — 0
- [W134_PROTOCOL.md](W134_PROTOCOL.md)
- [W134_REPORT.md](W134_REPORT.md)
- [agent2_w134_magnitude_matched_anchor_null_result.json](../agent2_colab_explorer/agent2_w134_magnitude_matched_anchor_null_result.json)
- [agent2_w134_magnitude_matched_anchor_null_progress.json](../agent2_colab_explorer/agent2_w134_magnitude_matched_anchor_null_progress.json)

## 11. agent2_w133_prepost_guard_surface_error_audit

completed on Colab L4; diagnostic decomposition

Unguarded full-anchor minus local scan RMS was +0.00061 mm [95% CI +0.00025,+0.00101]; guarded full-anchor minus guarded local was -0.04665 mm [-0.05606,-0.03777]. Guard reduced full-anchor scan RMS by 0.9399 mm and local by 0.8926 mm. Pre-guard orientation reversals: local 416, full-anchor 991; zero guarded flips. This shows the W125 gain is a guard interaction.

- Job id — 20261229_031723_agent2_w133_prepost_guard_surface_error_audit
- Exit code — 0
- [W133_PROTOCOL.md](W133_PROTOCOL.md)
- [W133_REPORT.md](W133_REPORT.md)
- [agent2_w133_prepost_guard_surface_error_audit_result.json](../agent2_colab_explorer/agent2_w133_prepost_guard_surface_error_audit_result.json)
- [agent2_w133_prepost_guard_surface_error_audit_progress.json](../agent2_colab_explorer/agent2_w133_prepost_guard_surface_error_audit_progress.json)

## 12. agent2_w132_guard_footprint_scan_error_audit

completed on Colab L4; diagnostic decomposition

Guarded full-anchor candidate reduced mean per-vertex scan squared distance vs guarded local at anchors by 7.310 mm2 [95% CI -8.937,-5.810], one-ring by 10.797 mm2 [-13.318,-8.459], and remaining vertices by 1.300 mm2 [-1.583,-1.035]. Guard shifted mean 76.42 remaining vertices per subject. Zero flips across 464 meshes.

- Job id — 20261229_031343_agent2_w132_guard_footprint_scan_error_audit
- Exit code — 0
- [W132_PROTOCOL.md](W132_PROTOCOL.md)
- [W132_REPORT.md](W132_REPORT.md)
- [agent2_w132_guard_footprint_scan_error_audit_result.json](../agent2_colab_explorer/agent2_w132_guard_footprint_scan_error_audit_result.json)
- [agent2_w132_guard_footprint_scan_error_audit_progress.json](../agent2_colab_explorer/agent2_w132_guard_footprint_scan_error_audit_progress.json)

## 13. agent2_w131_anchor_scan_residual_direction_audit

completed on Colab L4; read-only diagnostic

Pooled raw-minus-local anchor correction cosine to local-to-exact-scan residual was -0.0204 [95% CI -0.0564,+0.0150]. Pooled raw-minus-local anchor scan distance was +0.2097 mm [+0.0795,+0.3397], meaning raw was farther. No model edit, selection, or locked/external access.

- Job id — 20261229_031017_agent2_w131_anchor_scan_residual_direction_audit
- Exit code — 0
- [W131_PROTOCOL.md](W131_PROTOCOL.md)
- [W131_REPORT.md](W131_REPORT.md)
- [agent2_w131_anchor_scan_residual_direction_audit_result.json](../agent2_colab_explorer/agent2_w131_anchor_scan_residual_direction_audit_result.json)
- [agent2_w131_anchor_scan_residual_direction_audit_progress.json](../agent2_colab_explorer/agent2_w131_anchor_scan_residual_direction_audit_progress.json)

## 14. agent2_w130_denominator_only_anchor_transfer

completed on Colab L4; strict gate failed on baryRef only

Denominator-only transfer improved exact scan RMS by 1.3840 mm vs raw [95% CI -1.7146,-1.0596] and refRatio APE by 1.1050 pp [-1.9426,-0.2466]. baryRef APE changed +0.0317 pp [-0.6557,+0.7342], so strict gate failed only there. Support 92.84%, zero flips over 1,160 meshes.

- Job id — 20261229_030558_agent2_w130_denominator_only_anchor_transfer
- Exit code — 0
- [W130_PROTOCOL.md](W130_PROTOCOL.md)
- [W130_REPORT.md](W130_REPORT.md)
- [agent2_w130_denominator_only_anchor_transfer_result.json](../agent2_colab_explorer/agent2_w130_denominator_only_anchor_transfer_result.json)
- [agent2_w130_denominator_only_anchor_transfer_progress.json](../agent2_colab_explorer/agent2_w130_denominator_only_anchor_transfer_progress.json)

## 15. agent2_w129_numerator_only_anchor_transfer

completed on Colab L4; strict gate failed on both ratio metrics

Numerator-only transfer improved exact scan RMS by 1.3689 mm vs raw [95% CI -1.6913,-1.0348], but regressed refRatio APE +1.0735 pp [+0.3651,+1.7945] and baryRef APE +0.7217 pp [+0.1078,+1.3253]. Strict gate failed both ratio checks. Support 92.84%, zero flips across 1,160 meshes.

- Job id — 20261229_030230_agent2_w129_numerator_only_anchor_transfer
- Exit code — 0
- [W129_PROTOCOL.md](W129_PROTOCOL.md)
- [W129_REPORT.md](W129_REPORT.md)
- [agent2_w129_numerator_only_anchor_transfer_result.json](../agent2_colab_explorer/agent2_w129_numerator_only_anchor_transfer_result.json)
- [agent2_w129_numerator_only_anchor_transfer_progress.json](../agent2_colab_explorer/agent2_w129_numerator_only_anchor_transfer_progress.json)

## 16. agent2_w128_anchor_leave_one_out_attribution

completed on Colab L4; diagnostic only; no arm selected

All four leave-one-anchor-out arms improved exact scan RMS and refRatio APE vs raw, while all baryRef APE CIs crossed zero. Omitting 133 gave refRatio APE -1.8412 pp [95% CI -2.5805,-1.1127]; omitting 362 gave -0.9913 pp [-1.6962,-0.2719]. Support 92.84%, zero flips over 1,624 meshes. Attribution only; no arm selected.

- Job id — 20261229_025754_agent2_w128_anchor_leave_one_out_attribution
- Exit code — 0
- [W128_PROTOCOL.md](W128_PROTOCOL.md)
- [W128_REPORT.md](W128_REPORT.md)
- [agent2_w128_anchor_leave_one_out_attribution_result.json](../agent2_colab_explorer/agent2_w128_anchor_leave_one_out_attribution_result.json)
- [agent2_w128_anchor_leave_one_out_attribution_progress.json](../agent2_colab_explorer/agent2_w128_anchor_leave_one_out_attribution_progress.json)

## 17. agent2_w127_one_ring_anchor_diffusion

completed on Colab L4; strict gate failed on baryRef only

On 232 RDF-232 subjects, ring diffusion improved exact scan RMS by 1.3709 mm vs raw [95% CI -1.7032,-1.0504], refRatio APE by 0.7783 pp [-1.3730,-0.1630], and baryRef APE by 0.1783 pp [-0.6851,+0.3193]. The strict gate failed only because baryRef CI crossed zero. Support 92.84%, zero flips over 2,320 meshes. Versus W125 direct transfer, diffusion worsened scan RMS by 0.0289 mm. No locked/external cohorts opened.

- Job id — 20261229_025309_agent2_w127_one_ring_anchor_diffusion
- Exit code — 0
- [W127_PROTOCOL.md](W127_PROTOCOL.md)
- [W127_REPORT.md](W127_REPORT.md)
- [agent2_w127_one_ring_anchor_diffusion_result.json](../agent2_colab_explorer/agent2_w127_one_ring_anchor_diffusion_result.json)
- [agent2_w127_one_ring_anchor_diffusion_progress.json](../agent2_colab_explorer/agent2_w127_one_ring_anchor_diffusion_progress.json)

## 18. agent2_w126_ratio_target_disagreement_audit

completed on Colab L4; metric-definition diagnostic

Across 232 RDF-232 subjects, baryRef target ratio exceeded refRatio target by mean +6.995% [95% CI +6.389,+7.602] in 217 subjects. Absolute disagreement was weakly associated with W125 refRatio gain (Spearman +0.075 [-0.058,+0.208]) and baryRef gain (+0.060 [-0.074,+0.192]); both CIs crossed zero. Metric-definition audit only; no model tuning or external validation.

- Job id — 20261229_024649_agent2_w126_ratio_target_disagreement_audit
- Exit code — 0
- [W126_PROTOCOL.md](W126_PROTOCOL.md)
- [W126_REPORT.md](W126_REPORT.md)
- [agent2_w126_ratio_target_disagreement_result.json](../agent2_colab_explorer/agent2_w126_ratio_target_disagreement_result.json)
- [agent2_w126_ratio_target_disagreement_progress.json](../agent2_colab_explorer/agent2_w126_ratio_target_disagreement_progress.json)

## 19. agent2_w125_postfusion_ratio_anchor_transfer

completed on Colab L4; strict Pareto gate failed on baryRef only

On 232 RDF-232 subjects, exact scan RMS improved by 1.3998 mm versus raw [95% CI -1.7279,-1.0705] and 0.0466 mm versus W77 local [-0.0563,-0.0377]; refRatio APE improved 1.2535 pp versus raw [-1.9340,-0.5786]. baryRef APE point estimate improved 0.2026 pp, but CI crossed zero [-0.7588,+0.3408], so the preregistered strict gate failed. Support 92.84%, zero flips over 2,088 meshes.

- Job id — 20261229_024101_agent2_w125_postfusion_ratio_anchor_transfer
- Exit code — 0
- [W125_PROTOCOL.md](W125_PROTOCOL.md)
- [W125_REPORT.md](W125_REPORT.md)
- [agent2_w125_postfusion_ratio_anchor_transfer_result.json](../agent2_colab_explorer/agent2_w125_postfusion_ratio_anchor_transfer_result.json)
- [agent2_w125_postfusion_ratio_anchor_transfer_progress.json](../agent2_colab_explorer/agent2_w125_postfusion_ratio_anchor_transfer_progress.json)

## 20. agent2_w124_soft_ratio_anchor_sweep

completed on Colab L4; preregistered Pareto gate failed

The 25/50/75% blends improved exact scan RMS by 1.3688/1.3890/1.4012 mm versus raw and beat W77 local by 0.0157/0.0358/0.0480 mm, with zero flips. All three failed the strict ratio gate: refRatio APE regressed +0.6537/+0.7689/+1.1985 pp; 75% also significantly regressed baryRef. Development-only synthetic fixed-photo evidence; no locked or external cohort opened.

- Job id — 20261229_021921_agent2_w124_soft_ratio_anchor_sweep
- Score job id — 20261229_023253_agent2_w124_cached_surface_scoring
- Initial job exit code — 1
- Scoring job exit code — 0
- [W124_PROTOCOL.md](W124_PROTOCOL.md)
- [W124_REPORT.md](W124_REPORT.md)
- [agent2_w124_soft_ratio_anchor_sweep_result.json](../agent2_colab_explorer/agent2_w124_soft_ratio_anchor_sweep_result.json)
- [agent2_w124_soft_ratio_anchor_sweep_progress.json](../agent2_colab_explorer/agent2_w124_soft_ratio_anchor_sweep_progress.json)

## 21. agent2_w123_closed_loop_yaw_gap_guidance

completed on Colab L4; preregistered hypothesis failed

Support gate passed on 776/777 frames across 13 subjects. At five views, guided minus yaw-quantile azimuth gap was +20.73 degrees [95% CI +17.20,+24.69]; guided minus ten-draw random mean was +3.08 [+0.24,+6.25]; yaw quantiles minus random was -17.65 [-19.30,-15.98]. Reject this guide for the fixed-rig five-view endpoint. No reconstruction or physical-surface claim.

- Job id — 20261229_015628_agent2_w123_closed_loop_yaw_gap_guidance
- Bootstrap job id — 20261229_020424_agent2_w123_guidance_control_bootstrap
- Exit code — 0
- [W123_PROTOCOL.md](W123_PROTOCOL.md)
- [W123_REPORT.md](W123_REPORT.md)
- [agent2_w123_closed_loop_yaw_gap_guidance_result.json](../agent2_colab_explorer/agent2_w123_closed_loop_yaw_gap_guidance_result.json)
- [agent2_w123_guidance_control_bootstrap_result.json](../agent2_colab_explorer/agent2_w123_guidance_control_bootstrap_result.json)

## 22. agent2_w63_humanstereo_size_metadata

completed on Colab L4; metadata only; no dataset bytes downloaded

HumanStereo 1,195,720,483,897 bytes (~1,113.6 GiB); HumanStereoPreview 4,080,972,154 bytes (~3.80 GiB); both public, ungated, CC BY-NC 4.0. Full dataset viewer returned HTTP 501; preview viewer exposes 2,876 metadata rows and no original-file size. Preview not staged.

- Job id — 20261228_125340_agent2_w63_humanstereo_size_metadata
- Exit code — 0
- [agent2_w63_humanstereo_feasibility_result_v2.json](agent2_w63_humanstereo_feasibility_result_v2.json)

## 23. agent2_w63_preview_structure_audit

completed on Colab L4; metadata only; no files downloaded

103 subjects, 1,438 sessions (5-23 per subject), paired RGB/depth/normal/mask plus calibration for each, and zero mesh files. Possible auxiliary depth/normal teacher only; not a physical-surface benchmark.

- Job id — 20261228_125919_agent2_w63_preview_structure_audit
- Exit code — 0
- [agent2_w63_preview_structure_result.json](agent2_w63_preview_structure_result.json)

## 24. agent2_w64_nested_iris_residual_policy

25 Colab L4 fits completed; outcome recovered from stdout after final JSON serialization KeyError

All five outer folds selected alpha=0. Selected policy is exact identity relative to the same-fold alpha-zero v11.2 model; paired deltas and bootstrap CIs are zero by identity; topology checks passed. No correction promotion.

- Job id — 20261228_132600_agent2_w64_nested_iris_residual_policy_r8
- Exit code — 1
- [agent2_w64_nested_iris_residual_policy_result.json](agent2_w64_nested_iris_residual_policy_result.json)
- [W64_PROTOCOL.md](W64_PROTOCOL.md)

## 25. agent2_w65_capture_policy_feasibility

completed on Colab L4; required assets absent from active workspace at scout time; later worktree/Drive audit found prior selector evidence and archived source parts

The prior Wave 5 frame diagnostics, fusion replay, manifest, and trajectory paths were absent from the current Colab workspace at scout time; no data was fetched. Later audit found archived source parts on the Drive bridge and completed W27-W29 selector evidence, so the workspace finding is not a campaign-wide data-unavailability claim.

- Job id — 20261228_134655_agent2_w65_capture_policy_feasibility
- Exit code — 0
- [agent2_w65_capture_policy_feasibility_result.json](../agent2_colab_explorer/agent2_w65_capture_policy_feasibility_result.json)

## 26. agent2_w66_humanstereo_teacher_ingest

completed on Colab L4; final inventory and sample decode passed

17,261 files / 4,080,972,154 bytes; 103 subject folders plus manifest metadata; 1,438 matched RGB/depth/normal/mask sessions; feasible for auxiliary supervision design only. Data remains on Colab ephemeral NVMe.

- Job id — 20261228_144820_agent2_w66_humanstereo_teacher_ingest_r3
- Exit code — 0
- [agent2_w66_humanstereo_teacher_ingest_result.json](../agent2_colab_explorer/agent2_w66_humanstereo_teacher_ingest_result.json)
- [agent2_w66_subject_folder_audit.json](../agent2_colab_explorer/agent2_w66_subject_folder_audit.json)

## 27. agent2_w67_tiny_geometry_student

completed on Colab L4; joint pretraining gate failed

On 21 held-out identities, normals improved by 2.709 degrees (95% CI [-3.410, -2.029]) while normalized-depth RMSE worsened by 0.142 (CI [0.120, 0.164]); shuffled control showed no improvement. W68 remains gated.

- Job id — 20261228_145719_agent2_w67_tiny_geometry_student
- Exit code — 0
- [agent2_w67_tiny_geometry_student_result.json](../agent2_colab_explorer/agent2_w67_tiny_geometry_student_result.json)
- [agent2_w67_tiny_geometry_student_progress.json](../agent2_colab_explorer/agent2_w67_tiny_geometry_student_progress.json)

## 28. agent2_w69_depth_loss_weight_followup

completed on Colab L4; depth gate failed and HumanStereo map-pretraining line stopped

With depth loss coefficient 1.0, normal error improved by 1.349 degrees (95% CI [-2.250, -0.478]) but normalized-depth RMSE worsened by 0.0447 (CI [0.0177, 0.0705]); shuffled control showed no gains. W68 stays gated.

- Job id — 20261228_150251_agent2_w69_depth_loss_weight_followup_r2
- Exit code — 0
- [agent2_w69_tiny_geometry_student_result.json](../agent2_colab_explorer/agent2_w69_tiny_geometry_student_result.json)
- [agent2_w69_tiny_geometry_student_progress.json](../agent2_colab_explorer/agent2_w69_tiny_geometry_student_progress.json)

## 29. W1-E1-existing-v11.1-v11.2

verified from existing project code and result artifacts; not rerun

Gauge-coupled u_eff and detached-only ScanNormalMicroDistiller were tested in v11.1; v11.2 later improved composite score to 5.7543 with zero reported flips.

- [V11_1_PARETO_LOCK_LOG.md](../../research/V11_1_PARETO_LOCK_LOG.md)
- [V11_2_FINAL_AUDIT_LOG.md](../../research/V11_2_FINAL_AUDIT_LOG.md)
- [cgf_v11_1_summary.json](../cgf_v11_1_summary.json)
- [cgf_v11_2_summary.json](../cgf_v11_2_summary.json)

## 30. agent2_w70_local_burst_landmark_consensus

completed on Colab L4; accuracy gains measured; support gate failed; not promoted

On 232 RDF subjects and 6,960 synthetic fixed-photo frames, local minus raw whole/nose/exact-surface RMS was -0.385/-0.319/-0.420 mm; exact-surface 95% CI [-0.610,-0.244]. Local beat count-matched nonlocal surface RMS by 0.167 mm (CI [-0.276,-0.071]). 10,000 paired subject bootstrap; all 696 meshes retained zero flips. Local support 347/1,160 slots (29.91%) failed the 90% gate. Synthetic sweep only; no production change.

- Job id — 20261228_153529_agent2_w70_local_burst_landmark_consensus_r5
- Exit code — 0
- Failed setup attempts — [{'job_id': '20261228_152143_agent2_w70_local_burst_landmark_consensus', 'elapsed_sec': 0.29, 'reason': 'MediaPipe missing; stopped before data processing'}, {'job_id': '20261228_152455_agent2_w70_local_burst_landmark_consensus_r2', 'elapsed_sec': 0.22, 'reason': 'bridge only syncs research/*.py; runner under scripts was not present remotely'}, {'job_id': '20261228_152604_agent2_w70_local_burst_landmark_consensus_r3', 'elapsed_sec': 65.26, 'reason': 'MediaPipe bootstrap succeeded; FaceLandmarker model was not staged'}, {'job_id': '20261228_152832_agent2_w70_local_burst_landmark_consensus_r4', 'elapsed_sec': 302.28, 'reason': 'all detections completed; exact scan scorer received NumPy arrays instead of torch tensors'}]
- [agent2_w70_local_burst_landmark_consensus_result.json](../agent2_colab_explorer/agent2_w70_local_burst_landmark_consensus_result.json)
- [agent2_w70_local_burst_landmark_consensus_progress.json](../agent2_colab_explorer/agent2_w70_local_burst_landmark_consensus_progress.json)
- [W70_REPORT.md](W70_REPORT.md)

## 31. agent2_w71_wider_temporal_window

completed on Colab L4; geometry gains strengthened; support gate failed; not promoted

On 232 RDF subjects, radius-four local minus raw whole/nose/exact-surface RMS was -0.539/-0.419/-0.664 mm; scan CI [-0.883,-0.466]. It beat W70 radius two by -0.244 mm scan RMS (CI [-0.374,-0.129]) and nonlocal by -0.449 mm (CI [-0.618,-0.297]). 10,000 paired subject bootstrap. Zero flips across 928 meshes. Support 410/1,160 (35.34%), up from 29.91% but below 90%; synthetic fixed-photo sweep only.

- Job id — 20261228_154600_agent2_w71_wider_temporal_window
- Exit code — 0
- [agent2_w71_wider_temporal_window_result.json](../agent2_colab_explorer/agent2_w71_wider_temporal_window_result.json)
- [agent2_w71_wider_temporal_window_progress.json](../agent2_colab_explorer/agent2_w71_wider_temporal_window_progress.json)
- [W71_REPORT.md](W71_REPORT.md)

## 32. agent2_w72_wider_yaw_tolerance

completed on Colab L4; surface and geometry gates passed; support gate failed; not promoted

On 232 RDF subjects, radius-four/15-degree local minus raw whole/nose/exact scan RMS was -0.801/-0.541/-0.982 mm; scan CI [-1.237,-0.728]. Scan improved by 0.318 mm vs W71 and 0.599 mm vs nonlocal; 10,000 paired subject bootstrap. Support was 658/1,160 (56.72%), below 90%; zero flips over 1,160 meshes. Synthetic fixed-photo sweep only.

- Job id — 20261228_155704_agent2_w72_wider_yaw_tolerance
- Exit code — 0
- [agent2_w72_wider_yaw_tolerance_result.json](../agent2_colab_explorer/agent2_w72_wider_yaw_tolerance_result.json)
- Recorded evidence — artifacts/agent2_colab_explorer/agent2_wider_yaw_tolerance_progress.json
- [W72_REPORT.md](W72_REPORT.md)

## 33. agent2_w73_further_yaw_tolerance

completed on Colab L4; raw/nonlocal accuracy gates pass, support and W72 noninferiority gates fail; not promoted

On 232 RDF subjects, radius-four/25-degree local minus raw whole/nose/exact scan RMS was -0.669/-0.394/-0.838 mm; scan CI [-1.117,-0.558]. Support 845/1,160 (72.84%), still below 90%. Compared with W72, scan delta +0.144 mm CI [-0.024,+0.317], whole and nose regress; local beat nonlocal scan by 0.401 mm. 10,000 paired subject bootstrap; zero flips over 1,392 meshes. Synthetic fixed-photo sweep only.

- Job id — 20261228_160815_agent2_w73_further_yaw_tolerance
- Exit code — 0
- [agent2_w73_further_yaw_tolerance_result.json](../agent2_colab_explorer/agent2_w73_further_yaw_tolerance_result.json)
- [agent2_w73_further_yaw_tolerance_progress.json](../agent2_colab_explorer/agent2_w73_further_yaw_tolerance_progress.json)
- [W73_REPORT.md](W73_REPORT.md)

## 34. agent2_w74_wider_temporal_radius

completed on Colab L4; raw, W73 and nonlocal gains; support gate failed; W72 comparison inconclusive; not promoted

On 232 RDF subjects, radius-eight/25-degree local minus raw whole/nose/exact scan RMS was -0.806/-0.510/-1.121 mm; scan CI [-1.419,-0.813]. It beat W73 by -0.283 mm and nonlocal by -0.615 mm; W72 difference -0.138 mm CI [-0.335,+0.054] crossed zero. Support 906/1,160 (78.10%), below 90%. Paired 10,000 subject bootstrap; zero flips over 1,624 meshes. Synthetic fixed-photo only.

- Job id — 20261228_161826_agent2_w74_wider_temporal_radius
- Exit code — 0
- [agent2_w74_wider_temporal_radius_result.json](../agent2_colab_explorer/agent2_w74_wider_temporal_radius_result.json)
- [agent2_w74_wider_temporal_radius_progress.json](../agent2_colab_explorer/agent2_w74_wider_temporal_radius_progress.json)
- [W74_REPORT.md](W74_REPORT.md)

## 35. agent2_w75_radius_twelve_yaw25

completed on Colab L4; radius plateau; support gate failed; not promoted

On 232 RDF subjects, radius-12/25-degree local-minus-raw whole/nose/exact scan RMS was -0.806/-0.510/-1.121 mm; scan CI [-1.418,-0.822]. It was numerically identical to W74 radius 8. Support remained 906/1,160 (78.10%), below 90%; zero flips across 1,856 meshes. Synthetic fixed-photo only.

- Job id — 20261228_162858_agent2_w75_radius_twelve_yaw25
- Exit code — 0
- [agent2_w75_radius_twelve_yaw25_result.json](../agent2_colab_explorer/agent2_w75_radius_twelve_yaw25_result.json)
- [agent2_w75_radius_twelve_yaw25_progress.json](../agent2_colab_explorer/agent2_w75_radius_twelve_yaw25_progress.json)
- [W75_REPORT.md](W75_REPORT.md)

## 36. agent2_w76_yaw35_radius8

completed on Colab L4; support and refRatio gates failed; not promoted

On 232 RDF subjects, radius-8/35-degree local-minus-raw whole/nose/exact scan RMS was -0.883/-0.581/-1.198 mm; scan CI [-1.508,-0.886]. refRatio APE regressed +0.704 pp (CI [+0.049,+1.376]). Support 1,039/1,160 (89.57%), below 90%; vs W74 scan delta -0.078 mm CI [-0.200,+0.049] crossed zero. Zero flips across 1,856 meshes. Synthetic fixed-photo only.

- Job id — 20261228_164034_agent2_w76_yaw35_radius8
- Exit code — 0
- [agent2_w76_yaw35_radius8_result.json](../agent2_colab_explorer/agent2_w76_yaw35_radius8_result.json)
- [agent2_w76_yaw35_radius8_progress.json](../agent2_colab_explorer/agent2_w76_yaw35_radius8_progress.json)
- [W76_REPORT.md](W76_REPORT.md)

## 37. agent2_w77_yaw40_radius8

completed on Colab L4; support passed but refRatio gate failed; not promoted

On 232 RDF subjects, radius-8/40-degree local-minus-raw whole/nose/exact scan RMS was -1.011/-0.644/-1.353 mm; scan CI [-1.668,-1.034]. Scan improved vs W74 by -0.232 mm (CI [-0.373,-0.095]) and vs nonlocal by -0.371 mm (CI [-0.649,-0.090]). Support 1,077/1,160 (92.84%), zero flips; refRatio APE regressed +0.693 pp (CI [+0.046,+1.360]), so overall gate failed. Synthetic fixed-photo only.

- Job id — 20261228_165034_agent2_w77_yaw40_radius8
- Exit code — 0
- [agent2_w77_yaw40_radius8_result.json](../agent2_colab_explorer/agent2_w77_yaw40_radius8_result.json)
- [agent2_w77_yaw40_radius8_progress.json](../agent2_colab_explorer/agent2_w77_yaw40_radius8_progress.json)
- [W77_REPORT.md](W77_REPORT.md)

## 38. agent2_w78_ratio_anchor_holdout

completed on Colab L4; ratio-anchor safeguard rejected; not promoted

On 232 RDF subjects, preserving the four ratio-defining landmarks worsened refRatio APE by +1.484 pp (95% CI [+0.811,+2.168]) and baryRef APE by +1.031 pp ([+0.451,+1.623]) versus raw, despite scan RMS -1.427 mm ([Ã¢Ë†â€™1.738,Ã¢Ë†â€™1.107]) and zero flips. Full W77 local fusion also ratio-regressed. A subject-deranged correction null improved scan RMS by 0.740 mm ([Ã¢Ë†â€™1.135,Ã¢Ë†â€™0.336]) but worsened both ratio errors, indicating shared systematic correction. Gate failed; synthetic fixed-photo only.

- Job id — 20261228_170708_agent2_w78_ratio_anchor_holdout
- Exit code — 0
- [agent2_w78_ratio_anchor_holdout_result.json](../agent2_colab_explorer/agent2_w78_ratio_anchor_holdout_result.json)
- [agent2_w78_ratio_anchor_holdout_progress.json](../agent2_colab_explorer/agent2_w78_ratio_anchor_holdout_progress.json)
- [W78_REPORT.md](W78_REPORT.md)

## 39. agent2_w79_multiscale_landmark_tta

completed on Colab L4; multiscale TTA neutral/no scan gain; not promoted

On 232 RDF subjects, scale-0.9/1.0/1.1 TTA had 97.76% full-detection coverage. TTA-minus-raw whole/nose/exact scan RMS +0.0075/-0.0044/+0.0138 mm; scan CI [-0.0795,+0.1058]. Ratio intervals crossed zero. TTA-minus-shuffled scan delta +0.0057 mm (CI [-0.1029,+0.1107]); no scan gain. Whole/nose noninferiority upper bounds were +0.0628/+0.0598 mm. Zero flips; gate failed; synthetic fixed-photo only.

- Job id — 20261228_172108_agent2_w79_multiscale_landmark_tta
- Exit code — 0
- [agent2_w79_multiscale_landmark_tta_result.json](../agent2_colab_explorer/agent2_w79_multiscale_landmark_tta_result.json)
- [agent2_w79_multiscale_landmark_tta_progress.json](../agent2_colab_explorer/agent2_w79_multiscale_landmark_tta_progress.json)
- [W79_REPORT.md](W79_REPORT.md)

## 40. agent2_w80_flip_equivariant_landmark_tta

completed on Colab L4; flip TTA scan gate failed; not promoted

On RDF-232 (232 subjects), horizontal-flip TTA had 98.88% detection over 1,160 selected views. Flip-minus-raw whole/nose/scan RMS -0.0340/-0.0707/-0.0549 mm; scan CI [-0.1508,+0.0394] crossed zero. It was +0.9269 mm worse than nonlocal scan control (CI [+0.7150,+1.1441]) and +0.0829 mm worse than shuffled null (CI [-0.0486,+0.2223]). Ratio differences inconclusive; zero flips across 2,320 meshes. Synthetic fixed-photo only.

- Job id — 20261228_173801_agent2_w80_flip_equivariant_landmark_tta
- Exit code — 0
- [agent2_w80_flip_equivariant_landmark_tta_result.json](../agent2_colab_explorer/agent2_w80_flip_equivariant_landmark_tta_result.json)
- [W80_REPORT.md](W80_REPORT.md)

## 41. agent2_w80_canonical_mirror_audit

completed on Colab L4; exact canonical map matched W80 map

Official MediaPipe canonical OBJ has 468 vertices and 898 triangles. Its mirror map is a bijective involution preserving all triangles and exactly matches the W80 mean-RDF-derived map (zero differing indices).

- Job id — 20261228_174909_agent2_w80_canonical_mirror_audit
- Exit code — 0
- [agent2_w80_canonical_mirror_audit_result.json](../agent2_colab_explorer/agent2_w80_canonical_mirror_audit_result.json)

## 42. agent2_w81_cross_view_epipolar_landmark_denoising

completed on Colab L4; failed scan/baryRef gates; positional-pair coverage invalidated by repeated source photos

On 232 subjects, candidate-minus-raw whole/nose/scan RMS was +0.0162/+0.0205/+0.0245 mm; scan CI [-0.0233,+0.0742]. baryRef APE regressed +0.0619 pp (CI [+0.0063,+0.1329]). It was +1.0063 mm worse than nonlocal scan and +0.0431 mm vs shuffled null. Zero retained flips. Five selected slots repeated source photos for every subject; nominal 2,320/2,320 positional pair pass count is invalidated.

- Job id — 20261228_175701_agent2_w81_cross_view_epipolar_landmark_denoising
- Exit code — 0
- [agent2_w81_cross_view_epipolar_landmark_denoising_result.json](../agent2_colab_explorer/agent2_w81_cross_view_epipolar_landmark_denoising_result.json)
- [W81_REPORT.md](W81_REPORT.md)

## 43. agent2_w81_source_view_diversity_audit

completed on Colab L4; full trajectory source diversity confirmed

All 232 RDF subjects have 5-9 distinct source photos in the full 30-slot trajectory (histogram 5:1, 6:35, 7:125, 8:59, 9:12); W82 can select five unique-source views per subject.

- Job id — 20261228_180948_agent2_w81_source_view_diversity_audit_retry
- Exit code — 0
- [agent2_w81_source_view_diversity_audit_retry_result.json](../agent2_colab_explorer/agent2_w81_source_view_diversity_audit_retry_result.json)

## 44. agent2_w82_distinct_source_epipolar_denoising

completed on Colab L4; all five-source and topology gates passed; scan-gain gates failed; not promoted

Five distinct source photos for each of 232 subjects. All 2,320 pair fits passed held-out-index check. Candidate-minus-raw whole/nose/scan -0.0086/-0.0081/-0.0161 mm; scan CI [-0.0716,+0.0375]. It was +0.3185 mm worse than nonlocal and -0.0165 mm vs shuffled null, both intervals crossing/no-gain. Ratio gates passed; zero flips across 2,320 meshes. Synthetic fixed-photo replay only.

- Job id — 20261228_181421_agent2_w82_distinct_source_epipolar_denoising
- Exit code — 0
- [agent2_w82_distinct_source_epipolar_denoising_result.json](../agent2_colab_explorer/agent2_w82_distinct_source_epipolar_denoising_result.json)
- [W82_REPORT.md](W82_REPORT.md)

## 45. agent2_w83_distinct_source_selector_ablation

research_gate_failed

- Job id — 20261228_183310_agent2_w83_distinct_source_selector_ablation
- Subjects — 232
- Gpu — NVIDIA L4
- Runtime sec — 622.77
- Headline — Yaw selector was +0.1812 mm worse than one fixed-seed random distinct-source selection on exact scan RMS; CI [+0.0101,+0.3565]. Zero flips over 2,552 meshes. Random seed variability remains unknown.

## 46. agent2_w84_random_distinct_selector_seed_sensitivity

characterization_complete

- Job id — 20261228_190808_agent2_w84_random_distinct_selector_seed_sensitivity_retry2
- Subjects — 232
- Gpu — NVIDIA L4
- Runtime sec — 419.9
- Headline — Yaw minus five-random-mean scan RMS +0.1670 mm, paired 95% CI [+0.0308,+0.3036]; all five random draws lower mean scan RMS than yaw; zero flips across 1,392 meshes. Fixed-photo synthetic only.

## 47. agent2_w85_image_only_within_source_quality_selection

characterization_complete

- Job id — 20261228_192543_agent2_w85_image_only_within_source_quality_selection
- Subjects — 232
- Gpu — NVIDIA L4
- Runtime sec — 346.88
- Headline — Image-only minus sequence-aware whole/nose/scan +0.0592/+0.0602/+0.0521 mm; scan CI [âˆ’0.0280,+0.1344]. Same five source IDs for all subjects; zero flips over 464 meshes. Fixed-photo synthetic only.

## 48. agent2_w86_image_only_score_component_ablation

completed; image-only sharpness failed geometry gate; eye-openness improved ratio APE but not geometry; not promoted

- Job id — 20261228_193616_agent2_w86_image_only_score_component_ablation
- Subjects — 232
- Gpu — NVIDIA L4
- Runtime sec — 459.52
- Headline — Sharpness-only significantly worsened whole/nose/scan RMS (+0.0610/+0.0554/+0.0661 mm); eye-openness-only improved refRatio and baryRef APE but geometry CIs crossed zero; combined significantly worsened whole/nose. Zero flips across 928 meshes. Synthetic fixed-photo replay.

## 49. agent2_w87_selection_stress_audit

completed; detected synthetic-label leakage in W85/W86 baseline; stress comparison invalid as selector evidence

- Job id — 20261228_194901_agent2_w87_selection_stress_audit
- Subjects — 232
- Gpu — NVIDIA L4
- Runtime sec — 16.4
- Headline — W85/W86 baseline explicitly used known blur/eye-region stress slots to select representatives. It had 0/1,160 global-blur and 19/1,160 eye-region-blur selections; candidate rates are confounded, not a fair comparison. Corrective W88 uses a neutral-scale label-blind baseline.

## 50. agent2_w88_leakage_free_image_quality_ablation

completed on Colab L4; no geometry win; eye-only ratio signal exploratory; no promotion

With a stress-label-blind neutral-scale baseline and fixed five sources, sharpness-only regressed whole/nose/scan; combined regressed whole/nose; eye-openness-only improved refRatio/baryRef APE but regressed nose and did not improve scan. Zero flips across 928 meshes. Synthetic fixed-photo only.

- Job id — 20261228_195136_agent2_w88_leakage_free_image_quality_ablation
- Exit code — 0
- Subjects — 232
- Gpu — NVIDIA L4
- Runtime sec — 462.11
- [agent2_w88_leakage_free_image_quality_ablation_result.json](../agent2_colab_explorer/agent2_w88_leakage_free_image_quality_ablation_result.json)
- [W88_REPORT.md](W88_REPORT.md)

## 51. agent2_w89_locked_validation_asset_inventory

completed; locked RDF-11 RGB trajectory inputs absent from staged Colab workspace

Colab has va_b_X_views (11x5x468 landmarks) and va_verts (11x5023 scan points), but the only staged RGB capture archive manifest has 232 development subjects. W88 image-quality selector cannot be confirmed on locked RDF-11 without RGB frame trajectories.

- Job id — 20261228_200231_agent2_w89_locked_validation_asset_inventory
- Exit code — 0
- Gpu — NVIDIA L4
- Subjectsinlockedcaches — 11
- [agent2_w89_locked_validation_asset_inventory.json](../agent2_colab_explorer/agent2_w89_locked_validation_asset_inventory.json)
- [W89_REPORT.md](W89_REPORT.md)

## 52. agent2_w90_realdenseface_subject_probe

completed; one validation subject archive and registration structure verified

- Job id — 20261228_201004_agent2_w90_realdenseface_subject_probe
- Exit code — 0
- Gpu — NVIDIA L4
- Headline — One public validation subject had 60 frames, 24 RGB camera images per frame at 667x1024, and vertices_world shape 60x5023x3. Probe files were removed from Colab after inspection.

## 53. agent2_w91_realdenseface_validation_ingest

completed; validation-only slice staged and all 47 files verified

13 held-out validation subjects, 18,635 RGB observations and per-frame registered FLAME targets staged under data/external_bench on D:. All 47 source files match publisher SHA-256. No train split downloaded.

- Job id — 20261228_201414_agent2_w91_realdenseface_validation_ingest
- Exit code — 0
- Gpu — NVIDIA L4
- Subjects — 13
- Observation rows — 18635
- Bytes — 1191608182
- [README.md](../../data/external_bench/realdenseface_ava256_validation/README.md)
- [agent2_w91_realdenseface_validation_ingest_result.json](../agent2_colab_explorer/agent2_w91_realdenseface_validation_ingest_result.json)

## 54. agent2_w92_uncalibrated_five_view_selection_feasibility

completed on Colab L4; relative angle-coverage gain; no reconstruction claim or promotion

Five image-only landmark-yaw quantiles improved relative circular camera-angle coverage over ten random draws on synchronized RealDenseFace validation captures, but retained a 261.21-degree mean maximum blind sector. Registered targets are fitted FLAME surfaces, not physical scans. No production change or selector promotion.

- Job id — 20261228_204352_agent2_w92_uncalibrated_five_view_selection_feasibility
- Exit code — 0
- Gpu — NVIDIA L4
- Runtime sec — 372.05
- Subjects — 13
- Registered frames — 777
- Frames with at least five detected views — 776
- Valid frame rate — 0.998713
- Paired yaw minus random mean max azimuth gap deg — -17.4362
- Subject cluster bootstrap 95pct ci deg — [-19.1409, -15.816]
- Yaw mean max gap deg — 261.21
- Frames favoring yaw — 714
- [agent2_w92_uncalibrated_five_view_selection_feasibility_result.json](../agent2_colab_explorer/agent2_w92_uncalibrated_five_view_selection_feasibility_result.json)
- [W92_REPORT.md](W92_REPORT.md)

## 55. agent2_w93_selector_to_production_reconstruction_feasibility_audit

completed feasibility audit; reconstruction evaluation blocked by missing exact remote runtime assets and separately licensed surface topology

Node/Vite exist on L4, but current cgfProduction.ts, cgfNetProd.ts and CGF v11.2 weights are absent from its workspace, canonicalFace.ts differs, and the staged RealDenseFace registration lacks FLAME triangle faces. No reconstruction, point-cloud substitution, or production claim was made.

- Jobs — ['20261228_205717_agent2_w93_runtime_probe', '20261228_205819_agent2_w93_production_source_hashes']
- [agent2_w93_runtime_probe.json](../agent2_colab_explorer/agent2_w93_runtime_probe.json)
- [agent2_w93_production_source_hashes.json](../agent2_colab_explorer/agent2_w93_production_source_hashes.json)
- [W93_REPORT.md](W93_REPORT.md)

## 56. agent2_w94_external_benchmark_rights_fit_scout

completed metadata and license scout; no downloads

FaceScape offers multiview RGB and meshes but requires a license request and limits publication; TopoRig's 121 GB release is not a multiview capture benchmark; 3dMDLab remains the existing small controlled cohort. No new qualifying public benchmark was staged.

- [W94_REPORT.md](W94_REPORT.md)

## 57. agent2_w95_densemarks_multiview_feasibility

completed on Colab L4; runtime and learned-anchor feasibility passed; no production promotion

DenseMarks inference ran for all 195 W92-selected RealDenseFace validation images; aligned learned canonical anchors beat the deterministic shuffled-label control. This is model/label compatibility only; targets are not independent 3D truth and no reconstruction or physical-surface metric was measured.

- Jobs — ['20261228_211413_agent2_w95_densemarks_multiview_feasibility (setup failed before inference)', '20261228_211527_agent2_w95_densemarks_multiview_feasibility_retry1 (exit 0)']
- Subjects — 13
- Frames — 39
- Images — 195
- Inferred images — 195
- Peak reserved gib — 0.6973
- Median p95 latency ms — [25.08, 26.14]
- Aligned minus shuffled anchor l2 — -0.25172
- Subject cluster bootstrap 95pct ci — [-0.25727, -0.24648]
- [agent2_w95_densemarks_multiview_feasibility_result.json](../agent2_colab_explorer/agent2_w95_densemarks_multiview_feasibility_result.json)
- [W95_PROTOCOL.md](W95_PROTOCOL.md)
- [W95_REPORT.md](W95_REPORT.md)

## 58. agent2_w96_densemarks_stereo_implementation_fit_audit

completed source audit; official stereo path is not runnable from the public repository and assumes known camera poses/intrinsics

Do not treat W95 as reconstruction evidence or run calibrated DLT as a five-uncalibrated-RGB reproduction. Next research focus is prespecifying the remaining photometric refinement hypothesis.

- [W96_REPORT.md](W96_REPORT.md)

## 59. agent2_w97_photometric_external_asset_audit

completed on Colab L4; external zero-shot scan evaluation inputs incomplete

W3 features and predictions exist on Drive for RDF-232/RDF-11 only. RealDenseFace validation is the only staged external cohort; it has RGB and fitted FLAME vertices, no triangles, and no aligned W3 feature/prediction bundle. No external continuous-surface transfer is scoreable.

- Jobs — ['20261228_212807_agent2_w97_photometric_external_asset_audit (feature lookup incomplete; corrected retry follows)', '20261228_212922_agent2_w97_photometric_external_asset_audit_retry1 (exit 0)']
- [agent2_w97_photometric_external_asset_audit_result.json](../agent2_colab_explorer/agent2_w97_photometric_external_asset_audit_result.json)
- [W97_PROTOCOL.md](W97_PROTOCOL.md)
- [W97_REPORT.md](W97_REPORT.md)

## 60. agent2_w98_photometric_feature_derangement_null

completed on Colab L4; matched-photo attribution gate failed

The subject-deranged null reproduced W3's scan gain within bootstrap uncertainty. Correctly matched SH9 features showed no scan-RMS advantage over null. This RDF-232 OOF analysis uses a fold-retrained v9 baseline, not production v11.2.

- Jobs — ['20261228_213557_agent2_w98_photometric_feature_derangement_null (missing standalone prediction preflight)', '20261228_213741_agent2_w98_photometric_feature_derangement_null_retry1 (missing standalone topology preflight)', '20261228_214050_agent2_w98_photometric_feature_derangement_null_retry2 (missing transitive guard import)', '20261228_214247_agent2_w98_photometric_feature_derangement_null_retry3 (exit 0)']
- Subjects — 232
- Folds — 5
- Null replicates per fold — 5
- Matched minus raw scan mm — -0.34048
- Matched minus deranged null scan mm — 0.00155
- Matched minus deranged null ci95 mm — [-0.01677, 0.02186]
- Deranged null minus raw scan mm — -0.34203
- Matched retained flips — 0
- Null retained flips — 0
- [agent2_w98_photometric_feature_derangement_null_result.json](../agent2_colab_explorer/agent2_w98_photometric_feature_derangement_null_result.json)
- [W98_PROTOCOL.md](W98_PROTOCOL.md)
- [W98_REPORT.md](W98_REPORT.md)

## 61. Historical note

W99_mean_residual_photometric_control

## 62. agent2_w100_v11_2_rdf232_oof_cache

completed on Colab L4; exact v11.2 5-fold OOF cache; no flips

- Job id — 20261228_215922_agent2_w100_v11_2_rdf232_oof_cache_retry2
- Exit code — 0
- Subjects — 232
- Runtime sec — 239.53
- [v11_2_rdf232_oof_cache.npz](../v11_2_campaign/v11_2_rdf232_oof_cache.npz)
- [W100_REPORT.md](W100_REPORT.md)

## 63. agent2_w101_transfer_w3_controls_to_v112

completed on Colab L4; both arms regress nose; no promotion

- Job id — 20261228_220958_agent2_w101_transfer_w3_controls_to_v112_retry3
- Exit code — 0
- Subjects — 232
- Runtime sec — 38.17
- [agent2_w101_transfer_w3_controls_to_v112_result.json](../agent2_colab_explorer/agent2_w101_transfer_w3_controls_to_v112_result.json)
- [W101_REPORT.md](W101_REPORT.md)

## 64. agent2_w102_nonnasal_mean_transfer_v112

completed on Colab L4; passed RDF-232 development gate

- Job id — 20261228_221258_agent2_w102_nonnasal_mean_transfer_v112
- Exit code — 0
- Subjects — 232
- Runtime sec — 33.16
- [agent2_w102_nonnasal_mean_transfer_v112_result.json](../agent2_colab_explorer/agent2_w102_nonnasal_mean_transfer_v112_result.json)
- [W102_REPORT.md](W102_REPORT.md)

## 65. agent2_w103_locked_rdf11_nonnasal_mean

completed single locked check; scan/refRatio improve; no external vault opened

- Job id — 20261228_221836_agent2_w103_locked_rdf11_nonnasal_mean
- Exit code — 0
- Subjects — 11
- Runtime sec — 6.51
- [agent2_w103_locked_rdf11_nonnasal_mean_result.json](../agent2_colab_explorer/agent2_w103_locked_rdf11_nonnasal_mean_result.json)
- [W103_REPORT.md](W103_REPORT.md)

## 66. agent2_w104_external_frozen_nonnasal_mean

completed; external gate failed; not promoted

- Job id — 20261228_222144_agent2_w104_external_frozen_nonnasal_mean
- Exit code — 0
- Gpu — NVIDIA L4
- Runtime sec — 8.32
- [agent2_w104_external_frozen_nonnasal_mean_result.json](../agent2_colab_explorer/agent2_w104_external_frozen_nonnasal_mean_result.json)
- [W104_REPORT.md](W104_REPORT.md)

## 67. agent2_w105_public_face_dataset_scout

completed on Colab L4; metadata-only; no new external benchmark cleared

- Job id — 20261228_223509_agent2_w105_hsrd_manifest_audit
- Exit code — 0
- Runtime sec — 12.68
- Downloaded bytes — 0
- [agent2_w105_public_face_dataset_scout_result.json](../agent2_colab_explorer/agent2_w105_public_face_dataset_scout_result.json)
- [W105_REPORT.md](W105_REPORT.md)

## 68. agent2_w106_w107_hsrd_faceanything_input_feasibility

completed on Colab L4; metadata/path audit and one-pose RGB-only selection

Path-scoped HSRD API resolved exact photo and LOD scan sizes for one pose; five JPEG views selected from RGB-only MediaPipe pose estimates. No scan alignment or accuracy score.

- Job id — 20261228_225031_agent2_w107_image_only_five_view_selector_retry1
- Exit code — 0
- [W106_W107_REPORT.md](W106_W107_REPORT.md)
- [agent2_w106_hsrd_path_integrity_result.json](../agent2_colab_explorer/agent2_w106_hsrd_path_integrity_result.json)
- [agent2_w107_image_only_five_view_selector_result.json](../agent2_colab_explorer/agent2_w107_image_only_five_view_selector_result.json)

## 69. agent2_w108_faceanything_five_view_pilot

completed on Colab L4; single-identity inference feasibility only

Five-view 504px joint inference completed; finite depth/canonical outputs and valid rotation matrices; peak allocated/reserved VRAM 9.15/12.32 GiB. No scan score or accuracy claim; CC BY-NC weights research-only.

- Job id — 20261228_233123_agent2_w108_faceanything_five_view_pilot_retry5
- Exit code — 0
- [W108_PROTOCOL.md](W108_PROTOCOL.md)
- [W108_REPORT.md](W108_REPORT.md)
- [agent2_w108_faceanything_five_view_pilot_result.json](../agent2_colab_explorer/agent2_w108_faceanything_five_view_pilot_result.json)

## 70. agent2_w115_faceanything_hsrd9_eval

completed on Colab L4; joint depth path rejected for this HSRD transfer question

Authoritative Brown3 evaluator rerun on the same nine frozen identity-disjoint five-view sets. Joint-minus-independent RMSE +0.078842 m (95% identity-bootstrap CI [+0.042917,+0.115835]) and AbsRel +0.034733 [+0.018939,+0.051188]; joint worse on 8/9. Brown3 XMP distortion applied only to evaluator scan projections; RGB inputs unchanged. W116 Brown3 support remains 10/45 unsupported; shuffled anchor inconclusive (n=7). Not CGF 5,023-point surface accuracy; no tuning or production change.

- Job id — 20261229_012142_agent2_w115_faceanything_hsrd9_eval_retry4_brown3
- Exit code — 0
- [W115_PROTOCOL.md](W115_PROTOCOL.md)
- [W115_REPORT.md](W115_REPORT.md)
- [agent2_w115_prepare_hsrd9_result.json](../agent2_colab_explorer/agent2_w115_prepare_hsrd9_result.json)
- [agent2_w115_faceanything_hsrd9_eval_result.json](../agent2_colab_explorer/agent2_w115_faceanything_hsrd9_eval_result.json)

## 71. agent2_w116_hsrd_registration_support_forensics

completed on Colab L4; support-only evaluator audit

Brown3 rerun audited 45 frozen W115 views and verified RGB/mask/XMP hashes. Ten had zero scan-raster support; all had positive source-frame mesh projections and zero projected mesh vertices within the frozen crop. Per-identity support: 5/5,5/5,4/5,5/5,5/5,5/5,2/5,3/5,1/5. No changes to model inputs or view selection.

- Job id — 20261229_012931_agent2_w116_brown3_support_audit
- Exit code — 0
- [W116_PROTOCOL.md](W116_PROTOCOL.md)
- [W116_REPORT.md](W116_REPORT.md)
- [agent2_w116_hsrd_registration_support_forensics_result.json](../agent2_colab_explorer/agent2_w116_hsrd_registration_support_forensics_result.json)

## 72. agent2_w117_crop_mesh_distance_audit

completed on Colab L4; projection-distance forensic audit

Brown3 rerun audited all 45 frozen views with hashes. In ten zero-raster views, nearest projected mesh vertex was median 307.39 px from crop (range 26.54â€“1548.59); full projected mesh bbox intersected crop in 9/10, but no vertex or rasterized triangle entered. Nearest vertices remained in source frame. No crop edits or score changes.

- Job id — 20261229_013044_agent2_w117_brown3_crop_mesh_distance
- Exit code — 0
- [W117_PROTOCOL.md](W117_PROTOCOL.md)
- [W117_REPORT.md](W117_REPORT.md)
- [agent2_w117_crop_mesh_distance_audit_result.json](../agent2_colab_explorer/agent2_w117_crop_mesh_distance_audit_result.json)

## 73. agent2_w118_rgb_scan_headbox_audit

completed on Colab L4; incomplete alignment diagnostic

Brown3 rerun: image-only MediaPipe Pose detected boxes on 18/45 crops; projected top-six-percent scan box existed in 40/45. On 18 matches, median center distance 508.42 px and median IoU 0.12490. Detector coverage too low for cohort-wide alignment claim. No changes to inputs or W115 metrics.

- Job id — 20261229_005904_agent2_w118_rgb_scan_headbox_audit
- Exit code — 0
- [W118_PROTOCOL.md](W118_PROTOCOL.md)
- [W118_REPORT.md](W118_REPORT.md)
- [agent2_w118_rgb_scan_headbox_audit_result.json](../agent2_colab_explorer/agent2_w118_rgb_scan_headbox_audit_result.json)

## 74. agent2_w119_face_landmarker_frozen_crop_audit

completed on Colab L4; detector-support diagnostic

Brown3 rerun: Face Landmarker detected 26/45 fixed crops vs Pose 18/45; 16 both, 10 face-only, 2 Pose-only, 17 neither. On 26 scan-proxy pairs, median center distance 584.08 px and median IoU 0.25086. Incomplete alignment diagnostic; no input/score changes.

- Job id — 20261229_010232_agent2_w119_face_landmarker_frozen_crop_audit
- Exit code — 0
- [W119_PROTOCOL.md](W119_PROTOCOL.md)
- [W119_REPORT.md](W119_REPORT.md)
- [agent2_w119_face_landmarker_frozen_crop_audit_result.json](../agent2_colab_explorer/agent2_w119_face_landmarker_frozen_crop_audit_result.json)

## 75. agent2_w120_fullsource_face_detector_audit

completed on Colab L4; source-context diagnostic

Brown3 rerun: Face Landmarker detected 21/45 original selected JPEGs at <=1600px longest dimension vs 26/45 frozen crops. 21 shared, five crop-only, none source-only, 19 neither; all detected original boxes intersected the fixed crop and their centers were inside it. On 21 projected scan-proxy pairs median IoU 0.28355, center distance 581.00px. Source archives deleted after processing.

- Job id — 20261229_013853_agent2_w120_w121_brown3_projection_retry1
- Exit code — 0
- [W120_PROTOCOL.md](W120_PROTOCOL.md)
- [W120_REPORT.md](W120_REPORT.md)
- [agent2_w120_fullsource_face_detector_audit_result.json](../agent2_colab_explorer/agent2_w120_fullsource_face_detector_audit_result.json)

## 76. agent2_w122_brown3_distortion_audit

completed on Colab L4; corrected W115 and reran W116-W117 with Brown3

All 45 selected HSRD XMPs specify Brown3 with zero trailing coefficients. Brown3 changed raster pixel counts in 33/45 views; median per-view median vertex displacement 1.51 px and p95 847.15 px. Zero-raster count stayed 10. W115-W121 were rerun with Brown3; earlier zero-distortion score/projection values are superseded.

- Job id — 20261229_011653_agent2_w122_brown3_distortion_audit_retry1
- Exit code — 0
- [W122_PROTOCOL.md](W122_PROTOCOL.md)
- [W122_REPORT.md](W122_REPORT.md)
- [agent2_w122_brown3_distortion_audit_result.json](../agent2_colab_explorer/agent2_w122_brown3_distortion_audit_result.json)

## 77. agent2_w121_signed_axis_head_proxy_audit

completed on Colab L4 with Brown3; exploratory proxy comparison

Across 21 frozen source RGB detections, +Z remained closest among six signed mesh-axis tails: median center distance 581.0 px and IoU 0.28355. Other signed axes had median IoU zero. Proxy is exploratory and does not establish true head geometry or registration.

- Job id — 20261229_013853_agent2_w120_w121_brown3_projection_retry1
- Exit code — 0
- [W121_PROTOCOL.md](W121_PROTOCOL.md)
- [W121_REPORT.md](W121_REPORT.md)
- [agent2_w121_signed_axis_head_proxy_audit_result.json](../agent2_colab_explorer/agent2_w121_signed_axis_head_proxy_audit_result.json)

## 78. agent2_w144_distinct_weighted_ratio_anchor_transfer

completed on Colab L4; strict gate failed; not promoted

232 RDF-232 subjects, 10,000 paired subject bootstrap, 0/1,160 retained flips. Anchored-weighted minus raw scan -0.1874 mm [-0.3239,-0.0557]; refRatio +0.0250 pp [-0.2472,+0.2836], baryRef +0.1057 pp [-0.1240,+0.3231]. Scan vs anchored permutation null -0.1233 mm [-0.2753,+0.0288] inconclusive. Anchor transfer significantly worsened refRatio vs W143 by +0.3234 pp. Gate failed; no promotion.

- Job id — 20261229_041917_agent2_w144_distinct_weighted_ratio_anchor_transfer
- Exit code — 0
- [W144_PROTOCOL.md](W144_PROTOCOL.md)
- [W144_REPORT.md](W144_REPORT.md)
- [agent2_w144_distinct_weighted_ratio_anchor_transfer_result.json](../agent2_colab_explorer/agent2_w144_distinct_weighted_ratio_anchor_transfer_result.json)

## 79. agent2_w145_multi_null_weight_sensitivity

completed on Colab L4; strict gate failed because baryRef non-regression was inconclusive

232 RDF-232 subjects, 10,000 paired bootstraps, 0/2,784 flips. Weighted-minus-raw scan -0.18344 mm [-0.32011,-0.05107], refRatio -0.29844 pp [-0.59599,-0.01558], baryRef +0.13322 pp [-0.13084,+0.37442]. Against subject-wise mean of ten nulls, scan -0.12783 mm [-0.25863,-0.00023]; only 3/10 individual null scan CIs excluded zero. Not promoted.

- Job id — 20261229_042919_agent2_w145_multi_null_weight_sensitivity
- Exit code — 0
- [W145_PROTOCOL.md](W145_PROTOCOL.md)
- [W145_REPORT.md](W145_REPORT.md)
- [agent2_w145_multi_null_weight_sensitivity_result.json](../agent2_colab_explorer/agent2_w145_multi_null_weight_sensitivity_result.json)

## 80. agent2_w146_fresh_seed_null_sensitivity_implementation_attempt1

implementation-only failure before metric scoring; not a hypothesis result

Node JSON parsing hit RangeError: Invalid string length because the first implementation duplicated each five-view landmark payload across all 20 permutation arms. No metric outputs were collected. Corrected by storing each view once and storing only per-arm weight vectors; rerun under a new job ID.

- Job id — 20261229_044118_agent2_w146_fresh_seed_null_sensitivity
- Exit code — 1
- [W146_PROTOCOL.md](W146_PROTOCOL.md)

## 81. agent2_w146_fresh_seed_null_sensitivity

completed on Colab L4; scan advantage replicated; strict gate failed on inconclusive baryRef non-regression

232 RDF-232 subjects, 22 arms, 10,000 paired bootstrap, 0/5,104 flips. Weighted-minus-raw scan -0.18344 mm [-0.32011,-0.05107], refRatio -0.29844 pp [-0.59599,-0.01558], baryRef +0.13322 pp [-0.13084,+0.37442]. Against a fresh subject-wise mean of 20 nulls, scan -0.12685 mm [-0.24926,-0.00629], refRatio -0.27171 pp [-0.52616,-0.01651], baryRef +0.04413 pp [-0.16719,+0.25740]. Eight of 20 per-null scan CIs excluded zero; strict gate failed only on baryRef non-regression.

- Job id — 20261229_044350_agent2_w146_fresh_seed_null_sensitivity_retry1
- Exit code — 0
- [W146_PROTOCOL.md](W146_PROTOCOL.md)
- [W146_REPORT.md](W146_REPORT.md)
- [agent2_w146_multi_null_weight_sensitivity_result.json](../agent2_colab_explorer/agent2_w146_multi_null_weight_sensitivity_result.json)

## 82. agent2_w147_ratio_component_attribution

completed on Colab L4; diagnostic only

232 RDF-232 subjects; zero flips/464. Weighted-minus-raw denominator edge length +0.32737 mm [0.26263,0.39216], numerator +0.03646 mm [-0.06809,0.13552]. Signed log-ratio residual -0.00773 [-0.01050,-0.00514], absolute baryRef APE +0.13322 pp [-0.13076,0.37211]. Scan-gain vs baryRef delta Spearman rho +0.0607 [-0.0828,0.2001], inconclusive. No candidate change.

- Job id — 20261229_045757_agent2_w147_ratio_component_attribution
- Exit code — 0
- [W147_PROTOCOL.md](W147_PROTOCOL.md)
- [W147_REPORT.md](W147_REPORT.md)
- [agent2_w147_ratio_component_attribution_result.json](../agent2_colab_explorer/agent2_w147_ratio_component_attribution_result.json)

## 83. agent2_w148_signed_ratio_direction

completed on Colab L4; diagnostic only; strong sign-dependent ratio tradeoff

232 subjects; 152 raw-overestimate and 80 raw-underestimate. Weighted-minus-raw baryRef APE -0.338 pp [-0.696,-0.031] in overestimate group, +1.029 pp [+0.731,+1.334] in underestimate group; interaction -1.368 pp [-1.821,-0.940]. Scan changes -0.074 mm [-0.225,+0.083] and -0.391 mm [-0.655,-0.150] respectively. Zero flips/464. Diagnostic only; target-defined sign is not inference-time input.

- Job id — 20261229_050221_agent2_w148_signed_ratio_direction
- Exit code — 0
- [W148_PROTOCOL.md](W148_PROTOCOL.md)
- [W148_REPORT.md](W148_REPORT.md)
- [agent2_w148_signed_ratio_direction_result.json](../agent2_colab_explorer/agent2_w148_signed_ratio_direction_result.json)

## 84. agent2_w149_ratio_sign_predictability_unguarded_label_attempt1

label-alignment implementation audit; non-confirmatory for W148 group definition

A valid five-fold OOF classifier ran on unguarded raw mesh signs (151/81 labels), but W148 defines sign after topology guard (152/80). This score is retained as an implementation check and does not answer the frozen W148-label question. Corrected W149 applies the same topology guard before label and raw-ratio feature; feature set, model, folds, and seeds remain unchanged.

- Job id — 20261229_050704_agent2_w149_ratio_sign_predictability
- Exit code — 0
- [W149_PROTOCOL.md](W149_PROTOCOL.md)
- [agent2_w149_unguarded_label_implementation_check_result.json](../agent2_colab_explorer/agent2_w149_unguarded_label_implementation_check_result.json)

## 85. agent2_w149_ratio_sign_predictability_guarded

completed on Colab L4; moderate above-chance image-only sign prediction

232 subjects; guarded label counts 152/80; five-fold subject-disjoint OOF AUC 0.6219 [0.5418,0.7027], balanced accuracy 0.6095 [0.5437,0.6744], Brier 0.2432, log loss 0.6864; 999-permutation p=0.008; raw guard zero flips. Moderate signal, not a correction or promotion result.

- Job id — 20261229_051106_agent2_w149_ratio_sign_predictability_guarded_retry1
- Exit code — 0
- [W149_PROTOCOL.md](W149_PROTOCOL.md)
- [W149_REPORT.md](W149_REPORT.md)
- [agent2_w149_ratio_sign_predictability_result.json](../agent2_colab_explorer/agent2_w149_ratio_sign_predictability_result.json)

## 86. agent2_w150_oof_routed_fusion

completed on Colab L4; strict gate failed on inconclusive ratio non-regression

232 subjects; 129 routed to W143 weighted, 103 raw; 0/696 flips. Routed-minus-raw scan -0.08088 mm [-0.14508,-0.02006], whole -0.06290, nose -0.10626; refRatio -0.06692 pp [-0.22850,+0.09645], baryRef +0.04257 pp [-0.10060,+0.19331]. Scan gain retained but strict ratio gate failed; no promotion.

- Job id — 20261229_051637_agent2_w150_oof_routed_fusion
- Exit code — 0
- [W150_PROTOCOL.md](W150_PROTOCOL.md)
- [W150_REPORT.md](W150_REPORT.md)
- [agent2_w150_oof_routed_fusion_result.json](../agent2_colab_explorer/agent2_w150_oof_routed_fusion_result.json)

## 87. agent2_w151_threshold_sensitivity

completed on Colab L4; routing threshold branch closed without promotion

232 subjects; 0/1,160 flips. Threshold .50 routes 129 and scan -0.08088 mm [-0.14508,-0.02006] but both ratio CIs cross zero. Threshold .65 routes 41 and scan -0.02968 mm [-0.06823,+0.00115], both ratio CIs cross. Threshold .80 routes none and equals raw. No threshold selected; branch closed.

- Job id — 20261229_052107_agent2_w151_threshold_sensitivity
- Exit code — 0
- [W151_PROTOCOL.md](W151_PROTOCOL.md)
- [W151_REPORT.md](W151_REPORT.md)
- [agent2_w151_threshold_sensitivity_result.json](../agent2_colab_explorer/agent2_w151_threshold_sensitivity_result.json)

## 88. agent2_w154_geometry_linked_selector_evaluation

completed on Colab L4; research gate failed; not promoted

Facility-minus-uniform scan -0.1539 mm [CI -0.3615,+0.0500]; facility-minus-shuffled-quality -0.0428 mm [CI -0.1578,+0.0669]. Whole/nose gates fail, ratio CIs cross zero, support 99.15%, zero flips. Source diversity differs sharply for uniform (3.02 unique sources mean) versus facility/null (4.99); clean quality-weight contrast inconclusive.

- Job id — 20261229_060520_agent2_w154_geometry_linked_selector_evaluation
- Exit code — 0
- Gpu — NVIDIA L4
- Runtime sec — 427.344
- Subjects — 232
- Viewsperarm — 5
- [W154_PROTOCOL.md](W154_PROTOCOL.md)
- [W154_REPORT.md](W154_REPORT.md)
- [agent2_w154_geometry_linked_selector_evaluation_result.json](../agent2_colab_explorer/agent2_w154_geometry_linked_selector_evaluation_result.json)
- [agent2_w154_source_view_support_audit.json](../agent2_colab_explorer/agent2_w154_source_view_support_audit.json)

## 89. agent2_w155_david_single_image_gpu_pilot

inference feasibility passed; no accuracy or consistency claim

DAViD Base 449,232,211 bytes, SHA-256 3d37ecc812b6b50a09c514f3c8c8ad95da5cd6ae9b68c425bc52f1c9cd78c344; ORT GPU 1.30.0 CUDA provider; finite 1x3x512x512 output; first call 1.280 s. Model remained on Colab ephemeral disk.

- Job id — 20261229_062939_agent2_w155_david_single_image_gpu_pilot
- Exit code — 0
- Gpu — NVIDIA L4
- Runtime sec — 106.28
- [W155_PROTOCOL.md](W155_PROTOCOL.md)
- [W155_REPORT.md](W155_REPORT.md)
- [agent2_w155_david_single_image_gpu_pilot.json](../agent2_colab_explorer/agent2_w155_david_single_image_gpu_pilot.json)

## W164 closeout

completed; development gates failed; not promoted

Condition minus W100: whole +1.6759 mm [1.3871,1.9774], nose +2.4312 [2.0661,2.8171], scan +0.8416 [0.5833,1.1060]; condition-minus-shuffled scan -0.0068 [-0.2011,0.1922]; zero flips all arms.

- Job id — 20261229_124702_agent2_w164_v12_paired_gate_audit
- [W164_REPORT.md](W164_REPORT.md)
- [agent2_w164_v12_paired_gate_audit.json](agent2_w164_v12_paired_gate_audit.json)

## W165 closeout

completed on NVIDIA L4; exact W100 input replay

whole/nose/scan 5.5175906/2.1903214/4.5067030 mm; zero flips; trainer/output path patch is not the W164 regression source.

- Job id — 20261229_125149_agent2_w165_baseline_passthrough_replay
- [W165_REPORT.md](W165_REPORT.md)
- [agent2_w165_baseline_passthrough_dev_results.json](agent2_w165_baseline_passthrough_campaign/agent2_w165_baseline_passthrough_dev_results.json)

## W166 closeout

partial negative; completed folds and scoring, final JSON serialization failed; no outputs collected

All seven held-out selected-input arms streamed worse whole/nose/scan means than W100; zero flips. Paired intervals unavailable. No retry by user direction.

- Job id — 20261229_130210_agent2_w166_frozen_v112_input_transfer_retry2
- [W166_PROTOCOL.md](W166_PROTOCOL.md)
- [W166_REPORT.md](W166_REPORT.md)

## W167 closeout

partial; retry exited 1 before remote overlap calculation; local Wave57 proxy results documented

Retry lacked the Wave57 replay JSON in Colab. Local mean overlap ranged from 1.509 to 2.905 of five IDs across seven arms. Exact W100 photo provenance is unresolved.

- Job id — 20261229_144954_agent2_w167_view_overlap_audit_retry2
- [W167_PROTOCOL.md](W167_PROTOCOL.md)
- [W167_REPORT.md](W167_REPORT.md)
- [agent2_w167_manifest_path_probe.json](agent2_w167_manifest_path_probe.json)

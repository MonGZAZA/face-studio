# Original mission gap audit (W152)

This audit maps the original Agent 2 mission to evidence recorded in the campaign as of 2026-12-29. “Partial” means a diagnostic, simulation, or subset of the requested work exists; it is not completion of the stated objective.

| Mission item | Evidence found | Status / remaining work |
|---|---|---|
| Five uncalibrated RGB inputs; no camera IDs, extrinsics, or depth | This remains the protocol contract in `STATE.json`. Some experiments use cached landmarks/geometry rather than raw capture. | **Protocol defined; end-to-end raw-RGB compliance unverified.** Inventory existing raw RGB and build a real five-view path. |
| RDF-232 subject-disjoint development | Repeated 232-subject OOF and bootstrap analyses, including W145–W151. | **Complete for those named cached-metric experiments**, not a blanket claim for every candidate. |
| RDF-11 locked validation and external suite; Texas 3DFRD excluded | W100–104 compared baseline/candidate; W104 had external regressions and candidate was rejected. | **Gate exercised and candidate rejected.** Keep cohorts closed for new candidates until development selection is frozen. |
| Exact continuous 5,023-surface RMS, ratio metrics, zero flips, paired subject bootstrap and nulls | W-series reports record scan RMS, refRatio/baryRef, flips, and paired bootstraps/null controls for relevant experiments. | **Implemented for the evaluated branches.** Continue reporting each metric separately; no inference beyond tested cohorts. |
| Wave 1: studio + smartphone Pareto; v11 `u_cone`; ScanNormalMicroDistiller; `z_cam_raw`/physical expert | W1-E1 is recorded as verified, but no evidence located for the complete unified Pareto, all named model pieces, or end-to-end smartphone path. | **Partial / not complete.** Reconcile exact W1 artifacts, then implement and evaluate missing components. |
| Wave 2: exceed MediaPipe-468 ceiling with full-resolution TTA, epipolar/robust denoising, multi-backbone | W80 TTA showed no scan gain; W81 epipolar/denoise failed or repeated source photos. | **Attempts completed; requested ceiling-breaking result not demonstrated.** New detector/landmark candidate still needed. |
| Wave 3: DepthAnything/DINO/normals teacher into tiny browser student | W95 is DenseMarks teacher feasibility; W96 says stereo needs calibrated poses. No full teacher-to-browser student result found. | **Not complete.** Need an actual teacher, distillation, browser integration, and 5-view geometry evaluation. |
| Wave 4: albedo-free multi-view photometric stereo/shading | W97 lacked staged photometric feature plus surface; W98 was a null falsification. | **Not complete.** Need valid inputs/lighting assumptions and a preregistered development-only test. |
| Wave 5: ungated 3D ground-truth data discovery/benchmark | Prior scouts found no direct new physical-surface cohort; W152 checks current Hub access/metadata and staged RGB inventory. | **Scout in progress.** No dataset payload downloaded; rigged/fitted meshes do not count as independent physical truth. |
| Wave 6: real 30-frame, 3-second handheld phone sweep; submodular 5-keyframe selector; integrate winners into browser/L4 champions | W123 was a fixed-rig yaw simulation and failed at five views. | **Not complete.** No real phone sweep or integrated selector evidence found. |
| Promotion to production/browser and independent external generalization | W102 candidate was rejected after W104 external regressions; W144–151 weighting/routing branch was not promoted. | **No new production promotion.** Agent 1-owned `src/**` and `public/models/**` remain read-only under campaign isolation. |
| Continuous campaign progression | W144–151 completed; W152 performs current source/data readiness audit. | **Active.** After W152, preregister the next bounded experiment from staged development data if no suitable source is cleared. |

## Current decision

Do not describe Waves 1–6 as complete. W152 is only a metadata and workspace readiness check. W151's routing threshold branch is closed without promotion. The next work must address one explicit open mission gap, preserve the five-view/no-calibration contract, and keep RDF-11/external data sealed until a development candidate is frozen.

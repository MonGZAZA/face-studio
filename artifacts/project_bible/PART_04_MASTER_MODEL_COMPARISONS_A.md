# PART 04 — Master Model Comparisons (Internal & External SOTA) — Sub-Volume A (1/2)

- **Generated:** `2026-12-29T15:39:21.673033+00:00`
- **Project:** Face Studio (`d:\chom\face-studio`, branch `research` / `research/accuracy-noncommercial`)
- **Self-Contained Notice:** All tables, equations, code signatures, tensor metadata, and metrics are embedded directly inside this volume.

---

## 4.1 CGF-Net v11.2 vs Recent Frontier Face Reconstruction Systems

# CGF-Net v11.2 versus recent face reconstruction systems

## Finding

The shipped browser v11.2 binary has now been evaluated on the same 96 AST-Face identities and exact five photos used by UVFaceFusion, VGGTFace, and the five-view MICA mean. UVFaceFusion had the lowest scale-normalized dense-surface Chamfer (0.2373 mm) versus 0.3738 mm for v11.2; v11.2 scored lower than VGGTFace (1.7510 mm) and MICA (1.7832 mm) on that diagnostic. Those surface numbers fit scale and rigid ICP, so they do not establish absolute-size accuracy. Without alignment or scale fit, production v11.2 had 7.413 mm whole-face and 6.856 mm nose-region RMSE against registered AST 468-point references. A fixed template-calibrated UVFaceFusion unit check gives an exploratory no-scale-fit result of 4.886 mm whole-face RMSE versus 7.385 mm for v11.2 after the same seven-anchor rigid pose fit; UVFaceFusion's nose RMSE was worse (4.978 vs 3.856 mm). Its template calibration residual is 4.43 mm mean and 8.59 mm p95, so this remains provisional rather than a native metric guarantee. A metric-scale MICA comparison preserves scale and uses the same seven-anchor rigid pose alignment: whole-face RMSE was 7.385 mm for v11.2 and 7.233 mm for MICA (MICA−v11.2 −0.152 mm, 95% CI −0.307 to +0.012); MICA was worse on the nose and eye subsets, while its alar-width and ratio readouts were closer to AST. The earlier 3.3899/1.8885 mm values came from a checkpoint-only harness and are not the result of the shipped browser binary on the shared replay.

On a separate exact-input RealDenseFace scanner validation subset (11 subjects with five detected views), shipped v11.2 ratio MAPE was **17.57%**, versus **15.09%** for the earlier Face Studio fusion path, **7.82%** for UVFaceFusion, and **12.93%** for VGGTFace. Shipped v11.2 exceeded UVFaceFusion's error by 9.75 percentage points (paired 95% subject-bootstrap CI +3.92 to +16.20). Full five-view MICA meshes have now also been rerun on these same 11 photo sets: their 468-point whole-face RMSE was 4.97 mm after rigid pose alignment only and 4.42 mm after a separate scale fit, compared with 9.31 mm and 6.55 mm for v11.2. The scan targets are automatic registered FLAME meshes, not raw scanner surfaces, and remain an imperfect reference.

## What was compared

| Evidence | Inputs and cohort | Result | What it establishes |
|---|---|---|---|
| **Shipped browser v11.2 vs UVFaceFusion, VGGTFace, and MICA** | Same five exact RGB photos per identity, verified by all five SHA-256 hashes; 96 AST-Face subjects; standardized dense OBJ reference surfaces | Scale-normalized sampled Chamfer L1: browser v11.2 **0.3738 mm**, UVFaceFusion **0.2373 mm**, VGGTFace **1.7510 mm**, MICA five-view mean **1.7832 mm**. UVFaceFusion minus v11.2: **−0.1365 mm** [95% paired bootstrap CI −0.1433, −0.1300], with 96 wins / 0 losses. | This is the paired geometry-surface result for the actual browser binary. Scale is normalized and trimmed rigid ICP is applied, so these scores compare shape after fitting and do not establish absolute metric scale. MICA averages five monocular predictions; it is not native multi-view inference. Full per-subject data: `artifacts/v11_2_paired_ast_frontier_comparison.json`. |
| **Shipped browser v11.2 absolute AST result, no reference fit** | Same 96 AST subjects and exact five photos; actual `maybeApplyCgfNetV10` and shipped Float16 binary; no rigid alignment and no scale fit | Whole-face RMSE **7.413 mm**, 12-point nose RMSE **6.856 mm**, 32-point eye-region RMSE **3.402 mm**. B0 baseline whole RMSE 7.695 mm; v11.2 change −0.282 mm [95% paired bootstrap CI −0.317, −0.248], 91 wins / 5 losses. | Absolute-size evidence for this exact registered 468-point AST reference and browser runtime. Face Studio displayed readouts had mean alar-width MAE **6.63 mm**, ICD MAE **1.58 mm**, and alar/ICD ratio MAPE **21.24%** against values derived from the reference mesh. AST-Face is controlled-render data, not a physical scan cohort. |
| **Metric-scale MICA vs v11.2, rigid pose only** | Same 96 AST subjects; MICA five-view vertex mean; MICA output coordinates are in mm; canonical 468 points transferred through the shared UV atlas; identical seven fixed AST anchors used for one rigid Kabsch alignment, with no scale fit | Whole RMSE: v11.2 **7.385 mm**, MICA **7.233 mm**; MICA−v11.2 **−0.152 mm** [95% paired bootstrap CI **−0.307, +0.012**], 54/96 subjects lower MICA error. Nose RMSE: **3.856 vs 5.166 mm** (MICA +1.310 mm [1.156, 1.462], 91/96 worse); eye RMSE: **2.953 vs 5.544 mm** (MICA +2.591 mm [2.498, 2.686], 96/96 worse). Vertex-derived MICA alar-width MAE was 3.45 vs 5.45 mm, ICD MAE 3.27 vs 1.58 mm, and ratio MAPE 15.45% vs 18.24%; these mesh-derived values are separate from the exact v11.2 app readouts above. | This supplies a scale-preserving metric comparison for MICA after a fixed pose-only alignment. It is separate from v11.2's direct no-alignment result and the scale-normalized Chamfer. The 468-point MICA mapping uses a shared-template UV transfer (Face Studio canonical-to-UV template surface gap mean 0.029 cm, p95 0.082 cm, max 0.143 cm). Full per-subject results: `artifacts/v11_2_ast_mica_metric_comparison.json`. |
| **Template-calibrated UVFaceFusion vs v11.2, rigid pose only** | Same 96 AST subjects and exact five photos; one isotropic UVFaceFusion-unit conversion estimated only from canonical UVFaceFusion and MICA/FLAME templates; same seven fixed AST anchors for rigid Kabsch pose alignment; no test-subject scale fit | Whole RMSE: v11.2 **7.385 mm**, UVFaceFusion **4.886 mm**; UVFaceFusion−v11.2 **−2.498 mm** [95% paired bootstrap CI **−2.642, −2.355**], 96/96 lower UVFaceFusion error. Nose RMSE **3.856 vs 4.978 mm** (UVFaceFusion +1.122 mm [0.957, 1.286], 86/96 worse); eye RMSE **2.953 vs 2.680 mm** (UVFaceFusion −0.273 mm [−0.369, −0.174]). Template-derived alar-width MAE was 2.75 vs 5.45 mm, ICD MAE 0.93 vs 1.58 mm, and ratio MAPE 7.38% vs 18.24%. | Exploratory scale-preserving result, not native-unit ground truth. The fixed conversion is 107.19 mm per UVFaceFusion unit and the template residual is mean 4.43 mm, p95 8.59 mm, max 11.78 mm. Validate against known-size scans before relying on absolute errors or measurements. See `artifacts/v11_2_ast_uvfacefusion_template_metric_comparison.json` and `artifacts/uvfacefusion_flame_metric_unit_check.json`. |
| **Production v11.2 view-count sweep** | Same 96 AST identities; all 2,496 combinations of 2, 3, 4, or 5 from the same five photos; direct registered coordinates | Mean per-subject whole RMSE across subsets: **6.140 mm** for 2-view B0 (10 subsets/person), **7.047 mm** for 3-view B0 (10/person), **7.431 mm** for 4-view B0 (5/person), and **7.413 mm** for 5-view v11.2 (one/person; B0 7.695 mm). For 5-view v11.2 vs its same-input B0, the existing paired result is −0.282 mm (95% CI −0.317 to −0.248), with 91/96 people improved. Five-view v11.2 vs the per-person mean 4-view B0 differs by −0.019 mm [95% CI −0.054, +0.018]; nose-region RMSE improves by −0.866 mm [−0.906, −0.825]. | The production model is bypassed below five views; those outputs are B0, not v11.2 predictions. The 2/3/4-view values average every fixed subset of the five available photos, not a sequential capture trajectory. The baseline is worse as more photos are included in these controlled-render subsets, so do not interpret this as a general benefit of fewer photos; it is evidence that this B0 path is view-selection sensitive on AST. Five-view v11.2 corrects some nose error but does not resolve the whole-face difference from the four-view subset average. Full subject/subset data and intervals: `artifacts/v11_2_ast_view_count_sweep.json`. |
| Configured production v11.2 vs a perspective correction (Wave 53) | Same five RGB views and landmarks; 92 3DWF subjects; actual `maybeApplyCgfNetV10` with configured v11.2 weights; zero fallbacks | After the same B0-relative topology guard, normalized symmetric Chamfer was 11.4262% IOD for v11.2 and 11.1441% for the correction. Correction minus v11.2: −0.2821 percentage points [95% paired bootstrap CI −0.3245, −0.2393], 83 wins / 9 losses. | Direct production-v11.2 evidence on this auxiliary metric. It is **not** a comparison with UVFaceFusion/VGGTFace, not a physical millimeter scan error, and not clinical validation. Guarded scores include an extra common guard; raw v11.2 had 29 flips before it. |
| v11.2 checkpoint-only blind-vault result | 96 AST-Face subjects; `artifacts/cgf_v11_2_summary.json`; checkpoint model call on cached vault features | Whole-face RMSE 3.3899 mm; nose RMSE 1.8885 mm; zero flips reported. | Keep separate from the browser-binary replay above: its cached base/features differ from the production `fuseShape` path. It is not the browser binary’s shared-input result. |
| Offline baseline context | Earlier cached `currentFiveViewFusion` outputs; same AST photos, but a different baseline generation path than the live browser `fuseShape` replay | Earlier dense-surface diagnostic: 0.2783 mm. Exact browser replay B0 in the paired run: 0.3995 mm; browser v11.2: 0.3738 mm. | The baseline meshes differ, so 0.2783 mm is historical context only. Use the paired JSON’s browser B0 for the v11.2 delta. |
| Face Studio vs UVFaceFusion/VGGTFace (RealDenseFace measurement proxy) | Same five exact photos; 11 subjects; two excluded because MediaPipe missed a profile; scan-derived UV-atlas anchors, not manual clinical measurements | Ratio MAPE: Face Studio 15.09%, UVFaceFusion 7.82%, VGGTFace 12.93%. Alar-width MAE: 4.37, 2.37, and 4.13 mm respectively. | On this small subset and proxy target, the two published systems outperform **baseline Face Studio** for these measures. It is **not a v11.2 comparison**, and anchor-derived targets are not clinical ground truth. See `research-data/dense-benchmark/realdenseface-face-studio-ratio-comparison.json`. |
| **Shipped browser v11.2 vs frontier systems on RealDenseFace scans** | Same exact five photos used by UVFaceFusion/VGGTFace; 11 complete subjects; shipped v11.2 browser module and binary, no fallback; subjects 3 and 4 omitted for missing detector profiles; scan-derived registered FLAME/UV anchors | Ratio MAPE: v11.2 **17.57%**, prior Face Studio fusion **15.09%**, UVFaceFusion **7.82%**, VGGTFace **12.93%**. v11.2−UVFaceFusion: **+9.75 pp** [95% paired subject-bootstrap CI **+3.92, +16.20**], v11.2 had lower error for 1/11 subjects. Ratio-derived alar-width MAE: 5.14 mm v11.2, 4.37 mm prior Face Studio, 2.37 mm UVFaceFusion, 4.13 mm VGGTFace. Exact v11.2 displayed alar-width MAE was 16.28 mm and ICD MAE 9.44 mm against the registered-scan measurements. | Direct production-binary comparison on a scanner-capture domain. It is only 11 subjects and a narrow nasal measurement proxy; scan-derived landmarks are not manual clinical measurements. Exact displayed dimensional values are kept separate from ratio-derived width. Full per-subject data: `artifacts/v11_2_realdenseface_frontier_comparison.json`; production pairs/audit: `artifacts/v11_2_realdenseface_pairs.f32` and adjacent `.audit.json`. |
| **Registered scan-derived five-view comparison** | RealDenseFace-Ava256 has 13 local validation registrations and matching five-camera frames. Eleven subjects passed all v11.2 view detections; all five staged photos were verified against the exact source image members and MICA rerun hashes. | Production v11.2, B0, UVFaceFusion, VGGTFace, and full five-view MICA meshes were compared at the same 468 mapped canonical locations. The reference is an automatically registered FLAME mesh and may contain registration error; this is not dense raw-scan Chamfer. | MICA full mesh mean whole RMSE was **4.97 mm** with rigid pose alignment and no scale fit, versus **9.31 mm** for v11.2 (MICA−v11.2 **−4.34 mm**, 95% paired CI **−5.49 to −3.17**, 11/11 lower). With a separate scale fit, MICA was **4.42 mm** versus **6.55 mm** (difference **−2.12 mm**, CI **−2.51 to −1.70**, 11/11 lower). UVFaceFusion's metric conversion is provisional; VGGTFace is scale-aligned only. MICA region scores, readouts and topology: `artifacts/v11_2_realdenseface_registered_surface_mica_fullmesh.json`; MICA run: `artifacts/v11_2_realdenseface_mica_fullmesh/`; scoring source: `research/score_v11_2_realdenseface_mica_fullmesh.py`. |
| **Raw physical-scan pilot (3DMDLab)** | iBUG 3DMDLab has registered scan OBJ references and official 68-point annotations for **4 people**, with **2 exact photos per person** (`research-data/3dmdlab-real/input-manifest.json`, `reference-ratios.json`). | Not a shipped-v11.2 head-to-head: the production correction returns the baseline below five observations (`src/reconstruct/cgfProduction.ts:392`), so these two-view cases cannot exercise production v11.2. Existing transfer meshes are exploratory correction runs. | This remains the local raw-scan surface pilot, separate from the 11-subject scan-derived registered-FLAME comparison above. See [`3DMDLAB_EXTERNAL_SCAN_RESULTS.md`](3DMDLAB_EXTERNAL_SCAN_RESULTS.md). |
| v11.2 architecture subject-disjoint rerun (Wave 55) | Five grouped folds, 232 RDF subjects; models retrained by fold, not deployed full-data binary | With an additional B0-relative guard, mean whole-face error 5.84 mm, nose 2.19 mm, exact-scan error 5.06 mm. Before that extra guard, audit found 216 flipped triangles over 80 subjects. | Evidence that a rerun of the architecture improves over its cached B0 in that protocol. It cannot be reported as a head-to-head score for the shipped binary or compared directly to published UVFaceFusion/VGGTFace tables. |

### Full MICA mesh on the scan-derived RealDenseFace subset

The earlier scanner comparison had MICA's four metric anchors only. To make the mesh comparison symmetric, the released MICA weights were rerun on the same five exact input photos for each of the 11 v11.2-accepted subjects. The five-view MICA comparator in this evaluation is the arithmetic mean of five neutral FLAME meshes. Its 5,023-vertex output was barycentrically mapped through MICA's UV atlas onto the same Face Studio canonical 468 locations used for v11.2, B0, UVFaceFusion, and VGGTFace. All 55 source image hashes matched; the mapped MICA output required zero UV fallbacks.

| Method | Whole RMSE (mm), rigid pose only | Nose RMSE | Eye RMSE | Whole RMSE (mm), seven-anchor scale fit |
|---|---:|---:|---:|---:|
| Shipped v11.2 | 9.31 | 8.18 | 6.68 | 6.55 |
| B0 five-view fusion | 9.44 | 8.08 | 6.63 | 6.57 |
| UVFaceFusion, provisional fixed template unit | 6.99 | 3.89 | 4.73 | 5.93 |
| VGGTFace, native scale unvalidated | Not reported | Not reported | Not reported | 3.86 |
| MICA five-view full mesh | **4.97** | **3.71** | **4.12** | 4.42 |

The no-scale column preserves each method's metric size and allows only a rigid pose fit using the same seven non-nasal anchors. The scale-fit column is a separate shape diagnostic and cannot establish size accuracy. MICA's no-scale whole RMSE was lower than v11.2 by **4.34 mm** [paired 95% subject-bootstrap CI **−5.49 to −3.17**], with 11/11 subjects lower. Its scale-aligned whole RMSE was lower by **2.12 mm** [**−2.51 to −1.70**], also 11/11 lower. MICA's 468-point derived alar-width MAE was 1.56 mm, ICD MAE 5.06 mm, and ratio MAPE 13.05%; these are mesh-derived scores, not Face Studio UI readouts. The separate exact v11.2 UI errors remain alar-width MAE 16.28 mm and ICD MAE 9.44 mm.

The template-relative topology diagnostic found a mean of 54 face-normal orientation disagreements out of 9,976 MICA faces (maximum 63 across the 11 meshes) and zero near-degenerate faces. This is an exploratory comparison to the canonical MICA template, not a MICA runtime failure rate or a proof of self-intersection. MICA's template mapping and the registered reference mesh both contribute correspondence uncertainty. See `artifacts/v11_2_realdenseface_registered_surface_mica_fullmesh.json` for subject-level values.

Primary local records: [`AGENT2_WAVE53_V112_COMMON_INPUT.md`](AGENT2_WAVE53_V112_COMMON_INPUT.md), [`AGENT2_WAVE55_V112_OOF_FOLDS.md`](AGENT2_WAVE55_V112_OOF_FOLDS.md), and the JSON paths in the table. The independent production integration and binary are in `src/reconstruct/cgfProduction.ts` and `public/models/cgf-net-v11.2.{meta.json,bin}`.

## Production pipeline

1. Capture camera frames or accept uploaded photos. The landmark detector supplies face observations. Reconstruction excludes incomplete observations, selects a usable frontal reference, and weights views by quality. It reserves full frames for texture and other image processing.
2. Build B0 through robust multi-view landmark alignment and canonical 468-point shape fusion. The scan path can use perspective and a trusted field-of-view estimate. Uploaded photos use orthographic fusion, and limited pose coverage can trigger a profile prior.
3. Load the v11.2 Float16 weights and metadata. The runtime selects five pose-diverse views, constructs full and leave-one-out fusions, and computes geometric and image features. Best-three-of-five gating, ray-space fusion, a constrained residual refiner, and the wild-domain expert produce the candidate geometry. A topology guard protects the final output. Fewer than five usable observations, unavailable weights, or a disabled engine return B0.
4. Assemble the final geometry, canonical UV coordinates and triangle indices, and measurement and uncertainty fields. The report distinguishes the exact clinical fields the interface displays from widths and ratios computed directly from mesh vertices.
5. Select full-resolution color views, project their color onto the final mesh's UV atlas, blend by visibility and quality, and fill gaps. The reconstruction path can reduce baked lighting and sharpen observed texels. Photo mode displays this texture. Plaster mode shows the shape with a gray material.

The matched AST and RealDenseFace benchmark runners exercise the shipped weights and production refinement function on frozen observations. The camera capture, UI, and phone measurements have their own evidence status below.

## Architecture comparison

CGF-Net v11.2 begins with a fused 468-point landmark mesh. It selects five pose-diverse views, builds full and leave-one-out fusions, computes per-region pose/visibility/residual features, applies a robust best-three-of-five gate, then predicts constrained shape corrections with an ensemble refiner and a separate wild-domain expert. A local topology guard and baseline fallback protect the runtime. Its compact Float16 browser weights are about 2.1 MB.

UVFaceFusion and VGGTFace start from much denser image evidence. Both use VGGT point maps with Pixel3DMM face correspondences to get per-view geometry into a known face topology. VGGTFace combines views with topology-aware bundle adjustment; UVFaceFusion learns mask-aware fusion in UV space. The UVFaceFusion paper reports under three seconds for 16 views on an RTX 4090. That is a workstation GPU result and is not comparable to browser or phone runtime. [UVFaceFusion](https://arxiv.org/abs/2607.18798); [VGGTFace](https://arxiv.org/abs/2511.20366).

VGGTFace's local export code maps VGGT point maps into a FLAME template using UV neighbors, estimates a per-input Umeyama scale from the template-to-point-map correspondences, and exports an XYZ-only PLY. It writes no physical-unit declaration, so the template shape alone does not establish a fixed metric conversion. Its RealDenseFace ratio score is still comparable because ratios are scale-free; absolute millimeter surface error remains unverified. [VGGTFace export code](https://github.com/grignarder/vggtface/blob/main/vggtface_infer.py).

### Frontier research outside the static-mesh comparison

The latest directly comparable fixed-topology multi-view reconstruction in this review remains UVFaceFusion, accepted to SIGGRAPH Asia 2026; its paper reports under three seconds for 16 input views on one RTX 4090. That paper result is not the same five-view CPU/browser benchmark used here. Newer or adjacent 2026 systems target dynamic faces and avatars instead of a single static measurement mesh, so their results are relevant to expression and appearance but cannot be ranked by the AST or RealDenseFace mesh metrics in this report:

| Research | Task and relevance | Why it is not in the paired numeric ranking |
|---|---|---|
| [Face Anything (ECCV 2026)](https://arxiv.org/abs/2604.19702) | Feed-forward 4D face reconstruction and tracking from image sequences; jointly predicts depth and canonical facial coordinates. The paper reports lower correspondence error and better depth against prior dynamic reconstruction methods. | Sequence reconstruction/tracking and temporal consistency, rather than one static fixed-topology mesh; no same-input AST or RealDenseFace replay is available here. |
| [3DRealHead (2026)](https://arxiv.org/abs/2604.13171) | Few-shot head-avatar reconstruction with expression driving from a consumer webcam; represents the result with 3D Gaussians. This is a closer research direction for animating a neutral reconstruction into a smile. | Avatar appearance and expression-driving task with a Gaussian representation, not a fixed-topology metrology mesh; its reported results do not measure Face Studio's nose/eye/whole-face errors. |
| [Multi-View Face and Gesture Animation with Dynamic Gaussians (SCA 2026)](https://arxiv.org/abs/2608.04722) | Multi-view-consistent upper-body avatar reconstruction and animation, including fine-grained facial expressions and gestures. | The target includes upper body, hands, motion, and dynamic Gaussian rendering; no matching static-mesh or metric measurement protocol. |

These papers do not change the measured answer about v11.2: it cannot generate a requested smile from a neutral input. They show that expression control is an adjacent avatar-animation stage with different representations and evaluation goals, rather than a feature implied by a better static reconstruction model.

This architecture difference gives the dense systems a plausible advantage in reconstructing local expression and person-specific surface detail. It does not, by itself, prove they are more accurate on Face Studio's measurement targets. UVFaceFusion's paper specifically reports better preservation of expression geometry in its own evaluations, but no controlled expression benchmark here compares that system with shipped v11.2.

### Why a 3D output can look untextured

The v11.2 correction itself only updates mesh positions. In Face Studio's full reconstruction path, `src/reconstruct/reconstruct.ts` then calls `bakeTexture` on selected capture views and stores the resulting UV image in `FaceModel.texture`. The result screen initializes its surface to `clay` (`src/app/StudioWorkspace.tsx`), which selects the untextured plaster material; choosing the `Photo` surface applies the baked image as the material map (`src/app/SculptureStage.tsx`). Existing UI captures show the same face in both modes: [`Photo` surface](../artifacts/ui_screenshots/desktop_result_profile_photo_1440x900.png) and [`Plaster` surface](../artifacts/ui_screenshots/desktop_result_profile_plaster_1440x900.png). Visually, the saved Photo-mode profile clearly has the source skin and hair colors, while the Plaster-mode render is gray; the Photo render still looks smooth across broad cheek/temple areas, consistent with incomplete texture coverage. This is a visual inspection of one saved UI example, not a blinded naturalness rating. The default surface explains why a normal result screen can initially look like geometry without texture: it is intentionally clay/plaster. The bake fills unobserved UV texels by push-pull inpainting (`src/reconstruct/bake.ts`), so areas without captured color are filled rather than transparent, but can appear smooth and lack captured detail. In this audit, only 45.35% of visible held-out face pixels passed the strong-coverage threshold on average; texture coverage was especially low in photo slots 3 and 4. The UVFaceFusion, VGGTFace, and MICA files compared here are mesh exports, so a bare PLY output is expected to show geometry without the photo texture. The held-out bake score evaluates the separate texture stage, not a texture predicted by CGF-Net. If the `Photo` surface is selected and the full app still shows no texture, that specific behavior has not been diagnosed here.

### Can Face Studio make a neutral face smile?

**Not with the current v11.2 reconstruction path.** `maybeApplyCgfNetV10` takes the fused landmark mesh and returns a geometry correction after a five-view gate; the model interface has no expression code, emotion label, target expression, or temporal control. Face Studio can reconstruct geometry from the expression visible in the captured photos, but we have not measured how faithfully it preserves non-neutral expressions. The current AST score uses neutral renders. UVFaceFusion and VGGTFace are also reconstruction methods: a paper result about retaining expression geometry in an input reconstruction is not evidence of a neutral-to-smile animation control. A controllable smile would need an expression-editing/animation stage and a separate expression benchmark.

## Requested dimensions and evidence status

| Requested dimension | Current evidence | Status |
|---|---|---|
| Absolute metric error without fitting scale | Production browser v11.2: 7.413 mm whole RMSE, 6.856 mm nose RMSE, 3.402 mm eye RMSE on 96 matched AST references in direct registered coordinates. MICA's released output is metric; after the same seven-anchor rigid-only pose fit, MICA is 7.233 mm whole, 5.166 mm nose, and 5.544 mm eyes versus 7.385/3.856/2.953 mm for v11.2. UVFaceFusion's fixed template-calibrated estimate is 4.886/4.978/2.680 mm whole/nose/eye. On 11 RealDenseFace scans, v11.2 ratio MAPE is 17.57%, vs UVFaceFusion 7.82% and VGGTFace 12.93%. | Direct unaligned v11.2, scale-preserving MICA, provisional template-calibrated UVFaceFusion, and scanner-domain ratio comparisons available. UVFaceFusion's estimate is exploratory because its fixed template conversion has 4.43 mm mean and 8.59 mm p95 residual. VGGTFace has no validated metric conversion. |
| Scale-aligned surface score | 96-subject paired dense-surface score: browser v11.2 0.3738 mm, UVFaceFusion 0.2373 mm, VGGTFace 1.7510 mm, MICA five-view mean 1.7832 mm; one 12k area sample per subject and method, scale normalization, trimmed rigid ICP. | **Paired and complete for this diagnostic.** UVFaceFusion wins all 96 paired subjects; this does not indicate absolute scale accuracy. |
| Nose, eye, whole-face and displayed measurements | Production v11.2 direct AST errors: nose 6.856 mm, eye 3.402 mm, whole 7.413 mm; exact AST app readouts: alar-width MAE 6.63 mm, ICD MAE 1.58 mm, ratio MAPE 21.24%. RealDenseFace exact v11.2 displayed alar-width MAE was 16.28 mm and ICD MAE 9.44 mm; ratio MAPE was 17.57% vs UVFaceFusion 7.82%, VGGTFace 12.93%, prior Face Studio 15.09%. MICA rigid-anchor/no-scale AST errors: nose 5.166 mm, eye 5.544 mm, whole 7.233 mm; vertex-derived MICA alar-width MAE 3.45 mm, ICD MAE 3.27 mm, ratio MAPE 15.45%. UVFaceFusion template-calibrated AST measurements: alar-width MAE 2.75 mm, ICD MAE 0.93 mm, ratio MAPE 7.38%. | Evidence is split by domain. v11.2/MICA and template-calibrated UVFaceFusion have AST geometry/readout scores; the 11-subject scanner subset also has 468-point whole, nose, and eye results detailed above. VGGTFace scanner ratio is available, but native metric surface scale remains unvalidated. |
| Failures and topology | Browser v11.2 accepted 96/96 outputs, used no baseline fallback, and its native guard returned zero-flip meshes. All frontier meshes loaded with expected topology on 96/96 subjects. A separate exploratory template-relative orientation audit found mean disagreement counts of 23/13,632 faces for UVFaceFusion, 207/10,275 for VGGTFace (p90 605, max 1,769), and 47/9,976 for MICA; no mesh exceeded the audit's near-degenerate threshold. | **v11.2 runtime guard is characterized.** Competitor numbers are a canonical-template orientation diagnostic, not their native guard/failure rates; see `artifacts/v11_2_paired_ast_topology_audit.json`. |
| View-count sensitivity | Production function replays all 2,496 subsets from the same five photos on 96 AST subjects. For 2/3/4 views it returns B0. Across subjects, mean whole RMSE was 6.140/7.047/7.431 mm; for the five-view v11.2 result it was 7.413 mm (same-input B0 7.695 mm). The five-view v11.2 nose score was 6.856 mm versus 7.722 mm for the four-view B0 subset mean. | **Measured for v11.2/B0 on all subsets of these five views.** It exposes view-selection sensitivity in B0 and the <5 fallback gate. It is not an accuracy curve for natural capture sequences or frontier models, and >5 inputs are not present in this AST replay. |
| Uncertainty calibration | Production v11.2 reports Q90 = 6.784 mm and rated all 96 subjects high reliability. Against the direct AST whole-RMSE definition, only 17.7% of subjects were at or below Q90. | **Poor empirical coverage on this external AST cohort.** This is an out-of-domain check; reliability class and metric-bound coverage are distinct signals. |
| Latency, memory, and download on target device | Local Windows Node/Vite production-function replay: AST model-stage mean 159 ms, median 138 ms, p90 271 ms; RealDenseFace model-stage timing mean 257 ms, median 243 ms, p90 398 ms. The shipped weight binary is **2,195,148 bytes**; its metadata file is **107,907 bytes**, for **2,303,055 bytes** of uncompressed model assets. Requested iPhone baseline: **iPhone 14 or newer, iOS 18**; secondary Android baseline: **2021 or newer**. Two incomplete Node/Vite memory runs exceeded 1.9 GiB before being stopped. | These are desktop harness timings and model asset sizes, not phone end-to-end measurements or actual compressed network transfer. Neither incomplete memory run gives valid peak or per-scan model memory. No iPhone or Android handset is currently connected or visible in the workstation inventory, and Android `adb` is unavailable here. Target-device profiling and comparable competitor memory/runtime remain open. |
| Texture quality | CGF-Net v11.2 predicts geometry only; Face Studio's separate photo-to-UV bake was evaluated at the app's production **1024×1024** texture size. Every one of the 96 AST subjects has each of its five photo slots held out once (480 frames total); the held-out image is excluded from the color bake but remains in v11.2 geometry/high-pass features. | Across all holdouts, projected sRGB RGB MAE was **25.33/255** (subject bootstrap 95% CI **23.50–27.26**); mean texture coverage over visible held-out face pixels was **45.35%**, and **308/480** frames had <50% coverage. Coverage by photo slot was **59.34%, 48.05%, 44.65%, 37.70%, and 37.03%**; every frame in slots 3 and 4 was below 50%. For the same deterministic one-per-person holdout set, the 1024 bake scored 23.41/255 vs 23.45/255 at 256; paired change −0.042 [95% CI −0.106, +0.023]. This is cross-view photometric consistency, not albedo ground truth or a human naturalness rating. Blinded texture naturalness review remains open. |
| Expression reconstruction/control | Current production call refines a fused landmark mesh; it has no expression condition or animation output. Current AST evaluation uses neutral renders. | **No on-demand smile generation.** Captured expression may be present in the reconstructed input geometry, but preservation accuracy is unmeasured. Frontier papers' expression-preservation claims do not demonstrate expression editing. |

## Findings across cohorts and remaining evidence

The same-input AST benchmark and scanner validation show a domain-dependent result. UVFaceFusion has lower scale-normalized dense-surface Chamfer than shipped v11.2 by 0.1365 mm (95% paired CI −0.1433 to −0.1300), with all 96 subjects favoring UVFaceFusion; the template-calibrated absolute estimate also favors it but retains unit uncertainty. VGGTFace and the five-view MICA mean score worse than v11.2 on the AST scale-normalized surface diagnostic. On 11 scan-validation subjects, v11.2 ratio MAPE (17.57%) is worse than UVFaceFusion (7.82%), VGGTFace (12.93%), and the prior Face Studio path (15.09%). The browser v11.2 binary's direct AST no-fit whole/nose RMSE is 7.413/6.856 mm, and its Q90 value covers only 17.7% of whole-RMSE cases on AST-Face. The scanner result is small and uses scan-derived landmarks rather than manual clinical measurements.

Remaining gaps are a larger same-input physical-scan cohort with dense raw-surface scoring across all four methods (the 11-subject RealDenseFace comparison maps every model, including full-mesh MICA, to registered FLAME points rather than raw scanner geometry), validation of UVFaceFusion's template-derived metric conversion (4.43 mm mean, 8.59 mm p95 residual), any validated metric conversion for VGGTFace, view-count curves for frontier models and natural capture trajectories (and v11.2 with more than five available views), competitor native failure/topology rates, actual target-device/browser end-to-end latency and peak memory, comparable competitor runtime and memory, and blinded texture naturalness review. The requested target is iPhone 14 or newer on iOS 18, with Android 2021+ as a secondary target; no handset is connected or visible here, and the user said it is unavailable to connect at the moment. The local one-subject Node/Vite memory attempt exceeded 1.9 GiB without finishing; it does not answer the single-scan model-memory or target-device question. The 3DWF v11.2-versus-correction result remains an auxiliary comparison. The checkpoint-only 3.3899/1.8885 mm AST value should not substitute for the production browser replay score.

## Reproduction artifacts

The paths below document the original research workspace. Some benchmark scripts and generated records are local to that workspace. This Markdown includes their aggregate findings. Source images, reconstructed face meshes, and per-person records are retained in the local evaluation workspace.

- `research/run_v11_2_browser_ast_replay.py` runs the shipped Float16 browser model on the 96 shared five-photo AST identities and checks every source image hash.
- `research/score_v11_2_paired_ast_frontier.py` computes the direct v11.2 errors, app readouts, calibration coverage, and the paired scale-normalized surface diagnostic.
- `research/score_v11_2_ast_mica_metric.py` transfers MICA's released metric mesh into 468 Face Studio canonical UV points and compares it with v11.2 after the same rigid seven-anchor alignment without scale fitting.
- `research/run_v11_2_realdenseface_replay.py` runs the actual shipped v11.2 browser binary on the 11 five-view-complete RealDenseFace validation subjects, verifies each image hash, and asserts no baseline fallback.
- `research/score_v11_2_realdenseface.py` compares the exact production v11.2 measurement output with the existing same-input scan-derived UVFaceFusion/VGGTFace measurements and paired subject bootstrap intervals.
- `python research/run_mica_multiface.py --data research-data --capture-set artifacts/v11_2_realdenseface_mica_fullmesh/capture --all-subjects --mesh-dir artifacts/v11_2_realdenseface_mica_fullmesh/meshes --device cuda` regenerates the released MICA five-view meshes for the exact 11 matched RealDenseFace photo sets. The capture manifest stores each expected SHA-256.
- `research/score_v11_2_realdenseface_mica_fullmesh.py` verifies source hashes and mesh topology, maps each MICA mesh to the shared 468 Face Studio locations, computes no-scale and scale-aligned scan scores, and adds a template-relative topology diagnostic.
- `research/derive_uvfacefusion_metric_unit_from_flame.py` estimates one UVFaceFusion unit conversion from canonical UVFaceFusion and MICA/FLAME templates only; it does not use AST subject outputs or references.
- `research/score_v11_2_ast_uvfacefusion_metric.py` scores the 96 UVFaceFusion outputs with that frozen template-derived conversion and the same rigid seven-anchor alignment, without subject-scale fitting. Treat the score as exploratory due to the residual between canonical templates.
- `research/run_v11_2_ast_view_count_sweep.py` replays all 2,496 fixed subsets of 2–5 photos through the production v11.2 function; `research/score_v11_2_ast_view_count_sweep.py` computes subject-level summaries and paired bootstrap intervals.
- `research/audit_v11_2_paired_ast_topology.py` runs the exploratory canonical-template face-orientation/degeneracy audit.
- `research/evaluate_v11_2_ast_texture_holdout.py 0 1024` runs all five 1024×1024 texture holdouts for all 96 AST subjects. The optional first argument limits the subject count and uses one deterministic held-out view per subject when nonzero; the second argument selects texture resolution.
- `artifacts/cgf_v11_2_browser_ast_pairs.f32` and its `.audit.json` hold the per-subject production baseline/output and runtime audit.
- `artifacts/v11_2_paired_ast_frontier_comparison.json` holds complete per-subject scores, summaries, and paired bootstrap intervals.
- `artifacts/v11_2_ast_mica_metric_comparison.json` holds per-subject metric MICA/v11.2/B0 measurements and paired bootstrap intervals.
- `artifacts/v11_2_realdenseface_frontier_comparison.json` holds per-subject exact shipped-v11.2 scanner results and same-input baseline comparisons; `artifacts/v11_2_realdenseface_pairs.f32.audit.json` records production engine/fallback status and measurement timing for each subject.
- `artifacts/uvfacefusion_flame_metric_unit_check.json` records the template-only unit conversion and residual; `artifacts/v11_2_ast_uvfacefusion_template_metric_comparison.json` records the 96-subject paired results and bootstrap intervals.
- `artifacts/v11_2_ast_view_count_sweep.json` holds each subject/subset's direct errors, input hashes, engine/fallback, and subject-level bootstrap summaries.
- `artifacts/v11_2_ast_texture_holdout.json` holds all 96 texture holdout cases, source-image hashes, RGB errors, visible-face coverage, and subject bootstrap interval.
- `artifacts/v11_2_ast_texture_holdout_1024_all_five_views.json` holds all 480 production-resolution holdout cases, source hashes, per-slot coverage/errors, and subject-level bootstrap interval; `artifacts/v11_2_ast_texture_holdout_1024_one_per_subject.json` preserves the paired 256-vs-1024 one-holdout-per-person resolution check.
- `artifacts/v11_2_paired_ast_topology_audit.json` holds per-subject orientation diagnostics for all five output meshes.

## Research sources

- [RealDenseFace-Ava256 dataset card](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256) describes the multi-view Ava-256 images and per-frame FLAME registrations; it notes that registration and segmentation annotations are automatically generated and may contain errors.
- [UVFaceFusion paper and supplementary evaluation](https://arxiv.org/abs/2607.18798)
- [UVFaceFusion official code/export path](https://github.com/grignarder/UVFaceFusion/blob/main/infer.py)
- [VGGTFace paper](https://arxiv.org/abs/2511.20366)
- [VGGTFace official code/export path](https://github.com/grignarder/vggtface/blob/main/vggtface_infer.py)
- [NoW metric evaluation protocol](https://now.is/metricalevaluation.html)
- [MICA: Towards Metrical Reconstruction of Human Faces](https://arxiv.org/abs/2204.06607)
- [Official MICA repository and model](https://github.com/Zielon/MICA)

## Full aggregate results appendix

The saved protocols, aggregate statistics, paired differences, uncertainty intervals, and limitations are transcribed below at their stored precision. Each section names its source record. The four-anchor MICA readout and full-mesh MICA measurements use different correspondences, so both are retained.

<details>
<summary>Paired AST geometry, measurements, calibration and runtime</summary>

Source: `artifacts/v11_2_paired_ast_frontier_comparison.json`

```json
{
  "dataset": "AST-Face registered 468-point meshes and standardized dense surfaces",
  "subjects": 96,
  "inputProtocol": "All five exact RGB frame SHA-256 values match the AST replay for UVFaceFusion, VGGTFace, and the five-view MICA mean.",
  "v11_2Method": "Configured browser v11.2 Float16 binary through maybeApplyCgfNetV10; 96/96 used cgf-net-v10 with no fallback.",
  "absoluteNoScanFit": {
    "protocol": "Direct corresponding-vertex errors in the registered AST coordinate frame; no rigid alignment and no scale fitting.",
    "v11_2": {
      "wholeRmseMm": 7.412661728934739,
      "wholeMeanVertexErrorMm": 6.6962279061012495,
      "noseRmseMm": 6.856390558937197,
      "eyeRmseMm": 3.4022669241775474,
      "alarWidthAbsErrorMm": 5.453994559148627,
      "icdAbsErrorMm": 1.5783634608326869,
      "alarIcdRatioAbsRelativeErrorPercent": 18.23778824022292,
      "conformalQ90Mm": 6.783929999999999,
      "latencyMs": 158.8322916666667,
      "q90WholeRmseEmpiricalCoverage": 0.17708333333333334,
      "q90WholeVertexMeanErrorEmpiricalCoverage": 0.6458333333333334,
      "baselineB0NoScanFit": {
        "wholeRmseMm": 7.694999416243007,
        "wholeMeanVertexErrorMm": 6.99242236829712,
        "noseRmseMm": 8.085172884199787,
        "eyeRmseMm": 3.3425892737536667,
        "alarWidthAbsErrorMm": 4.820130574850657,
        "icdAbsErrorMm": 1.668592301364938,
        "alarIcdRatioAbsRelativeErrorPercent": 16.98318004352462
      },
      "pairedV11_2MinusB0WholeRmseMm": {
        "mean": -0.2823376873082695,
        "bootstrap95Ci": [
          -0.31711952201793586,
          -0.24776864654688543
        ],
        "subjectsV11_2Better": 91,
        "subjectsV11_2Worse": 5
      },
      "actualBrowserDisplayedReadouts": {
        "protocol": "Exact production statsPatch clinicalMetrics versus scan-derived alar width, ICD, and ratio; no alignment or scale fit.",
        "summary": {
          "alarWidthMm": 47.221234801776994,
          "alarWidthAbsErrorMm": 6.626825685488623,
          "icdMm": 36.81056104224194,
          "icdAbsErrorMm": 1.5783634725522884,
          "alarIcdRatio": 1.2829356174347342,
          "alarIcdRatioAbsRelativeErrorPercent": 21.24245596143638,
          "pnCurvedRatio": 1.3625967899476155
        }
      },
      "rigid7AnchorNoScaleSensitivity": {
        "alignment": "One rigid Kabsch transform from the seven fixed AST semantic anchors; scale preserved.",
        "v11_2MeanWholeRmseMm": 7.384733533129449,
        "b0MeanWholeRmseMm": 7.568975377940074,
        "v11_2MeanNoseRmseMm": 3.8562191619271373,
        "v11_2MeanEyeRmseMm": 2.9530082018541406
      }
    }
  },
  "scaleNormalizedDenseSurfaceDiagnostic": {
    "protocol": "12000 uniform triangle-area samples per mesh, 1 repeats averaged; isotropic scale normalization followed by trimmed rigid ICP; symmetric sampled Chamfer in mm. Diagnostic, not absolute-size accuracy.",
    "summary": {
      "Production v11.2": {
        "chamfer_l1_mm": {
          "subjects": 96,
          "mean": 0.3738215998209304,
          "median": 0.369521309165478,
          "p90": 0.43883891826997884
        },
        "chamfer_l2_mm": {
          "subjects": 96,
          "mean": 0.48869635179558807,
          "median": 0.4826557657710733,
          "p90": 0.5656225390523548
        },
        "p95_mm": {
          "subjects": 96,
          "mean": 0.9289058092122612,
          "median": 0.9191776411567136,
          "p90": 1.094808259964004
        },
        "scale": {
          "subjects": 96,
          "mean": 0.09107948804416344,
          "median": 0.09097516348399409,
          "p90": 0.09733712016857268
        }
      },
      "B0 five-view fusion": {
        "chamfer_l1_mm": {
          "subjects": 96,
          "mean": 0.39954879771049434,
          "median": 0.39581002506444807,
          "p90": 0.4677126341996959
        },
        "chamfer_l2_mm": {
          "subjects": 96,
          "mean": 0.5115355131639782,
          "median": 0.5063864983385405,
          "p90": 0.5893795196323576
        },
        "p95_mm": {
          "subjects": 96,
          "mean": 0.9569396587884501,
          "median": 0.9444455193103777,
          "p90": 1.1286010936025654
        },
        "scale": {
          "subjects": 96,
          "mean": 0.09141260692488123,
          "median": 0.09111469624633023,
          "p90": 0.09773141419082743
        }
      },
      "UVFaceFusion": {
        "chamfer_l1_mm": {
          "subjects": 96,
          "mean": 0.2372866370834139,
          "median": 0.22829517242832043,
          "p90": 0.2911615893949523
        },
        "chamfer_l2_mm": {
          "subjects": 96,
          "mean": 0.326337206200937,
          "median": 0.3165586262678379,
          "p90": 0.41792628797257303
        },
        "p95_mm": {
          "subjects": 96,
          "mean": 0.5523892790559253,
          "median": 0.5382611645854324,
          "p90": 0.7091909952324476
        },
        "scale": {
          "subjects": 96,
          "mean": 1.000552918206464,
          "median": 1.0005781683484607,
          "p90": 1.058382904898734
        }
      },
      "VGGTFace": {
        "chamfer_l1_mm": {
          "subjects": 96,
          "mean": 1.7510274939896597,
          "median": 1.7677263940429833,
          "p90": 1.9405509743680973
        },
        "chamfer_l2_mm": {
          "subjects": 96,
          "mean": 2.143987307002558,
          "median": 2.146763725031497,
          "p90": 2.348788289610168
        },
        "p95_mm": {
          "subjects": 96,
          "mean": 4.224556578046744,
          "median": 4.245704148660258,
          "p90": 4.608396517993475
        },
        "scale": {
          "subjects": 96,
          "mean": 3.4907649013353237,
          "median": 2.9489261501313626,
          "p90": 4.549014997351417
        }
      },
      "MICA five-view mean": {
        "chamfer_l1_mm": {
          "subjects": 96,
          "mean": 1.783222810919258,
          "median": 1.7646936541183933,
          "p90": 1.9421751816883552
        },
        "chamfer_l2_mm": {
          "subjects": 96,
          "mean": 2.2189730520055844,
          "median": 2.1966623796789393,
          "p90": 2.40862199785745
        },
        "p95_mm": {
          "subjects": 96,
          "mean": 4.552598149571932,
          "median": 4.502285439678852,
          "p90": 5.039027988954943
        },
        "scale": {
          "subjects": 96,
          "mean": 0.005482022661303772,
          "median": 0.00549936846984117,
          "p90": 0.0058197079586008
        }
      }
    },
    "pairedToProductionV11_2": {
      "UVFaceFusion": {
        "subjects": 96,
        "methodMinusV11_2MeanChamferL1Mm": -0.13653496273751645,
        "pairedBootstrap95CiMm": [
          -0.14333818768229994,
          -0.12996651557933545
        ],
        "subjectsBetterThanV11_2": 96,
        "subjectsWorseThanV11_2": 0
      },
      "VGGTFace": {
        "subjects": 96,
        "methodMinusV11_2MeanChamferL1Mm": 1.3772058941687295,
        "pairedBootstrap95CiMm": [
          1.3409006266851162,
          1.411799838251558
        ],
        "subjectsBetterThanV11_2": 0,
        "subjectsWorseThanV11_2": 96
      },
      "MICA five-view mean": {
        "subjects": 96,
        "methodMinusV11_2MeanChamferL1Mm": 1.4094012110983278,
        "pairedBootstrap95CiMm": [
          1.3903932707306719,
          1.428084263407938
        ],
        "subjectsBetterThanV11_2": 0,
        "subjectsWorseThanV11_2": 96
      }
    }
  },
  "runtimeAndFailures": {
    "harness": "Local Windows Node/Vite production-function replay; JavaScript CPU, not a mobile or end-to-end capture benchmark.",
    "subjects": 96,
    "fallbackSubjects": 0,
    "acceptedProductionSubjects": 96,
    "finalTriangleFlips": 0,
    "meanModelLatencyMs": 158.8322916666667,
    "medianModelLatencyMs": 138.05,
    "p90ModelLatencyMs": 270.8,
    "browserWeightBytes": 2195148
  }
}
```

</details>

<details>
<summary>AST metric MICA comparison</summary>

Source: `artifacts/v11_2_ast_mica_metric_comparison.json`

```json
{
  "dataset": "96 AST-Face subjects with exact five-photo MICA and browser-v11.2 replays",
  "inputIntegrity": "MICA's five per-subject photo SHA-256 values equal the AST replay hashes for all 96 subjects; browser v11.2 used the shipped binary for all 96.",
  "metricScale": "MICA PLY coordinates are the released metric MICA output in millimeters; divide by 10 to compare in Face Studio/registered AST centimeters. No isotropic scale is fitted.",
  "mapping": "Map the 468 Face Studio canonical positions to the shared FLAME UV template, then barycentrically transfer those UV points to the MICA mesh. The UV template projection gap is recorded; every MICA UV query must lie in exactly one triangle.",
  "alignment": "One proper rigid Kabsch transform, no scale, estimated from the same fixed seven semantic AST anchors [33, 133, 263, 362, 2, 61, 291] for v11.2, B0, and MICA; errors are reported after that alignment in millimeters. This is a secondary anchor-aligned metric, separate from the direct no-alignment v11.2 score.",
  "uvTemplateProjectionGapCm": {
    "mean": 0.02894612273996667,
    "p95": 0.0816860335056392,
    "max": 0.1429742730540503
  },
  "bootstrap": {
    "method": "paired subject bootstrap",
    "resamples": 10000,
    "seed": 20261229
  },
  "subjects": 96,
  "summary": {
    "v11_2": {
      "wholeRmseMm": 7.384733533129449,
      "wholeMeanPointErrorMm": 6.10638322963914,
      "noseRmseMm": 3.8562191619271373,
      "eyeRmseMm": 2.9530082018541406,
      "alarWidthAbsErrorMm": 5.453994559148629,
      "icdAbsErrorMm": 1.5783634608326855,
      "alarIcdRatioAbsRelativeErrorPercent": 18.23778824022292
    },
    "B0": {
      "wholeRmseMm": 7.568975377940074,
      "wholeMeanPointErrorMm": 6.286534385683942,
      "noseRmseMm": 4.809307074983784,
      "eyeRmseMm": 3.0209034607304,
      "alarWidthAbsErrorMm": 4.820130574850657,
      "icdAbsErrorMm": 1.6685923013649362,
      "alarIcdRatioAbsRelativeErrorPercent": 16.98318004352462
    },
    "MICA5ViewMeanMetric": {
      "wholeRmseMm": 7.233069959638262,
      "wholeMeanPointErrorMm": 6.1173457045769775,
      "noseRmseMm": 5.166441349474884,
      "eyeRmseMm": 5.544276754522483,
      "alarWidthAbsErrorMm": 3.4505054626287586,
      "icdAbsErrorMm": 3.2713076035341704,
      "alarIcdRatioAbsRelativeErrorPercent": 15.450421628400676
    }
  },
  "pairedToV11_2": {
    "B0MinusV11_2": {
      "wholeRmseMm": {
        "mean": 0.18424184481062564,
        "bootstrap95Ci": [
          0.15025671795874368,
          0.21863743854964737
        ],
        "subjectsCandidateBetter": 14,
        "subjectsCandidateWorse": 82,
        "subjectsTied": 0
      },
      "wholeMeanPointErrorMm": {
        "mean": 0.18015115604480292,
        "bootstrap95Ci": [
          0.14837969875015572,
          0.21200763941553544
        ],
        "subjectsCandidateBetter": 16,
        "subjectsCandidateWorse": 80,
        "subjectsTied": 0
      },
      "noseRmseMm": {
        "mean": 0.953087913056648,
        "bootstrap95Ci": [
          0.8860852049769181,
          1.0182799835957344
        ],
        "subjectsCandidateBetter": 0,
        "subjectsCandidateWorse": 96,
        "subjectsTied": 0
      },
      "eyeRmseMm": {
        "mean": 0.06789525887625993,
        "bootstrap95Ci": [
          0.043190104557865164,
          0.09230036769822347
        ],
        "subjectsCandidateBetter": 27,
        "subjectsCandidateWorse": 69,
        "subjectsTied": 0
      },
      "alarWidthAbsErrorMm": {
        "mean": -0.6338639842979727,
        "bootstrap95Ci": [
          -0.7021817869666672,
          -0.56779785400938
        ],
        "subjectsCandidateBetter": 93,
        "subjectsCandidateWorse": 3,
        "subjectsTied": 0
      },
      "icdAbsErrorMm": {
        "mean": 0.09022884053225082,
        "bootstrap95Ci": [
          0.05962605182085778,
          0.12037156652826493
        ],
        "subjectsCandidateBetter": 21,
        "subjectsCandidateWorse": 75,
        "subjectsTied": 0
      },
      "alarIcdRatioAbsRelativeErrorPercent": {
        "mean": -1.2546081966983007,
        "bootstrap95Ci": [
          -1.3745802214579392,
          -1.1351830260156865
        ],
        "subjectsCandidateBetter": 93,
        "subjectsCandidateWorse": 3,
        "subjectsTied": 0
      }
    },
    "MICA5ViewMeanMetricMinusV11_2": {
      "wholeRmseMm": {
        "mean": -0.1516635734911863,
        "bootstrap95Ci": [
          -0.3069033315887204,
          0.0117815351282356
        ],
        "subjectsCandidateBetter": 54,
        "subjectsCandidateWorse": 42,
        "subjectsTied": 0
      },
      "wholeMeanPointErrorMm": {
        "mean": 0.010962474937837169,
        "bootstrap95Ci": [
          -0.12648132651892843,
          0.1490885595617811
        ],
        "subjectsCandidateBetter": 49,
        "subjectsCandidateWorse": 47,
        "subjectsTied": 0
      },
      "noseRmseMm": {
        "mean": 1.310222187547748,
        "bootstrap95Ci": [
          1.1559648274179333,
          1.4624716867260816
        ],
        "subjectsCandidateBetter": 5,
        "subjectsCandidateWorse": 91,
        "subjectsTied": 0
      },
      "eyeRmseMm": {
        "mean": 2.5912685526683426,
        "bootstrap95Ci": [
          2.4976443697664834,
          2.6857964660692017
        ],
        "subjectsCandidateBetter": 0,
        "subjectsCandidateWorse": 96,
        "subjectsTied": 0
      },
      "alarWidthAbsErrorMm": {
        "mean": -2.003489096519871,
        "bootstrap95Ci": [
          -2.7166562981592923,
          -1.3210203809578762
        ],
        "subjectsCandidateBetter": 69,
        "subjectsCandidateWorse": 27,
        "subjectsTied": 0
      },
      "icdAbsErrorMm": {
        "mean": 1.692944142701485,
        "bootstrap95Ci": [
          1.4047637479940083,
          1.9834002485607989
        ],
        "subjectsCandidateBetter": 14,
        "subjectsCandidateWorse": 82,
        "subjectsTied": 0
      },
      "alarIcdRatioAbsRelativeErrorPercent": {
        "mean": -2.787366611822243,
        "bootstrap95Ci": [
          -4.504322915324413,
          -1.095998787320873
        ],
        "subjectsCandidateBetter": 60,
        "subjectsCandidateWorse": 36,
        "subjectsTied": 0
      }
    }
  }
}
```

</details>

<details>
<summary>AST template-calibrated UVFaceFusion comparison</summary>

Source: `artifacts/v11_2_ast_uvfacefusion_template_metric_comparison.json`

```json
{
  "protocol": "UVFaceFusion fixed unit conversion from canonical template only, then same seven-anchor rigid pose alignment with no subject-specific scale fit. The template conversion is exploratory because corresponding-template residual is nonzero.",
  "unitCalibration": {
    "protocol": "Template-only map of the same 468 canonical UV queries to UVFaceFusion's canonical mesh and Pixel3DMM/MICA's FLAME head template. One isotropic scale plus rigid fit is estimated on templates only; no AST subject, scan, or reconstruction output is used.",
    "metricContract": "MICA inference writes FLAME vertices multiplied by 1000 as millimeters; Pixel3DMM/MICA template coordinates are meters. UVFaceFusion output is canonicalized to its fixed template coordinates in official infer.py.",
    "queryCount": 468,
    "uvFaceFusionUnitsToMeters": 0.10718979739345208,
    "uvFaceFusionUnitsToMillimeters": 107.18979739345208,
    "templateResidualMm": {
      "mean": 4.434377633638304,
      "median": 3.858581817325026,
      "p90": 7.60684243528991,
      "p95": 8.586013737769083,
      "max": 11.781379577493137
    },
    "canonicalToUvFaceFusionTemplateProjectionGapCm": {
      "mean": 0.02894612273996667,
      "p95": 0.0816860335056392,
      "max": 0.1429742730540503
    }
  },
  "centimetersPerUvFaceFusionUnit": 10.718979739345208,
  "alignmentAnchors": [
    33,
    133,
    263,
    362,
    2,
    61,
    291
  ],
  "templateProjectionGapCm": {
    "mean": 0.02894612273996667,
    "p95": 0.0816860335056392,
    "max": 0.1429742730540503
  },
  "subjects": 96,
  "summary": {
    "v11_2": {
      "wholeRmseMm": 7.384733533129449,
      "wholeMeanPointErrorMm": 6.10638322963914,
      "noseRmseMm": 3.8562191619271373,
      "eyeRmseMm": 2.9530082018541406,
      "alarWidthAbsErrorMm": 5.453994559148629,
      "icdAbsErrorMm": 1.5783634608326855,
      "alarIcdRatioAbsRelativeErrorPercent": 18.23778824022292
    },
    "UVFaceFusionTemplateMetric": {
      "wholeRmseMm": 4.886301358770646,
      "wholeMeanPointErrorMm": 4.168236686350395,
      "noseRmseMm": 4.978495195044154,
      "eyeRmseMm": 2.680469376567073,
      "alarWidthAbsErrorMm": 2.747108799599669,
      "icdAbsErrorMm": 0.9305486203459697,
      "alarIcdRatioAbsRelativeErrorPercent": 7.384873755271734
    }
  },
  "pairedToV11_2": {
    "UVFaceFusionTemplateMetricMinusV11_2": {
      "wholeRmseMm": {
        "mean": -2.4984321743588036,
        "bootstrap95Ci": [
          -2.6416538082596257,
          -2.3547701562351935
        ],
        "subjectsCandidateBetter": 96,
        "subjectsCandidateWorse": 0
      },
      "wholeMeanPointErrorMm": {
        "mean": -1.9381465432887446,
        "bootstrap95Ci": [
          -2.0674973392357283,
          -1.8084467326742035
        ],
        "subjectsCandidateBetter": 96,
        "subjectsCandidateWorse": 0
      },
      "noseRmseMm": {
        "mean": 1.1222760331170163,
        "bootstrap95Ci": [
          0.957132015328457,
          1.2859608146338728
        ],
        "subjectsCandidateBetter": 10,
        "subjectsCandidateWorse": 86
      },
      "eyeRmseMm": {
        "mean": -0.27253882528706724,
        "bootstrap95Ci": [
          -0.36946377619381704,
          -0.17417842588169255
        ],
        "subjectsCandidateBetter": 72,
        "subjectsCandidateWorse": 24
      },
      "alarWidthAbsErrorMm": {
        "mean": -2.7068857595489604,
        "bootstrap95Ci": [
          -3.337971078859182,
          -2.0732225385172645
        ],
        "subjectsCandidateBetter": 75,
        "subjectsCandidateWorse": 21
      },
      "icdAbsErrorMm": {
        "mean": -0.6478148404867158,
        "bootstrap95Ci": [
          -0.8857257874689322,
          -0.41428297588335994
        ],
        "subjectsCandidateBetter": 72,
        "subjectsCandidateWorse": 24
      },
      "alarIcdRatioAbsRelativeErrorPercent": {
        "mean": -10.852914484951185,
        "bootstrap95Ci": [
          -12.458631232373326,
          -9.242928732255287
        ],
        "subjectsCandidateBetter": 86,
        "subjectsCandidateWorse": 10
      }
    }
  }
}
```

</details>

<details>
<summary>UVFaceFusion fixed unit audit</summary>

Source: `artifacts/uvfacefusion_flame_metric_unit_check.json`

```json
{
  "protocol": "Template-only map of the same 468 canonical UV queries to UVFaceFusion's canonical mesh and Pixel3DMM/MICA's FLAME head template. One isotropic scale plus rigid fit is estimated on templates only; no AST subject, scan, or reconstruction output is used.",
  "metricContract": "MICA inference writes FLAME vertices multiplied by 1000 as millimeters; Pixel3DMM/MICA template coordinates are meters. UVFaceFusion output is canonicalized to its fixed template coordinates in official infer.py.",
  "queryCount": 468,
  "uvFaceFusionUnitsToMeters": 0.10718979739345208,
  "uvFaceFusionUnitsToMillimeters": 107.18979739345208,
  "templateResidualMm": {
    "mean": 4.434377633638304,
    "median": 3.858581817325026,
    "p90": 7.60684243528991,
    "p95": 8.586013737769083,
    "max": 11.781379577493137
  },
  "canonicalToUvFaceFusionTemplateProjectionGapCm": {
    "mean": 0.02894612273996667,
    "p95": 0.0816860335056392,
    "max": 0.1429742730540503
  }
}
```

</details>

<details>
<summary>AST topology</summary>

Source: `artifacts/v11_2_paired_ast_topology_audit.json`

```json
{
  "protocol": "Rigidly align each output mesh to its own fixed canonical template with a proper rotation only, then count face normal dot products <= 0 and near-degenerate areas (<=1e-8 times subject median area). This is an exploratory template-relative orientation diagnostic, not a model-native runtime flip guard.",
  "subjects": 96,
  "summary": {
    "Production v11.2": {
      "subjects": 96,
      "meanOrientationDisagreementFaces": 0.3854166666666667,
      "medianOrientationDisagreementFaces": 0.0,
      "p90OrientationDisagreementFaces": 1.5,
      "maxOrientationDisagreementFaces": 4,
      "maxNearDegenerateFaces": 0,
      "faceCount": 898
    },
    "B0 five-view fusion": {
      "subjects": 96,
      "meanOrientationDisagreementFaces": 0.20833333333333334,
      "medianOrientationDisagreementFaces": 0.0,
      "p90OrientationDisagreementFaces": 1.0,
      "maxOrientationDisagreementFaces": 2,
      "maxNearDegenerateFaces": 0,
      "faceCount": 898
    },
    "UVFaceFusion": {
      "subjects": 96,
      "meanOrientationDisagreementFaces": 23.46875,
      "medianOrientationDisagreementFaces": 22.0,
      "p90OrientationDisagreementFaces": 33.0,
      "maxOrientationDisagreementFaces": 41,
      "maxNearDegenerateFaces": 0,
      "faceCount": 13632
    },
    "VGGTFace": {
      "subjects": 96,
      "meanOrientationDisagreementFaces": 206.54166666666666,
      "medianOrientationDisagreementFaces": 57.5,
      "p90OrientationDisagreementFaces": 604.5,
      "maxOrientationDisagreementFaces": 1769,
      "maxNearDegenerateFaces": 0,
      "faceCount": 10275
    },
    "MICA five-view mean": {
      "subjects": 96,
      "meanOrientationDisagreementFaces": 46.729166666666664,
      "medianOrientationDisagreementFaces": 47.0,
      "p90OrientationDisagreementFaces": 48.0,
      "maxOrientationDisagreementFaces": 52,
      "maxNearDegenerateFaces": 0,
      "faceCount": 9976
    }
  }
}
```

</details>

<details>
<summary>AST view count sweep</summary>

Source: `artifacts/v11_2_ast_view_count_sweep.json`

```json
{
  "dataset": "AST-Face registered 468-point meshes; same 96 subjects and exact five source photos as paired frontier comparison",
  "protocol": "Every combination of k photos from the five shared views was replayed through production fuseShape and maybeApplyCgfNetV10. Direct registered-coordinate errors; no rigid or scale fitting. For k<5 production falls back to B0.",
  "subjects": 96,
  "subsetCountByViewCount": {
    "2": 960,
    "3": 960,
    "4": 480,
    "5": 96
  },
  "summaryByViewCount": {
    "2": {
      "subsets": 960,
      "subjects": 96,
      "engineCounts": {
        "baseline": 960
      },
      "baselineWholeRmseMmMean": 6.140240521086335,
      "productionOutputWholeRmseMmMean": 6.140240521086335,
      "baselineNoseRmseMmMean": 6.515997113970321,
      "productionOutputNoseRmseMmMean": 6.515997113970321,
      "pairedWholeDeltaOutputMinusBaselineMeanMm": 0.0,
      "pairedWholeSubjectsImproved": 0
    },
    "3": {
      "subsets": 960,
      "subjects": 96,
      "engineCounts": {
        "baseline": 960
      },
      "baselineWholeRmseMmMean": 7.046800077138075,
      "productionOutputWholeRmseMmMean": 7.046800077138075,
      "baselineNoseRmseMmMean": 7.1508904318654425,
      "productionOutputNoseRmseMmMean": 7.1508904318654425,
      "pairedWholeDeltaOutputMinusBaselineMeanMm": 0.0,
      "pairedWholeSubjectsImproved": 0
    },
    "4": {
      "subsets": 480,
      "subjects": 96,
      "engineCounts": {
        "baseline": 480
      },
      "baselineWholeRmseMmMean": 7.4313484161821,
      "productionOutputWholeRmseMmMean": 7.4313484161821,
      "baselineNoseRmseMmMean": 7.722096647434514,
      "productionOutputNoseRmseMmMean": 7.722096647434514,
      "pairedWholeDeltaOutputMinusBaselineMeanMm": 0.0,
      "pairedWholeSubjectsImproved": 0
    },
    "5": {
      "subsets": 96,
      "subjects": 96,
      "engineCounts": {
        "cgf-net-v10": 96
      },
      "baselineWholeRmseMmMean": 7.694999416243007,
      "productionOutputWholeRmseMmMean": 7.412661728934739,
      "baselineNoseRmseMmMean": 8.085172884199787,
      "productionOutputNoseRmseMmMean": 6.856390558937197,
      "pairedWholeDeltaOutputMinusBaselineMeanMm": -0.2823376873082697,
      "pairedWholeSubjectsImproved": 91
    }
  },
  "predictionF32": "v11_2_ast_view_count_sweep.f32",
  "subjectLevelSummary": {
    "2": {
      "subjects": 96,
      "subsetsPerSubject": 10,
      "subjectMeanBaselineWholeRmseMm": {
        "mean": 6.1402405210863344,
        "median": 5.979142354044067,
        "p10": 5.340579524482342,
        "p90": 7.027444675288573,
        "bootstrap95Ci": [
          5.995724654438346,
          6.293379605384347
        ]
      },
      "subjectMeanOutputWholeRmseMm": {
        "mean": 6.1402405210863344,
        "median": 5.979142354044067,
        "p10": 5.340579524482342,
        "p90": 7.027444675288573,
        "bootstrap95Ci": [
          5.992318464744321,
          6.2984394843807365
        ]
      },
      "subjectMeanBaselineNoseRmseMm": {
        "mean": 6.515997113970322,
        "median": 6.398570408093544,
        "p10": 5.003315479545485,
        "p90": 8.198956706167154,
        "bootstrap95Ci": [
          6.263970674326442,
          6.774027908615581
        ]
      },
      "subjectMeanOutputNoseRmseMm": {
        "mean": 6.515997113970322,
        "median": 6.398570408093544,
        "p10": 5.003315479545485,
        "p90": 8.198956706167154,
        "bootstrap95Ci": [
          6.261037391776016,
          6.770852667282428
        ]
      }
    },
    "3": {
      "subjects": 96,
      "subsetsPerSubject": 10,
      "subjectMeanBaselineWholeRmseMm": {
        "mean": 7.046800077138074,
        "median": 6.90025151311654,
        "p10": 6.391119892307371,
        "p90": 8.059404074595022,
        "bootstrap95Ci": [
          6.922040507946674,
          7.179150794873255
        ]
      },
      "subjectMeanOutputWholeRmseMm": {
        "mean": 7.046800077138074,
        "median": 6.90025151311654,
        "p10": 6.391119892307371,
        "p90": 8.059404074595022,
        "bootstrap95Ci": [
          6.921606787054511,
          7.176794225601454
        ]
      },
      "subjectMeanBaselineNoseRmseMm": {
        "mean": 7.150890431865442,
        "median": 7.075804323566477,
        "p10": 5.957379380159404,
        "p90": 8.455444777222255,
        "bootstrap95Ci": [
          6.962187942328263,
          7.345172967583941
        ]
      },
      "subjectMeanOutputNoseRmseMm": {
        "mean": 7.150890431865442,
        "median": 7.075804323566477,
        "p10": 5.957379380159404,
        "p90": 8.455444777222255,
        "bootstrap95Ci": [
          6.96403785657063,
          7.3453925721563875
        ]
      }
    },
    "4": {
      "subjects": 96,
      "subsetsPerSubject": 5,
      "subjectMeanBaselineWholeRmseMm": {
        "mean": 7.431348416182101,
        "median": 7.27950536981113,
        "p10": 6.711250521230765,
        "p90": 8.243318197225804,
        "bootstrap95Ci": [
          7.3065417890950535,
          7.558474527868796
        ]
      },
      "subjectMeanOutputWholeRmseMm": {
        "mean": 7.431348416182101,
        "median": 7.27950536981113,
        "p10": 6.711250521230765,
        "p90": 8.243318197225804,
        "bootstrap95Ci": [
          7.304197098025982,
          7.562297444177914
        ]
      },
      "subjectMeanBaselineNoseRmseMm": {
        "mean": 7.7220966474345145,
        "median": 7.555686356911135,
        "p10": 6.716381677111121,
        "p90": 9.122201701893907,
        "bootstrap95Ci": [
          7.541392601540255,
          7.907480868258637
        ]
      },
      "subjectMeanOutputNoseRmseMm": {
        "mean": 7.7220966474345145,
        "median": 7.555686356911135,
        "p10": 6.716381677111121,
        "p90": 9.122201701893907,
        "bootstrap95Ci": [
          7.542731197895709,
          7.907403278083061
        ]
      }
    },
    "5": {
      "subjects": 96,
      "subsetsPerSubject": 1,
      "subjectMeanBaselineWholeRmseMm": {
        "mean": 7.694999416243007,
        "median": 7.583130769615969,
        "p10": 6.8870055675392745,
        "p90": 8.591298084388995,
        "bootstrap95Ci": [
          7.564281432677095,
          7.82897098888168
        ]
      },
      "subjectMeanOutputWholeRmseMm": {
        "mean": 7.412661728934739,
        "median": 7.296733217627457,
        "p10": 6.685609933903625,
        "p90": 8.350675785104741,
        "bootstrap95Ci": [
          7.2752383680146,
          7.557508733831175
        ]
      },
      "subjectMeanBaselineNoseRmseMm": {
        "mean": 8.085172884199787,
        "median": 7.900874459167955,
        "p10": 6.922292519187746,
        "p90": 9.432791480527065,
        "bootstrap95Ci": [
          7.893660140852637,
          8.276542496805645
        ]
      },
      "subjectMeanOutputNoseRmseMm": {
        "mean": 6.856390558937197,
        "median": 6.757000654268289,
        "p10": 5.793876257841817,
        "p90": 8.115140183565849,
        "bootstrap95Ci": [
          6.674866415567158,
          7.040448073413449
        ]
      }
    }
  },
  "pairedSubjectLevelDifferences": {
    "3minus2:baselineWholeRmseMm": {
      "mean": 0.9065595560517399,
      "bootstrap95Ci": [
        0.8317202233728739,
        0.9814351300149727
      ],
      "subjectsImproved": 0,
      "subjectsWorse": 96
    },
    "3minus2:outputWholeRmseMm": {
      "mean": 0.9065595560517399,
      "bootstrap95Ci": [
        0.8312328531508948,
        0.9812487368659643
      ],
      "subjectsImproved": 0,
      "subjectsWorse": 96
    },
    "3minus2:baselineNoseRmseMm": {
      "mean": 0.6348933178951209,
      "bootstrap95Ci": [
        0.504636636338599,
        0.7610532377645494
      ],
      "subjectsImproved": 16,
      "subjectsWorse": 80
    },
    "3minus2:outputNoseRmseMm": {
      "mean": 0.6348933178951209,
      "bootstrap95Ci": [
        0.5055693507770324,
        0.7620077577726744
      ],
      "subjectsImproved": 16,
      "subjectsWorse": 80
    },
    "4minus2:baselineWholeRmseMm": {
      "mean": 1.2911078950957653,
      "bootstrap95Ci": [
        1.1744765911898443,
        1.4064656399020632
      ],
      "subjectsImproved": 0,
      "subjectsWorse": 96
    },
    "4minus2:outputWholeRmseMm": {
      "mean": 1.2911078950957653,
      "bootstrap95Ci": [
        1.1759559633977457,
        1.4067324074151997
      ],
      "subjectsImproved": 0,
      "subjectsWorse": 96
    },
    "4minus2:baselineNoseRmseMm": {
      "mean": 1.2060995334641913,
      "bootstrap95Ci": [
        1.0086013583227804,
        1.397391786595122
      ],
      "subjectsImproved": 11,
      "subjectsWorse": 85
    },
    "4minus2:outputNoseRmseMm": {
      "mean": 1.2060995334641913,
      "bootstrap95Ci": [
        1.0090003204883118,
        1.4019915654191684
      ],
      "subjectsImproved": 11,
      "subjectsWorse": 85
    },
    "5minus2:baselineWholeRmseMm": {
      "mean": 1.5547588951566729,
      "bootstrap95Ci": [
        1.4106638938785812,
        1.6988303516533358
      ],
      "subjectsImproved": 1,
      "subjectsWorse": 95
    },
    "5minus2:outputWholeRmseMm": {
      "mean": 1.2724212078484032,
      "bootstrap95Ci": [
        1.1313339616183236,
        1.4140664415026765
      ],
      "subjectsImproved": 2,
      "subjectsWorse": 94
    },
    "5minus2:baselineNoseRmseMm": {
      "mean": 1.5691757702294662,
      "bootstrap95Ci": [
        1.3300163197770265,
        1.8056880483184985
      ],
      "subjectsImproved": 9,
      "subjectsWorse": 87
    },
    "5minus2:outputNoseRmseMm": {
      "mean": 0.3403934449668755,
      "bootstrap95Ci": [
        0.14756630041477004,
        0.5299404943150035
      ],
      "subjectsImproved": 35,
      "subjectsWorse": 61
    },
    "4minus3:baselineWholeRmseMm": {
      "mean": 0.3845483390440254,
      "bootstrap95Ci": [
        0.3417688599471823,
        0.42706009817746404
      ],
      "subjectsImproved": 5,
      "subjectsWorse": 91
    },
    "4minus3:outputWholeRmseMm": {
      "mean": 0.3845483390440254,
      "bootstrap95Ci": [
        0.3418344244404242,
        0.4269730851336346
      ],
      "subjectsImproved": 5,
      "subjectsWorse": 91
    },
    "4minus3:baselineNoseRmseMm": {
      "mean": 0.5712062155690706,
      "bootstrap95Ci": [
        0.5026162849537238,
        0.638092115321454
      ],
      "subjectsImproved": 6,
      "subjectsWorse": 90
    },
    "4minus3:outputNoseRmseMm": {
      "mean": 0.5712062155690706,
      "bootstrap95Ci": [
        0.5023009913392142,
        0.6391925670009371
      ],
      "subjectsImproved": 6,
      "subjectsWorse": 90
    },
    "5minus3:baselineWholeRmseMm": {
      "mean": 0.6481993391049331,
      "bootstrap95Ci": [
        0.5747622286201811,
        0.7207019293764096
      ],
      "subjectsImproved": 5,
      "subjectsWorse": 91
    },
    "5minus3:outputWholeRmseMm": {
      "mean": 0.36586165179666347,
      "bootstrap95Ci": [
        0.29784976860958173,
        0.4346182817932228
      ],
      "subjectsImproved": 15,
      "subjectsWorse": 81
    },
    "5minus3:baselineNoseRmseMm": {
      "mean": 0.9342824523343453,
      "bootstrap95Ci": [
        0.8237352685345393,
        1.0448218358559396
      ],
      "subjectsImproved": 6,
      "subjectsWorse": 90
    },
    "5minus3:outputNoseRmseMm": {
      "mean": -0.2944998729282454,
      "bootstrap95Ci": [
        -0.3663095365928171,
        -0.2219804293111611
      ],
      "subjectsImproved": 75,
      "subjectsWorse": 21
    },
    "5minus4:baselineWholeRmseMm": {
      "mean": 0.26365100006090775,
      "bootstrap95Ci": [
        0.23267109166191235,
        0.2945491836614576
      ],
      "subjectsImproved": 4,
      "subjectsWorse": 92
    },
    "5minus4:outputWholeRmseMm": {
      "mean": -0.01868668724736197,
      "bootstrap95Ci": [
        -0.05377692414272588,
        0.018052460857239393
      ],
      "subjectsImproved": 62,
      "subjectsWorse": 34
    },
    "5minus4:baselineNoseRmseMm": {
      "mean": 0.36307623676527473,
      "bootstrap95Ci": [
        0.3217871197165515,
        0.4046262390487462
      ],
      "subjectsImproved": 5,
      "subjectsWorse": 91
    },
    "5minus4:outputNoseRmseMm": {
      "mean": -0.8657060884973159,
      "bootstrap95Ci": [
        -0.905686118303982,
        -0.8247658928071311
      ],
      "subjectsImproved": 96,
      "subjectsWorse": 0
    }
  }
}
```

</details>

<details>
<summary>AST texture holdout at original resolution</summary>

Source: `artifacts/v11_2_ast_texture_holdout.json`

```json
{
  "dataset": "AST-Face exact five-photo renders, 96 subjects; hashes match the paired frontier benchmark",
  "protocol": "For each subject and each holdout view, the shipped v11.2 binary receives all five image/landmark observations for geometry; that one image is marked geometryOnly and excluded from the UV bake. The baked 256x256 texture is projected back to interior pixels of the held-out image via canonical UVs and the held-out 468 landmark triangles. Score is uncorrected sRGB RGB MAE/RMSE over pixels whose baked UV coverage is >=128. This is cross-view photometric consistency, not ground-truth albedo or subjective naturalness.",
  "subjects": 96,
  "heldoutFrames": 96,
  "textureResolution": 256,
  "summary": {
    "subjects": 96,
    "heldoutFrames": 96,
    "heldoutFrameRgbMaeMean": 23.44739282777184,
    "heldoutFrameRgbMaeMedian": 20.523356572468025,
    "subjectMeanRgbMae": 23.44739282777184,
    "subjectBootstrap95Ci": [
      21.05697022630439,
      25.990674022417277
    ],
    "meanTextureCoverageOfFrontPixelsPercent": 45.44508279563499,
    "heldoutFrameCoverageBelow50Percent": 63,
    "scope": "All 96 subjects with one deterministic held-out view per subject"
  }
}
```

</details>

<details>
<summary>AST texture holdout, 1024 run record</summary>

Source: `artifacts/v11_2_ast_texture_holdout_1024.json`

```json
{
  "dataset": "AST-Face exact five-photo renders, 96 subjects; hashes match the paired frontier benchmark",
  "protocol": "For each subject and each holdout view, the shipped v11.2 binary receives all five image/landmark observations for geometry; that one image is marked geometryOnly and excluded from the UV bake. The baked 256x256 texture is projected back to interior pixels of the held-out image via canonical UVs and the held-out 468 landmark triangles. Score is uncorrected sRGB RGB MAE/RMSE over pixels whose baked UV coverage is >=128. This is cross-view photometric consistency, not ground-truth albedo or subjective naturalness.",
  "subjects": 96,
  "heldoutFrames": 96,
  "textureResolution": 1024,
  "summary": {
    "subjects": 96,
    "heldoutFrames": 96,
    "heldoutFrameRgbMaeMean": 23.405695254107574,
    "heldoutFrameRgbMaeMedian": 20.49131379864366,
    "subjectMeanRgbMae": 23.405695254107574,
    "subjectBootstrap95Ci": [
      20.991790337294233,
      25.97086706135457
    ],
    "meanTextureCoverageOfFrontPixelsPercent": 45.073156493877434,
    "heldoutFrameCoverageBelow50Percent": 63,
    "scope": "All 96 subjects with one deterministic held-out view per subject"
  }
}
```

</details>

<details>
<summary>AST texture holdout, 1024 with one view per subject</summary>

Source: `artifacts/v11_2_ast_texture_holdout_1024_one_per_subject.json`

```json
{
  "dataset": "AST-Face exact five-photo renders, 96 subjects; hashes match the paired frontier benchmark",
  "protocol": "For each subject and each holdout view, the shipped v11.2 binary receives all five image/landmark observations for geometry; that one image is marked geometryOnly and excluded from the UV bake. The baked 256x256 texture is projected back to interior pixels of the held-out image via canonical UVs and the held-out 468 landmark triangles. Score is uncorrected sRGB RGB MAE/RMSE over pixels whose baked UV coverage is >=128. This is cross-view photometric consistency, not ground-truth albedo or subjective naturalness.",
  "subjects": 96,
  "heldoutFrames": 96,
  "textureResolution": 1024,
  "summary": {
    "subjects": 96,
    "heldoutFrames": 96,
    "heldoutFrameRgbMaeMean": 23.405695254107574,
    "heldoutFrameRgbMaeMedian": 20.49131379864366,
    "subjectMeanRgbMae": 23.405695254107574,
    "subjectBootstrap95Ci": [
      20.991790337294233,
      25.97086706135457
    ],
    "meanTextureCoverageOfFrontPixelsPercent": 45.073156493877434,
    "heldoutFrameCoverageBelow50Percent": 63,
    "scope": "All 96 subjects with one deterministic held-out view per subject"
  }
}
```

</details>

<details>
<summary>AST texture holdout, 1024 across all five views</summary>

Source: `artifacts/v11_2_ast_texture_holdout_1024_all_five_views.json`

```json
{
  "dataset": "AST-Face exact five-photo renders, 96 subjects; hashes match the paired frontier benchmark",
  "protocol": "For each subject and each holdout view, the shipped v11.2 binary receives all five image/landmark observations for geometry; that one image is marked geometryOnly and excluded from the UV bake. The baked 256x256 texture is projected back to interior pixels of the held-out image via canonical UVs and the held-out 468 landmark triangles. Score is uncorrected sRGB RGB MAE/RMSE over pixels whose baked UV coverage is >=128. This is cross-view photometric consistency, not ground-truth albedo or subjective naturalness.",
  "subjects": 96,
  "heldoutFrames": 480,
  "textureResolution": 1024,
  "summary": {
    "subjects": 96,
    "heldoutFrames": 480,
    "heldoutFrameRgbMaeMean": 25.33302025200682,
    "heldoutFrameRgbMaeMedian": 22.396472824945313,
    "subjectMeanRgbMae": 25.33302025200682,
    "subjectBootstrap95Ci": [
      23.499761591285257,
      27.257580767744116
    ],
    "meanTextureCoverageOfFrontPixelsPercent": 45.353157890749536,
    "heldoutFrameCoverageBelow50Percent": 308,
    "scope": "All 96 subjects and five deterministic held-out views per subject",
    "holdoutsPerSubject": 5,
    "byHoldoutView": {
      "0": {
        "frames": 96,
        "rgbMaeMean": 26.382905727915386,
        "coverageMeanPercent": 59.33987925869269,
        "coverageBelow50": 0
      },
      "1": {
        "frames": 96,
        "rgbMaeMean": 22.75424852297949,
        "coverageMeanPercent": 48.04961224400831,
        "coverageBelow50": 55
      },
      "2": {
        "frames": 96,
        "rgbMaeMean": 25.289808580945447,
        "coverageMeanPercent": 44.647780546714905,
        "coverageBelow50": 61
      },
      "3": {
        "frames": 96,
        "rgbMaeMean": 24.432063634501365,
        "coverageMeanPercent": 37.69879551598283,
        "coverageBelow50": 96
      },
      "4": {
        "frames": 96,
        "rgbMaeMean": 27.806074793692392,
        "coverageMeanPercent": 37.02972188834893,
        "coverageBelow50": 96
      }
    }
  },
  "holdoutsPerSubject": 5,
  "holdoutViewCounts": {
    "0": 96,
    "1": 96,
    "2": 96,
    "3": 96,
    "4": 96
  }
}
```

</details>

<details>
<summary>RealDenseFace measurement comparison</summary>

Source: `artifacts/v11_2_realdenseface_frontier_comparison.json`

```json
{
  "dataset": "RealDenseFace-Ava256 official 13-subject validation split, 11 complete five-view identities",
  "model": "Shipped public/models/cgf-net-v11.2.bin via maybeApplyCgfNetV10 in the browser production module; all outputs used cgf-net-v10 with no fallback.",
  "inputProtocol": "Same exact five photos already used for UVFaceFusion and VGGTFace. SHA-256 hashes verified against the previously frozen detector manifest. Subjects 3 and 4 are omitted from all methods because Face Studio misses a profile view.",
  "reference": "Registered scan-derived FLAME/UV-atlas ratios and dimensions; not manual clinical measurements.",
  "widthMetricNote": "ratioDerivedAlarWidthMaeMm reproduces the existing comparator protocol (predicted ratio multiplied by scan ICD). The exact v11.2 displayed alar-width and ICD readout errors are reported separately per subject.",
  "subjects": [
    1,
    2,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13
  ],
  "results": {
    "Face Studio": {
      "subjects": 11,
      "ratioMapePercent": 15.086685738311228,
      "ratioMedianPercent": 11.06891727873116,
      "ratioP90Percent": 30.19642875548243,
      "ratioDerivedAlarWidthMaeMm": 4.37350437317418
    },
    "UVFaceFusion": {
      "subjects": 11,
      "ratioMapePercent": 7.822597102355215,
      "ratioMedianPercent": 6.781851758897595,
      "ratioP90Percent": 12.501047534976184,
      "ratioDerivedAlarWidthMaeMm": 2.374088404356586
    },
    "VGGTFace": {
      "subjects": 11,
      "ratioMapePercent": 12.932136764407925,
      "ratioMedianPercent": 12.83440932505082,
      "ratioP90Percent": 19.17277682891434,
      "ratioDerivedAlarWidthMaeMm": 4.134917475140222
    },
    "Shipped v11.2": {
      "subjects": 11,
      "ratioMapePercent": 17.573478367763336,
      "ratioMedianPercent": 13.333065740809126,
      "ratioP90Percent": 34.08120212537178,
      "ratioDerivedAlarWidthMaeMm": 5.139223831560162
    }
  },
  "paired": {
    "Shipped v11.2 minus Face Studio": {
      "ratioMapeDeltaPp": 2.4867926294521108,
      "ratioMapeCi95Pp": [
        0.9515777803281101,
        3.762708660306862
      ],
      "subjectsRatioLowerError": 1,
      "subjectsRatioHigherError": 10,
      "ratioDerivedAlarWidthMaeDeltaMm": 0.7657194583859828,
      "ratioDerivedAlarWidthCi95Mm": [
        0.2608065326334634,
        1.20568229175784
      ]
    },
    "Shipped v11.2 minus UVFaceFusion": {
      "ratioMapeDeltaPp": 9.750881265408124,
      "ratioMapeCi95Pp": [
        3.9190599950737295,
        16.198954939869097
      ],
      "subjectsRatioLowerError": 1,
      "subjectsRatioHigherError": 10,
      "ratioDerivedAlarWidthMaeDeltaMm": 2.765135427203577,
      "ratioDerivedAlarWidthCi95Mm": [
        1.138170211795217,
        4.482714054784676
      ]
    },
    "Shipped v11.2 minus VGGTFace": {
      "ratioMapeDeltaPp": 4.641341603355413,
      "ratioMapeCi95Pp": [
        -3.522227511131021,
        13.187292285367961
      ],
      "subjectsRatioLowerError": 6,
      "subjectsRatioHigherError": 5,
      "ratioDerivedAlarWidthMaeDeltaMm": 1.0043063564199401,
      "ratioDerivedAlarWidthCi95Mm": [
        -1.2851969413904167,
        3.3929325058062783
      ]
    },
    "UVFaceFusion minus Face Studio": {
      "ratioMapeDeltaPp": -7.264088635956013,
      "ratioMapeCi95Pp": [
        -13.71319597765762,
        -1.914250252887436
      ],
      "subjectsRatioLowerError": 8,
      "subjectsRatioHigherError": 3,
      "ratioDerivedAlarWidthMaeDeltaMm": -1.999415968817594,
      "ratioDerivedAlarWidthCi95Mm": [
        -3.702001089474511,
        -0.5079997915139731
      ]
    },
    "UVFaceFusion minus VGGTFace": {
      "ratioMapeDeltaPp": -5.109539662052711,
      "ratioMapeCi95Pp": [
        -9.029342683178443,
        -0.19987361614776336
      ],
      "subjectsRatioLowerError": 9,
      "subjectsRatioHigherError": 2,
      "ratioDerivedAlarWidthMaeDeltaMm": -1.7608290707836367,
      "ratioDerivedAlarWidthCi95Mm": [
        -2.8719277556049914,
        -0.3840825659495147
      ]
    },
    "UVFaceFusion minus Shipped v11.2": {
      "ratioMapeDeltaPp": -9.750881265408124,
      "ratioMapeCi95Pp": [
        -16.198954939869104,
        -3.9190599950737393
      ],
      "subjectsRatioLowerError": 10,
      "subjectsRatioHigherError": 1,
      "ratioDerivedAlarWidthMaeDeltaMm": -2.765135427203577,
      "ratioDerivedAlarWidthCi95Mm": [
        -4.482714054784677,
        -1.1381702117952193
      ]
    },
    "VGGTFace minus Face Studio": {
      "ratioMapeDeltaPp": -2.1545489739033026,
      "ratioMapeCi95Pp": [
        -10.459170174035942,
        5.579880781675697
      ],
      "subjectsRatioLowerError": 5,
      "subjectsRatioHigherError": 6,
      "ratioDerivedAlarWidthMaeDeltaMm": -0.2385868980339574,
      "ratioDerivedAlarWidthCi95Mm": [
        -2.5844859264254967,
        1.9503436530924574
      ]
    },
    "VGGTFace minus UVFaceFusion": {
      "ratioMapeDeltaPp": 5.109539662052711,
      "ratioMapeCi95Pp": [
        0.1998736161477606,
        9.029342683178443
      ],
      "subjectsRatioLowerError": 2,
      "subjectsRatioHigherError": 9,
      "ratioDerivedAlarWidthMaeDeltaMm": 1.7608290707836367,
      "ratioDerivedAlarWidthCi95Mm": [
        0.3840825659495141,
        2.8719277556049896
      ]
    },
    "VGGTFace minus Shipped v11.2": {
      "ratioMapeDeltaPp": -4.641341603355413,
      "ratioMapeCi95Pp": [
        -13.187292285367963,
        3.522227511131016
      ],
      "subjectsRatioLowerError": 5,
      "subjectsRatioHigherError": 6,
      "ratioDerivedAlarWidthMaeDeltaMm": -1.0043063564199401,
      "ratioDerivedAlarWidthCi95Mm": [
        -3.3929325058062787,
        1.2851969413904123
      ]
    }
  },
  "v11_2DisplayedMeasurements": {
    "alarWidthMaeMm": 16.28454969451381,
    "icdMaeMm": 9.437342977936405,
    "latencyMsMean": 256.90000000000003
  },
  "limitations": [
    "Only 11 complete subjects; intervals are subject bootstrap and remain wide.",
    "This is a narrow nasal measurement evaluation, not full-face scan-surface accuracy.",
    "The scan references are registered mesh-derived landmarks, not clinical measurements.",
    "UVFaceFusion and VGGTFace ratios are mesh-derived; exact Face Studio displayed output is reported separately."
  ]
}
```

</details>

<details>
<summary>RealDenseFace registered geometry and MICA anchors</summary>

Source: `artifacts/v11_2_realdenseface_registered_surface_comparison.json`

```json
{
  "protocol": "Exact five input photos per subject are pixel-identical to five scan-camera images from the same registered frame; scan FLAME mesh is transferred through its UV atlas onto the 468 FaceStudio canonical locations. Model outputs are aligned by the same seven non-nasal anchors; no scale fit in the metric table.",
  "reference": "RealDenseFace-Ava256 validation split, 5023-vertex automatically registered FLAME meshes in Ava world millimeters. Registrations are automatic annotations and may contain errors; they are not raw independent scanner points.",
  "subjects": [
    1,
    2,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13
  ],
  "inputIntegrity": {
    "allExactFiveViewMatches": true,
    "v11_2AcceptedSubjects": 11
  },
  "mapping": {
    "canonicalFsToUvFaceFusionTemplateProjectionMeanMm": 0.2894612273996667,
    "canonicalFsToUvFaceFusionTemplateProjectionP95Mm": 0.816860335056392,
    "scanUvNearestVertexFallbackCount": 0,
    "vggUvNearestVertexFallbacksPerSubject": [
      2
    ],
    "uvfacefusionFixedMmPerUnit": 107.19,
    "uvfacefusionScaleIsProvisional": true
  },
  "summary": {
    "subjects": 11,
    "rigidPoseOnlyNoScaleMm": {
      "B0": {
        "wholeRmseMm": {
          "subjects": 11,
          "mean": 9.440469581343821,
          "median": 9.238884087878597,
          "p90": 11.390671328951697,
          "subjectBootstrap95Ci": [
            8.716803264449549,
            10.204908618064362
          ]
        },
        "noseRmseMm": {
          "subjects": 11,
          "mean": 8.080037888041012,
          "median": 8.09349950023513,
          "p90": 10.291307776039275,
          "subjectBootstrap95Ci": [
            6.919308836035457,
            9.235944387111184
          ]
        },
        "eyeRmseMm": {
          "subjects": 11,
          "mean": 6.629942103738299,
          "median": 6.340978977137388,
          "p90": 8.388031601896177,
          "subjectBootstrap95Ci": [
            5.625701559030748,
            7.582506630091947
          ]
        },
        "alarWidthAbsErrorMm": {
          "subjects": 11,
          "mean": 8.682653269752654,
          "median": 8.888373030802377,
          "p90": 13.784398475040039,
          "subjectBootstrap95Ci": [
            5.901323080722784,
            11.29145615811324
          ]
        },
        "icdAbsErrorMm": {
          "subjects": 11,
          "mean": 5.170566827110054,
          "median": 5.33787149359339,
          "p90": 6.976369455446964,
          "subjectBootstrap95Ci": [
            4.098723471502119,
            6.175238339698077
          ]
        },
        "alarIcdRatioRelativeErrorPercent": {
          "subjects": 11,
          "mean": 15.746417732646165,
          "median": 12.202638135733856,
          "p90": 28.88382182904654,
          "subjectBootstrap95Ci": [
            9.710476035675022,
            22.877992491968623
          ]
        }
      },
      "Shipped v11.2": {
        "wholeRmseMm": {
          "subjects": 11,
          "mean": 9.30972510404463,
          "median": 8.721358906162033,
          "p90": 11.029024237136547,
          "subjectBootstrap95Ci": [
            8.591727905729638,
            10.125935897329612
          ]
        },
        "noseRmseMm": {
          "subjects": 11,
          "mean": 8.176756989494903,
          "median": 8.030004881688777,
          "p90": 11.3810272225034,
          "subjectBootstrap95Ci": [
            7.017605124919364,
            9.34445185850228
          ]
        },
        "eyeRmseMm": {
          "subjects": 11,
          "mean": 6.682066430736052,
          "median": 6.431517333783539,
          "p90": 8.552331610865657,
          "subjectBootstrap95Ci": [
            5.668966545549903,
            7.636448143193056
          ]
        },
        "alarWidthAbsErrorMm": {
          "subjects": 11,
          "mean": 8.315552084260327,
          "median": 7.604129200158738,
          "p90": 13.533212466284066,
          "subjectBootstrap95Ci": [
            5.5708725389324325,
            10.947864564692118
          ]
        },
        "icdAbsErrorMm": {
          "subjects": 11,
          "mean": 5.246362496994683,
          "median": 5.503210228854336,
          "p90": 7.173641024109948,
          "subjectBootstrap95Ci": [
            4.200832994762693,
            6.224062647499136
          ]
        },
        "alarIcdRatioRelativeErrorPercent": {
          "subjects": 11,
          "mean": 14.766926933490952,
          "median": 11.505678294256704,
          "p90": 25.877841966481174,
          "subjectBootstrap95Ci": [
            9.17917389064095,
            21.48498580710137
          ]
        }
      },
      "UVFaceFusion template metric": {
        "wholeRmseMm": {
          "subjects": 11,
          "mean": 6.989440478813699,
          "median": 6.603810117588491,
          "p90": 8.87014663340957,
          "subjectBootstrap95Ci": [
            6.264870368446603,
            7.791490767411994
          ]
        },
        "noseRmseMm": {
          "subjects": 11,
          "mean": 3.887226750544578,
          "median": 3.994639346121196,
          "p90": 4.73088971592146,
          "subjectBootstrap95Ci": [
            3.558885467891222,
            4.213992565848226
          ]
        },
        "eyeRmseMm": {
          "subjects": 11,
          "mean": 4.730783690595279,
          "median": 4.3143877594680715,
          "p90": 5.699888254501794,
          "subjectBootstrap95Ci": [
            3.9981182879456725,
            5.573574507320408
          ]
        },
        "alarWidthAbsErrorMm": {
          "subjects": 11,
          "mean": 2.238947720959043,
          "median": 1.7754489832722484,
          "p90": 4.831742924305395,
          "subjectBootstrap95Ci": [
            1.442826987336847,
            3.2142579547882963
          ]
        },
        "icdAbsErrorMm": {
          "subjects": 11,
          "mean": 2.091488475998771,
          "median": 1.9159147353955106,
          "p90": 4.032503968903072,
          "subjectBootstrap95Ci": [
            1.2517759925183445,
            2.954495472228578
          ]
        },
        "alarIcdRatioRelativeErrorPercent": {
          "subjects": 11,
          "mean": 2.9575346044233233,
          "median": 3.020716970044568,
          "p90": 3.715131810887451,
          "subjectBootstrap95Ci": [
            2.2361786567795594,
            3.7072999519525562
          ]
        }
      }
    },
    "sevenAnchorScaleAlignedShape": {
      "B0": {
        "wholeRmseMm": {
          "subjects": 11,
          "mean": 6.574542488668541,
          "median": 6.626517450704073,
          "p90": 7.141999058728463,
          "subjectBootstrap95Ci": [
            6.275679604413032,
            6.89789402221573
          ]
        },
        "noseRmseMm": {
          "subjects": 11,
          "mean": 6.232799118909261,
          "median": 6.521601586173674,
          "p90": 7.170876378590061,
          "subjectBootstrap95Ci": [
            5.6219828067787585,
            6.839955090285862
          ]
        },
        "eyeRmseMm": {
          "subjects": 11,
          "mean": 4.069645449377521,
          "median": 4.022424712608784,
          "p90": 4.602484653005525,
          "subjectBootstrap95Ci": [
            3.755577148316893,
            4.39085154433997
          ]
        },
        "alarIcdRatioRelativeErrorPercent": {
          "subjects": 11,
          "mean": 15.746417732646186,
          "median": 12.202638135733878,
          "p90": 28.88382182904654,
          "subjectBootstrap95Ci": [
            9.710476035675034,
            22.877992491968673
          ]
        }
      },
      "Shipped v11.2": {
        "wholeRmseMm": {
          "subjects": 11,
          "mean": 6.545281987218801,
          "median": 6.508568647404272,
          "p90": 7.214284354772973,
          "subjectBootstrap95Ci": [
            6.229947212044058,
            6.869718957159977
          ]
        },
        "noseRmseMm": {
          "subjects": 11,
          "mean": 6.482572613929667,
          "median": 6.379004969544356,
          "p90": 7.869334444025846,
          "subjectBootstrap95Ci": [
            5.836496174968463,
            7.104030175335464
          ]
        },
        "eyeRmseMm": {
          "subjects": 11,
          "mean": 4.124735514336039,
          "median": 4.040449313809337,
          "p90": 4.750359675772578,
          "subjectBootstrap95Ci": [
            3.7861486319570252,
            4.460056856780095
          ]
        },
        "alarIcdRatioRelativeErrorPercent": {
          "subjects": 11,
          "mean": 14.766926933490936,
          "median": 11.505678294256683,
          "p90": 25.877841966481153,
          "subjectBootstrap95Ci": [
            9.179173890640937,
            21.484985807101367
          ]
        }
      },
      "UVFaceFusion template metric": {
        "wholeRmseMm": {
          "subjects": 11,
          "mean": 5.927723799419201,
          "median": 5.734100716373544,
          "p90": 6.6147690548132765,
          "subjectBootstrap95Ci": [
            5.506720315000308,
            6.399418196810818
          ]
        },
        "noseRmseMm": {
          "subjects": 11,
          "mean": 3.611048636127101,
          "median": 3.6452098381390154,
          "p90": 4.318468824780131,
          "subjectBootstrap95Ci": [
            3.243727003405326,
            3.9696240676997165
          ]
        },
        "eyeRmseMm": {
          "subjects": 11,
          "mean": 3.442333770854697,
          "median": 3.478278753771184,
          "p90": 3.67887020890831,
          "subjectBootstrap95Ci": [
            3.2925829641338558,
            3.5719767943888767
          ]
        },
        "alarIcdRatioRelativeErrorPercent": {
          "subjects": 11,
          "mean": 2.9575346044233153,
          "median": 3.0207169700445236,
          "p90": 3.715131810887451,
          "subjectBootstrap95Ci": [
            2.23617865677956,
            3.707299951952543
          ]
        }
      },
      "VGGTFace": {
        "wholeRmseMm": {
          "subjects": 11,
          "mean": 3.861429147693404,
          "median": 3.712433369769554,
          "p90": 4.763277918095998,
          "subjectBootstrap95Ci": [
            3.3693290054303855,
            4.489202901940189
          ]
        },
        "noseRmseMm": {
          "subjects": 11,
          "mean": 2.4935200186567905,
          "median": 2.4005455674171303,
          "p90": 2.9907605484727258,
          "subjectBootstrap95Ci": [
            2.26728243337459,
            2.726873678070971
          ]
        },
        "eyeRmseMm": {
          "subjects": 11,
          "mean": 2.7284555623150846,
          "median": 2.6817917391971267,
          "p90": 3.116697124495614,
          "subjectBootstrap95Ci": [
            2.5841013121017795,
            2.888582239604071
          ]
        },
        "alarIcdRatioRelativeErrorPercent": {
          "subjects": 11,
          "mean": 17.613962549030752,
          "median": 17.831053792306186,
          "p90": 20.203089063331337,
          "subjectBootstrap95Ci": [
            15.65238673222242,
            19.49012675975259
          ]
        }
      }
    },
    "pairedWholeShapeChange": {
      "Shipped v11.2 minus B0": {
        "meanMm": -0.029260501449739594,
        "subjectBootstrap95CiMm": [
          -0.2053197900953653,
          0.17446116004597445
        ],
        "subjectsCandidateLowerError": 7,
        "subjectsCandidateHigherError": 4
      },
      "UVFaceFusion template metric minus Shipped v11.2": {
        "meanMm": -0.6175581877995984,
        "subjectBootstrap95CiMm": [
          -1.075155023310259,
          -0.20451349782758535
        ],
        "subjectsCandidateLowerError": 9,
        "subjectsCandidateHigherError": 2
      },
      "VGGTFace minus Shipped v11.2": {
        "meanMm": -2.6838528395253975,
        "subjectBootstrap95CiMm": [
          -3.1565203948127323,
          -2.1542259525995546
        ],
        "subjectsCandidateLowerError": 11,
        "subjectsCandidateHigherError": 0
      }
    },
    "MICA4ScanAnchorReadouts": {
      "alarWidthAbsErrorMm": {
        "subjects": 11,
        "mean": 5.637952564975495,
        "median": 5.740009915668594,
        "p90": 7.686340141192048,
        "subjectBootstrap95Ci": [
          4.3891000218590595,
          6.751368398406252
        ]
      },
      "icdAbsErrorMm": {
        "subjects": 11,
        "mean": 10.556667098303146,
        "median": 11.404534484785092,
        "p90": 12.667641957396945,
        "subjectBootstrap95Ci": [
          9.250833696542294,
          11.713703736336573
        ]
      },
      "ratioAbsoluteRelativeErrorPercent": {
        "subjects": 11,
        "mean": 12.10142108811528,
        "median": 13.420587709473065,
        "p90": 18.805380462360223,
        "subjectBootstrap95Ci": [
          8.307639132475423,
          15.721485668374363
        ]
      }
    }
  },
  "limitations": [
    "Target meshes are automatic FLAME registrations from the Ava-256 multi-view capture, not raw scanner points; registration/segmentation annotations may contain errors.",
    "The scan surface is transferred through a UV atlas to Face Studio's 468-point canonical layout; correspondence error is part of this metric.",
    "UVFaceFusion's fixed template-only metric conversion is provisional; VGGTFace native metric scale is unvalidated and is shown only after scale fitting. MICA contributes four metric scan anchors here, not a full 468-point shape.",
    "Cohort size is 11 because the production Face Studio landmark detector missed a required view for two of the 13 validation subjects."
  ]
}
```

</details>

<details>
<summary>RealDenseFace full MICA mesh and topology</summary>

Source: `artifacts/v11_2_realdenseface_registered_surface_mica_fullmesh.json`

```json
{
  "protocol": "Released five-view MICA meshes are mapped to the same 468 Face Studio canonical UV locations as B0, shipped v11.2, UVFaceFusion, and VGGTFace; all outputs are compared at the exact matched RealDenseFace registered frame.",
  "referenceCaveat": "Automatic Ava-256 FLAME registration in millimeters, not raw scanner points; registration annotations may contain errors.",
  "alignment": "Seven fixed non-nasal anchors; first metric result uses rigid pose alignment only with no scale fit, followed by a separate seven-anchor similarity scale-aligned shape score.",
  "micaModel": {
    "revision": "af22e7a5810d474bc28a1433db533723d6bd2b07",
    "checkpointSha256": "4542a467d9e8f7521474a1d00eac89552bebef0b331b72bf7fbd6f065ff64d7b",
    "inputViewCount": 5,
    "inputImageHashesMatched": true,
    "meshMean": "Arithmetic mean of five neutral MICA FLAME vertex predictions in native millimeters."
  },
  "mapping": {
    "source": "Official MICA FLAME UV atlas mapped barycentrically to 468 canonical Face Studio locations.",
    "sourceMeshVertices": 5023,
    "sourceMeshFaces": 9976,
    "canonicalLocations": 468,
    "uvFallbacks": 0
  },
  "summary": {
    "subjects": 11,
    "rigidPoseOnlyNoScaleMm": {
      "wholeRmseMm": {
        "subjects": 11,
        "mean": 4.969130032565472,
        "median": 4.929035270754687,
        "p90": 6.430988974393016,
        "subjectBootstrap95Ci": [
          4.332713722715025,
          5.669488129845122
        ]
      },
      "wholeMeanPointErrorMm": {
        "subjects": 11,
        "mean": 4.378703739587761,
        "median": 4.23811176025477,
        "p90": 5.838348658468849,
        "subjectBootstrap95Ci": [
          3.7977979672120545,
          5.030902611486704
        ]
      },
      "noseRmseMm": {
        "subjects": 11,
        "mean": 3.706543594786014,
        "median": 2.8402451773676036,
        "p90": 5.527001308407321,
        "subjectBootstrap95Ci": [
          2.6751181948211196,
          4.902451162837092
        ]
      },
      "eyeRmseMm": {
        "subjects": 11,
        "mean": 4.121427815588844,
        "median": 3.7476541000738273,
        "p90": 6.015012321398542,
        "subjectBootstrap95Ci": [
          3.4524094613642204,
          4.93627484228916
        ]
      },
      "alarWidthAbsErrorMm": {
        "subjects": 11,
        "mean": 1.5585386303655264,
        "median": 1.1976090959282786,
        "p90": 2.327875529433726,
        "subjectBootstrap95Ci": [
          1.0716385395740997,
          2.1630343976135182
        ]
      },
      "icdAbsErrorMm": {
        "subjects": 11,
        "mean": 5.057066606675888,
        "median": 6.339070948609056,
        "p90": 7.126339808712018,
        "subjectBootstrap95Ci": [
          3.608367036744843,
          6.310495294994225
        ]
      },
      "alarIcdRatioRelativeErrorPercent": {
        "subjects": 11,
        "mean": 13.051398434973088,
        "median": 13.623656504261783,
        "p90": 19.149130087272237,
        "subjectBootstrap95Ci": [
          10.146025871198134,
          15.675206608494893
        ]
      }
    },
    "scaleAlignedShape": {
      "wholeRmseMm": {
        "subjects": 11,
        "mean": 4.421317634509486,
        "median": 4.22220576238855,
        "p90": 5.633208563437424,
        "subjectBootstrap95Ci": [
          3.9154150225777036,
          4.985040959793925
        ]
      },
      "wholeMeanPointErrorMm": {
        "subjects": 11,
        "mean": 3.8836327093175482,
        "median": 3.6612079898951873,
        "p90": 5.238556784084632,
        "subjectBootstrap95Ci": [
          3.387683213999374,
          4.429546954062334
        ]
      },
      "noseRmseMm": {
        "subjects": 11,
        "mean": 3.5571569383488666,
        "median": 3.1400854475895392,
        "p90": 5.5874274187845145,
        "subjectBootstrap95Ci": [
          2.5218401731068507,
          4.73668073313207
        ]
      },
      "eyeRmseMm": {
        "subjects": 11,
        "mean": 3.4742094654562496,
        "median": 3.3982095960855143,
        "p90": 4.585494097413478,
        "subjectBootstrap95Ci": [
          2.7357009701547814,
          4.284913454004411
        ]
      },
      "alarWidthAbsErrorMm": {
        "subjects": 11,
        "mean": 1.4087927135372857,
        "median": 0.7123652699613103,
        "p90": 3.658353650641736,
        "subjectBootstrap95Ci": [
          0.6178702069366883,
          2.3498575592744806
        ]
      },
      "icdAbsErrorMm": {
        "subjects": 11,
        "mean": 5.202107942512298,
        "median": 5.885625725175068,
        "p90": 8.188807550587057,
        "subjectBootstrap95Ci": [
          3.832110194381532,
          6.525920492342912
        ]
      },
      "alarIcdRatioRelativeErrorPercent": {
        "subjects": 11,
        "mean": 13.051398434973102,
        "median": 13.623656504261794,
        "p90": 19.149130087272226,
        "subjectBootstrap95Ci": [
          10.146025871198141,
          15.675206608494909
        ]
      }
    },
    "pairedWholeShapeChange": {
      "MICA full mesh minus v11.2, pose-only no-scale": {
        "subjects": 11,
        "meanMethodMinusV11_2Mm": -4.340595071479156,
        "subjectBootstrap95CiMm": [
          -5.491828756449551,
          -3.166565448163091
        ],
        "subjectsMethodLowerError": 11,
        "subjectsMethodHigherError": 0
      },
      "MICA full mesh minus v11.2, scale-aligned": {
        "subjects": 11,
        "meanMethodMinusV11_2Mm": -2.1239643527093146,
        "subjectBootstrap95CiMm": [
          -2.510241734862949,
          -1.6982280847161986
        ],
        "subjectsMethodLowerError": 11,
        "subjectsMethodHigherError": 0
      }
    }
  },
  "topologyAudit": {
    "protocol": "Same exploratory template-relative orientation/degeneracy diagnostic as the AST audit: proper rigid alignment to MICA's canonical mesh, face-normal dot <= 0 counted as an orientation disagreement, and output face area <= 1e-8 times subject median counted as near-degenerate.",
    "MICA": {
      "subjects": 11,
      "meanOrientationDisagreementFaces": 54.0,
      "medianOrientationDisagreementFaces": 53.0,
      "p90OrientationDisagreementFaces": 62.0,
      "maxOrientationDisagreementFaces": 63,
      "maxNearDegenerateFaces": 0,
      "faceCount": 9976
    }
  },
  "limitations": [
    "The 11-subject cohort is small and its target is an automatically registered FLAME mesh, not raw scanner points.",
    "This scores 468 mapped locations, not a dense raw-scan surface Chamfer.",
    "MICA is metric-scale at its native mesh output; the seven-anchor rigid alignment removes pose only. The separate scale-aligned score is shape-only.",
    "MICA was rerun on the same five exact photos used by the existing v11.2, UVFaceFusion, and VGGTFace comparison."
  ]
}
```

</details>

---

# Independent validation of the five-photo ratio

**Depth experiment correction.** The initial depth alignment sampled UVFaceFusion coordinates directly in RealDenseFace's different UV atlas. Those earlier depth-aware results and derived width comparisons were invalid. Corrected results are given in the depth experiment section. The landmark-only RealDenseFace results did not use that mapping.

AST-Face is useful for testing controlled five-view geometry. The current inputs are untextured renders of registered neutral meshes for 97 of 98 East Asian subjects. The authors' controlled RGB release covers three synchronized views for the available subset. A five-photo comparison on this cohort therefore tests the rendering protocol. [AST-Face paper](https://www.nature.com/articles/s41597-026-07098-2) · [Dataset composition](https://pmc.ncbi.nlm.nih.gov/articles/PMC13179375/pdf/#page=7)

## Reference sensitivity on the existing cohort

The original reference measures registered surface points at Face Studio's landmark indices. AST-Face also provides a separate set of 84 landmarks automatically obtained with Deep-MVLM. Its nose corners are alar crest points, and its eye landmarks include both medial and lateral canthi. The native files establish a sensitivity check, with automatic extraction and differing landmark definitions as sources of uncertainty. [AST-Face processing code](https://github.com/zhaopu99/AST-face) · [Deep-MVLM landmark definitions](https://github.com/RasmusRPaulsen/Deep-MVLM/blob/master/docs/BU-3DFE_landmark_info.txt) · [FaceBase anatomical definitions](https://www.facebase.org/resources/human/facial_norms/notes/)

`research/ast_label_sensitivity.py` measures agreement between the two references and rescores the fixed predictions. One alternative uses the published alar crest and endocanthion ratio. The other keeps the registered nasal width and rescales the published inner-eye distance by aligning the two references' outer-eye widths. The latter isolates sensitivity to the eye denominator under that scale convention and inherits any error in the outer-eye landmarks. Both alternatives use the same images, subjects, and predictions as the primary comparison. The models are frozen across readouts.

| Frozen method | Registered ratio | Published alar crest ratio | Alternate eye denominator |
|---|---:|---:|---:|
| Original Face Studio | 14.21% | 15.89% | 6.98% |
| Face Studio + multiplicative calibration | 3.70% | 5.29% | 7.82% |
| Face Studio + crops without edits | 3.47% | 5.78% | 7.97% |
| UVFaceFusion | 6.57% | 5.81% | 13.67% |
| VGGTFace | 27.34% | 26.70% | 32.45% |
| UVFaceFusion + fold calibration | 3.21% | 5.27% | 7.80% |
| VGGTFace + fold calibration | 10.49% | 12.15% | 13.31% |

The table reports MAPE on the same 96 cases. With the alternate eye denominator, the crop-minus-original difference was +0.99 percentage points, with a 95% interval from −0.80 to +2.76. Across the 97 references, the registered inner-to-outer eye ratio was 8.86% greater on average than the published equivalent. These checks show how much the accuracy claim depends on reference construction. See `research-data/dense-benchmark/all/reference-sensitivity.json` for the paired metrics and intervals.

## Dataset selection

| Candidate | What it adds | Limitation for this study |
|---|---|---|
| [NoW validation](https://now.is.tue.mpg.de/dataset.html) | Real iPhone X photos and independently captured neutral 3dMD head scans. The dataset describes 100 participants and offers reference scans for 20 validation participants. | Account-gated download. Check which subjects have five eligible neutral angles and annotate the four anatomical points on their scans. The remaining 80 scans are held for the official benchmark. |
| [H3DS v2](https://github.com/CrisalixSA/h3ds/blob/main/README.md) | 59 subjects, posed RGB images and high-resolution head scans. Choose five camera angles using the published calibration. | Academic access is required. Mark the four anatomical points independently. UVFaceFusion already used H3DS for published evaluation, so a second independent cohort is useful. |
| [3DFAW-Video](https://3dfaw.github.io/) | 66 subjects with handheld iPhone 6 profile-to-profile video arcs and dense DI4D scan meshes; the paper reports about 0.2 mm RMS precision. Its subject-independent test includes 13 iPhone-video subjects. | The EULA requires a full-time faculty member, researcher or organization employee (not a student) and limits use to non-profit internal research. Test scans are trimmed. The paper specifies 51-point annotations for training, while the official evaluator loads a 51-landmark index file for both prediction and reference meshes; confirm reference landmark files in the held-out iPhone package before assuming ratio evaluation is possible. Its ARMSE uses landmark alignment, ICP and scale normalization, so report the alar/inner-canthal ratio separately to avoid losing the target measurement in alignment. Five-frame selection is a video protocol, not five separately taken photos. |
| [Multiface](https://github.com/facebookresearch/multiface) and [Multi4D](https://huggingface.co/Ubisoft/ubisoft-laforge-multi4D) | Multiface supplies real synchronized RGB and tracked meshes. I read the public archive headers and confirmed an eyes-open neutral sequence with raw RGB, a corresponding tracked-mesh archive, and camera calibration. Multi4D adds denser scan geometry for six identities from the same collection. | The archives use studio views, and the published asset lists do not provide the four reference points. Pair any Multi4D scan with its original RGB by exact take and frame. Treat repeated frames of each person as one statistical cluster. |
| [NeRSemble](https://kaldir.vc.cit.tum.de/nersemble_benchmark/) | Synchronized views and a recent benchmark with detailed reference point clouds. | Access approval is required. The 2026 public benchmark task is single-view, so a separate five-view protocol would need to be defined from the underlying capture data. |
| [FaceBase 3D Facial Norms](https://www.facebase.org/resources/human/facial_norms/search/) | Both bilateral alare and bilateral endocanthion are explicitly marked. Useful for checking target definitions and plausible reference distributions. | Controlled individual-level access. The listed geometry and landmark assets do not supply a five-photo test set. |

Prioritize NoW validation for the independent phone-photo comparison. If its signed EULA can be obtained, 3DFAW-Video is the next candidate for a mobile-video transfer check: hold the 13 iPhone test subjects untouched, define five-frame sampling before inference, and verify that each trimmed scan supports reliable blinded marks for alare and endocanthion. Keep all learned parameters frozen from AST-Face. Report ratio MAPE, bias and limits of agreement, each width separately, and the fraction of sets that produce a valid result. Fix view selection, landmark definitions, exclusions, and the primary comparison before scoring. Report subject-level intervals and performance across the available acquisition and participant strata. [3DFAW challenge paper](https://openaccess.thecvf.com/content_ICCVW_2019/papers/3DFAW/Pillai_The_2nd_3D_Face_Alignment_in_the_Wild_Challenge_3DFAW-Video_ICCVW_2019_paper.pdf) · [2026 study of smartphone scanning and landmark uncertainty](https://link.springer.com/article/10.1007/s00414-026-03921-y) · [2026 study on reference and scale calibration](https://pubmed.ncbi.nlm.nih.gov/42978157/)

## Executed real-photo pilot

All three methods ran on the five native RGB frames for Multiface capture `002645310/EXP_eye_neutral/001614`. The camera IDs are `400399`, `400371`, `400436`, `400428`, and `400274`, with approximate yaws of −10°, +30°, −37°, +56°, and −53°. Each method used its original inference preprocessing. The scalar calibrations fit the 96 eligible AST-Face training subjects, then remained fixed on the external subject. The crop result combines the five existing AST-Face fold models by taking the geometric mean of their predictions. [Multiface asset documentation](https://github.com/facebookresearch/multiface/blob/main/documentation/DATASET_ASSET.md)

| Method | Raw ratio | With frozen AST-Face calibration |
|---|---:|---:|
| Original Face Studio | 1.1824 | 1.0442 |
| UVFaceFusion | 1.0090 | 1.0807 |
| VGGTFace | 0.8047 | 1.0812 |
| Face Studio with AST-Face crop models | 1.1303 | |

One approximate marking pass yielded a ratio of **1.4139** after projecting four 2D landmarks onto the released tracked mesh. In camera `400399`, the two nasal points were `(561, 738)` and `(748, 733)` and the two inner-eye points were `(558, 565)` and `(697, 567)`. The 5-pixel perturbation check spanned **1.2371–1.5907**. This range describes the particular perturbations, and the tracked mesh is constructed from the same capture system as the input views. The pilot verifies inference on actual RGB. Estimating population error or ranking methods requires multiple participants with independently measured, consistently marked reference scans.

Run these from the repository root with the existing pinned model environments and the local capture files. The scoring interpreter needs NumPy and `trimesh==5.2.5`. The exact-frame replay takes a path to Chrome or Edge.

```powershell
node research/render-ratio-data.mjs <browser-executable> --exact-frames --capture-set research-data/multiface-pilot
python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/multiface-pilot
python research/run_dense_benchmark.py vggtface --capture-set research-data/multiface-pilot
python research/score_multiface_pilot.py
```

`research-data/multiface-pilot/pilot-results.json` records the five source archive URLs, photo hashes, geometry hash, measured widths, and predictions. The NoW cohort comparison is pending authenticated access and landmark annotation.

## Nasal contour, inner-eye refinement, and MICA

The three models used the same five RGB files from the Multiface pilot. The reference is **39.51 mm nasal width, 27.95 mm inner-eye distance, and 1.4139 ratio**, measured on the tracked mesh using the approximate marks described above. The table gives each prediction and its signed error from that reference. The ratio column includes the absolute relative error.

| Method | Nose (mm), signed error | Inner eye (mm), signed error | Ratio, signed error, absolute relative error |
|---|---:|---:|---:|
| UVFaceFusion | 33.56, −5.96 | 33.26, +5.31 | 1.0090, −0.4049, 28.64% |
| UVFaceFusion + frozen AST-Face ratio calibration | 33.56, −5.96 | 33.26, +5.31 | 1.0807, −0.3332, 23.57% |
| UVFaceFusion + inner-eye peaks | 33.56, −5.96 | 33.31, +5.36 | 1.0073, −0.4065, 28.75% |
| UVFaceFusion + inner-eye distributions | 33.56, −5.96 | 34.38, +6.43 | 0.9761, −0.4377, 30.96% |
| UVFaceFusion + nasal contour | 34.06, −5.46 | 33.26, +5.31 | 1.0240, −0.3899, 27.58% |
| UVFaceFusion + both refinements | 34.06, −5.46 | 34.38, +6.43 | 0.9907, −0.4232, 29.93% |
| UVFaceFusion + both refinements and frozen ratio calibration | 34.06, −5.46 | 34.38, +6.43 | 1.0611, −0.3528, 24.95% |
| MICA + five-mesh mean | 32.79, −6.73 | 37.56, +9.61 | 0.8729, −0.5410, 38.26% |

The contour moved the nasal width 0.50 mm toward the reference, with usable contour support on four camera-side pairs. The RTMPose distributions increased the inner-eye error by 1.12 mm. The combined method with the same frozen calibration increased ratio error by 1.38 percentage points relative to calibrated UVFaceFusion. MICA increased it by 14.70 percentage points. These are observed differences on one photo set. The reference marking sensitivity above limits any inference about typical accuracy or which method would win on independent scans.

- UVFaceFusion obtains millimetres by fitting one similarity transform to dense correspondences outside the measurement regions using the released studio cameras. The reference mesh and the four reference marks only enter scoring. Median registration error was 3.40 pixels. The AST-Face scalar applies to the ratio only, so the two widths in each calibrated row retain their geometry-based estimates.
- The refinement keeps those cameras fixed. It tests visible silhouette edges of a local deformable surface against grayscale edge distance maps for the nose and jointly fits the two inner-eye endpoints to the RTMPose horizontal and vertical distributions. The eye peak control uses uncertainty-weighted peak residuals from the same RTMPose outputs. The current contour detector uses generic Canny edges, which can confuse shading with the anatomical outline.
- MICA uses the released checkpoint, antelopev2 face detector, official recognition alignment, and the released rigging operators. The neutral FLAME decoder tensors are held in the MICA checkpoint. Five neutral output meshes are averaged vertex by vertex as the five-image adaptation. MICA supplies its own metric scale. The four model points are sampled using the same canonical UV coordinates as UVFaceFusion. [MICA paper](https://arxiv.org/abs/2204.06607) · [Official model and download instructions](https://github.com/Zielon/MICA)

To replay, use the existing pilot assets and RTMPose WFLW ONNX model. Keep `research-data/MICA` at commit `af22e7a5810d474bc28a1433db533723d6bd2b07`. Put the author's MICA checkpoint (`mica.tar`), antelopev2 archive (`antelopev2.zip`), and the [InsightFace 0.7.3 source archive](https://pypi.org/project/insightface/0.7.3/#files) in `research-data/dense-weights`. The scoring environment uses Python 3.11, NumPy 1.26.4, SciPy 1.17.1, OpenCV 4.11, ONNX and ONNX Runtime, PyTorch 2.11, loguru 0.8, and scikit-image 0.26. Use the interpreter where those dependencies are available.

```powershell
python research/run_mica_multiface.py
python research/score_multiview_refinement.py
```

`research-data/multiface-pilot/mica-predictions.json` records all five MICA predictions and model hashes. `research-data/multiface-pilot/refinement-results.json` gives the complete scores, input hashes, and contour and registration diagnostics.

## Method to test next

Verify the target definition and view-dependent RTMPose bias against manually marked inner canthi before training a dedicated heatmap detector. Keep the peak and distribution comparison on unchanged five-view inputs, and supervise both widths as well as their ratio. If an image shows little evidence for one endpoint, the full likelihood can preserve multiple plausible pixels for the other views to resolve.

FaceLift already learns from visible 2D facial annotations and uses multiview lifting. MEOM, a 2026 body-pose preprint, already fuses full heatmaps for triangulation. A recent facial stereo-photogrammetry study also localizes anatomical points with multiple views. The contribution to test is whether using nasal contour evidence and canthus distributions together reduces two independently measured widths and their ratio in exactly five casual phone images. Establish that with region and loss ablations, then test on an external cohort. [FaceLift](https://arxiv.org/abs/2405.19646) · [MEOM](https://arxiv.org/abs/2608.30521) · [Multi-plane facial stereo study](https://www.mdpi.com/2673-4591/164/1/20)

## Cross-dataset model selection

The official [Stirling public example](https://pics.stir.ac.uk/ESRC/examples.htm) includes real photographs and a separate neutral Di3D capture of subject M1000. The two five-photo sets share four photos and differ in the final view, a left profile or a second frontal photo. Both sets use the same scan and count as one person. The scan measurements from four approximate marks on its stereo texture were **37.81 mm nasal width, 37.03 mm inner-eye distance, and 1.0210 ratio**. A fixed ±5-pixel perturbation on each mark gave a ratio range of 0.8991–1.1400. Reference marks were made on the scan texture before comparing predictions. The full cohort requires a signed agreement. [Stirling access](https://pics.stir.ac.uk/ESRC/)

| Method | AST-Face registered, 96 people | Multiface tracked pilot | Stirling profile set | Stirling frontal swap |
|---|---:|---:|---:|---:|
| Original Face Studio | 14.21% | 16.37% | Detection failed | 14.07% |
| UVFaceFusion | 6.57% | 28.64% | 1.88% | 0.35% |
| UVFaceFusion + AST-Face calibration | 3.21% | 23.57% | 5.10% | 7.48% |
| VGGTFace | 27.34% | 43.08% | 7.70% | 10.90% |
| MICA + five-mesh mean | — | 38.26% | 13.32% | 12.98% |
| Local UV anchors + mesh prior and calibration | 4.71% | 27.02% | 4.59% | 8.24% |
| Learned anatomical surface readout | 3.36% | 21.38% | 9.02% | 12.06% |
| UVFaceFusion + released DiffusionNet landmark head | 95.57% | 27.11% | 0.32% | 2.51% |
| UVFaceFusion + bounded DiffusionNet and calibration | 3.07% | 24.90% | 11.68% | 11.89% |
| Equal blend of calibrated UVFaceFusion and Face Studio | 3.19% | 24.87% | Detection failed | 4.05% |

AST-Face entries are mean absolute percentage error with subject-level held-out folds on the same 96 participants. The external columns are absolute relative errors from individual photo sets. All learned parameters came from AST-Face and stayed fixed for the external sets. The original Face Studio missed the Stirling profile view. MICA estimated 36.65/41.41 mm and 37.00/41.65 mm on the two Stirling sets, respectively. UVFaceFusion, VGGTFace, and the surface measurements have no independent millimetre scale for these uncalibrated photos.

- The local UV method inverts the dense correspondence maps at the anatomical points, fits view cameras outside those regions, then refines the four endpoints with robust reprojection. The mesh prior limits displacements. The calibrated variant with the prior raised AST-Face error by 1.50 percentage points relative to calibrated UVFaceFusion (paired 95% interval +0.81 to +2.23).
- The surface readout selects bilateral anchor offsets using normalized nasal and inner-eye widths in the training folds. It reduced error relative to calibrated UVFaceFusion on the tracked Multiface pilot and increased it on both Stirling photo sets. On the alternate AST-Face eye reference it achieved 7.05% versus 7.80% for calibrated UVFaceFusion and 6.98% for original Face Studio.
- The DiffusionNet run applies Berends et al.'s released final-stage weights to the already aligned UVFaceFusion face mesh. It uses CPU mesh operators from the upstream DiffusionNet and fits landmarks from the activations. The published full workflow also includes initial landmarking, alignment, and MeshMonk segmentation. Those stages are replaced by UVFaceFusion's canonical mesh in this adaptation. Five unbounded predictions on the 96 AST-Face subjects exceeded a ratio of 3. The bounded variant uses a landmark pair only when both predictions have positive support and lie within 20% of the original inner-eye distance from the corresponding canonical anchors. After calibration, the variant's 0.14-point AST-Face improvement had a paired 95% interval of −0.39 to +0.10, and transfer worsened on all three real sets compared with calibrated UVFaceFusion. [Berends et al.](https://www.nature.com/articles/s41598-024-56956-9) · [Released model](https://github.com/rumc3dlab/3dlandmarkdetection)

Keep UVFaceFusion as the comparison baseline. On currently available data, the AST-Face training scalar reduces error on registered renders and on the tracked Multiface pilot, and increases it on both Stirling samples. Establish a real-photo subject cohort with multiple independent scans and repeated anatomical marks before selecting a production calibration or replacing the mesh readout.

Download `samples.zip` from the Stirling example page into `research-data/stirling-public`. Prepare the fixed selections and run the existing exact-frame browser replay, UVFaceFusion, VGGTFace, and MICA. For the released landmark experiment, place the two pinned source checkouts `3dlandmarkdetection` and `diffusion-net-cpu` under `research-data` as specified by `research/run_surface_landmarker.py`. The latter uses PyTorch, SciPy, scikit-learn, potpourri3d, and robust-laplacian.

```powershell
python research/prepare_stirling_sample.py
python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/stirling-public
python research/run_dense_benchmark.py vggtface --capture-set research-data/stirling-public
node research/render-ratio-data.mjs <browser-executable> --exact-frames --capture-set research-data/stirling-public
python research/run_mica_multiface.py --capture-set research-data/stirling-public --subject 0
python research/run_mica_multiface.py --capture-set research-data/stirling-public --subject 1
python research/run_surface_landmarker.py
python research/score_cross_dataset_ratios.py
```

### Fixed-nose inner-eye refinement with RTMPose

The new fit freezes the UVFaceFusion mesh and its nasal width. It projects both inner-eye landmarks into each of the same five images and fits either two independent 3D displacements or a shared translation and a change in eye separation. Its visibility check excludes points behind the estimated face surface. It weights each observation by RTMPose's SimCC spread and the corresponding camera fit error. The earlier bounded per-point SimCC fit is included as a comparator. For the estimated-camera condition, neither inference nor camera fitting uses the reference or the camera rig. [RTMPose](https://arxiv.org/abs/2303.07399) · [MMPose WFLW checkpoints](https://mmpose.readthedocs.io/en/latest/model_zoo/face_2d_keypoint.html)

The first dry run used the sparse camera-fit correspondence bounds to crop the detector. A landmark overlay showed that these points could cluster around the mouth. I discarded that dry run and used full face-mask bounds for the reported experiment. The fitting weights and geometry are fixed across cohorts. Each method's scalar was fit on AST-Face training folds for the AST test and on AST-Face only for the external tests.

| Evaluation set | UVFaceFusion + AST calibration | Independent peaks from all views + AST calibration | Paired width from visible views + AST calibration |
|---|---:|---:|---:|
| AST-Face registered, 96 subjects | 3.21% | 2.86% | 3.01% |
| Multiface held-out-camera references, 3 subjects | 1.00% | 10.64% | 6.27% |
| Multiface tracked reference, 1 subject | 23.57% | 31.98% | 27.49% |
| Stirling independent scan, 2 view sets of 1 subject | 6.29% | 4.23% | 1.93% |
| Cafca, 4 synthetic references | 35.79% | 25.19% | 31.12% |

On AST-Face the all-view improvement was 0.35 percentage points, with a paired 95% bootstrap interval for the change of −0.71 to +0.01 points. The same fit produced higher absolute ratio error on all three held-out-camera Multiface subjects. The raw, uncalibrated UVFaceFusion baseline still beat the calibrated fit on the two Stirling sets combined, 1.11% versus 1.93%.

In the separate known-rig condition, the paired width fit increased the mean absolute eye-width error from 2.75 to 2.81 mm. Against reference points projected back into the input views, RTMPose's median pixel error was 10.82 px across 24 observations the estimated mesh marked as visible and 59.27 px across six it marked as occluded. The filtered fit still has errors in the visible views. The rig test and pixel diagnostics use the same three subjects, so their aggregate estimates are descriptive.

```powershell
python research/score_eye_width.py --phase ast
python research/score_eye_width.py --phase external
```

### SPIGA detector comparison

I ran the authors' released WFLW checkpoint through SPIGA 0.0.6, with the same full face-mask bounds, camera estimator, mesh, and five photos used for RTMPose. SPIGA uses its published crop and decoder. In the common fitting step, SPIGA receives a fixed nominal point uncertainty of three pixels in the 256-pixel crop because it returns point coordinates. RTMPose uses the spread of its SimCC output. Both use the same camera-error weighting and visibility check. [SPIGA paper](https://bmvc2022.mpi-inf.mpg.de/0155.pdf) · [Author checkpoint](https://huggingface.co/aprados/spiga)

| Dataset and estimated cameras | Calibrated UVFaceFusion | RTMPose paired width | SPIGA paired width |
|---|---:|---:|---:|
| AST-Face registered, 96 subjects | 3.21% | 3.01% | 4.32% |
| Multiface held-out-camera references, 3 subjects | 1.00% | 6.27% | 15.87% |
| Multiface tracked reference, 1 subject | 23.57% | 27.49% | 31.89% |
| Stirling independent scan, 2 view sets of 1 subject | 6.29% | 1.93% | 13.25% |
| Cafca, 4 synthetic references | 35.79% | 31.12% | 21.07% |

Every method in this table has its own scalar fit on AST-Face. The paired SPIGA fit learned a multiplier of 0.91687, versus 1.07108 for raw UVFaceFusion. On the three external Multiface sets with estimated cameras, its raw error was 8.24%. Reusing the frozen UVFaceFusion scalar as a separate diagnostic gave 3.83% error, still above the 1.00% baseline. The SPIGA-specific calibration amplified the external error.

With the real rig cameras provided, the SPIGA paired fit brought mean absolute eye-width error from 2.75 to 2.53 mm and raw ratio error from 7.57% to 6.93%. RTMPose in the same paired fit yielded 2.81 mm and 7.72%. SPIGA's visible-point median image error was 7.59 px, versus 10.82 px for RTMPose. Its occluded-point error remained high at 60.91 px. This pilot supports testing better camera estimation and visible-view fitting independently of a learned ratio correction.

```powershell
python -m pip install --no-deps --target research-data/spiga-package spiga==0.0.6
curl.exe -L --fail -o research-data/spiga_wflw.pt https://huggingface.co/aprados/spiga/resolve/main/spiga_wflw.pt
$env:PYTHONPATH = (Resolve-Path research-data/spiga-package).Path
python research/score_eye_width.py --phase ast --detector spiga
python research/score_eye_width.py --phase external --detector spiga
```

The SPIGA weight SHA-256 is `e9eee56e132c269c350225059a3ccc31b278b0bf7e3d475bbd38aebba2cac5b1`. These runs used Torch 2.11.0 and TorchVision 0.26.0 with CUDA 12.8.

### One focal length for the five views

As a separate camera ablation, I used the same UV correspondences outside the nose and eyes and constrained the five estimated cameras to share a focal length relative to the long image edge. Each view retains its own rotation and translation. The shared fit uses a robust loss and a fixed initial-camera prior. I ran the same RTMPose and SPIGA detectors and paired-width fit under both camera conditions, with each scalar frozen from AST-Face. This tests the approximation of a single camera without zoom changes. The studio cameras can have different intrinsics.

| Dataset | RTMPose separate focal | RTMPose shared focal | SPIGA separate focal | SPIGA shared focal |
|---|---:|---:|---:|---:|
| AST-Face | 3.01% | 3.14% | 4.32% | 6.31% |
| Multiface held-out cameras | 6.27% | 3.57% | 15.87% | 5.24% |
| Multiface tracked pilot | 27.49% | 25.33% | 31.89% | 23.03% |
| Stirling | 1.93% | 5.11% | 13.25% | 3.54% |
| Cafca | 31.12% | 34.84% | 21.07% | 34.93% |

Sharing focal length improved both detectors' ratio results on the three-person Multiface pilot but fell short of the calibrated UVFaceFusion baseline of 1.00%. AST-Face and Cafca results deteriorated. This suggests the choice of camera model materially affects the eye fit. The restriction alone does not resolve the real-to-synthetic performance differences.

Repeat either pair of AST and external commands above with `--shared-focal`. The results are written with the `-shared-focal` suffix. A synthetic exact-projection check with five poses and perturbed starting focals recovered the known normalized focal length to within 0.00001, with median reprojection residuals below 0.001 px at 512-pixel scale.

### Crop perturbation experiment

I tested a detector ensemble using the same five photos. Each detector saw the original face crop and four fixed zoom and translation perturbations per photo. The fit uses the median 2D landmark and treats variation among the crops as localization uncertainty. No external result was used to select the perturbations.

The RTMPose ensemble lowered visible landmark pixel error from 10.82 to 8.52 and metric eye-width error from 2.81 to 2.23 mm on the three-person known-rig test. It raised the estimated-camera paired-fit ratio error from 3.01% to 4.39% on AST-Face and from 6.27% to 14.73% on Multiface with the AST-trained scalars. Crop ensembling changed SPIGA's corresponding Multiface error from 15.87% to 15.78% and raised visible point error from 7.59 to 9.05 px. Thus crop robustness alone did not transfer to the ratio experiment with inferred camera poses.

Repeat the AST and external commands for either detector with `--ensemble-crops` to regenerate these results.

### Pixel-Face public structured-light scan example

The release repository includes three synchronized real RGB photos and a scan of one person captured using a structured-light rig. I rotated the three sideways RGB files upright without resizing or duplicating views. The scorer checks every photo hash and uses the released scan record before template registration. This is a three-view check with a separate capture system. The full dataset requires a signed agreement. [Pixel-Face paper](https://arxiv.org/abs/2008.12444) · [Author data repository](https://github.com/zyg11/Pixel-Face)

The published index file has no names for the 106 points. I visually checked points 55 and 58 at the medial eye corners and 82 and 83 near the alar creases. Because an alar crease and the most lateral point of the ala can differ, I also marked the latter on the textured scan in frontal projection and lifted both points through the scan triangles. The two resulting ratio references are **0.9750** and **1.0358**. The table uses dimensionless ratios and the source mesh's native scale.

| Method | Error vs. released near-alar points | Error vs. lateral-ala marks |
|---|---:|---:|
| Raw UVFaceFusion | **2.86%** | 3.19% |
| UVFaceFusion + frozen AST calibration | 10.17% | 3.69% |
| UVFaceFusion + matched curvature profiles | 5.87% | 0.35% |
| Official VGGTFace | 3.88% | 9.53% |
| RTMPose paired width, raw | 6.30% | **0.05%** |
| RTMPose paired width + frozen AST calibration | 8.52% | 2.14% |
| SPIGA paired width + frozen AST calibration | 3.63% | 2.46% |

Changing the nasal reference changes the ordering on this one scan. Moving each manual alar mark by ±0.005 native units in the frontal plane gives a reference ratio range of 1.0129–1.0594. The 0.05% result is smaller than that annotation sensitivity and reflects agreement with a single set of marks. The original five-photo Face Studio replay is excluded from this three-input comparison.

```powershell
python research/prepare_pixelface_sample.py
python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/pixelface-public
python research/run_dense_benchmark.py vggtface --capture-set research-data/pixelface-public
$env:PYTHONPATH = (Resolve-Path research-data/spiga-package).Path
python research/score_pixelface_sample.py
```

The scorer now prepends the vendored `research-data/spiga-package` directory
itself, so the command is reproducible without a shell-level `PYTHONPATH`
override.

#### Matched scan-surface diagnostic

I added a separate geometry comparison for the same three frozen photos and
registered scan. The scorer verifies the three input hashes for each dense
baseline, checks predicted mesh topology, aligns each mesh with one global
similarity transform from the two alar and two inner-canthal scan points, and
does not use ICP. It samples 40,000 points per surface and reports symmetric
nearest-sampled-point error in units of scan intercanthal distance (IWD). The
midface region is a 2-IWD radius and the nasal region is a 0.75-IWD radius
around the inner-canthal midpoint.

| Three-view method | Midface symmetric mean / IWD | Midface median / IWD | Nose symmetric mean / IWD | Nose median / IWD |
|---|---:|---:|---:|---:|
| UVFaceFusion | **0.06162** | 0.05515 | **0.03628** | **0.03301** |
| VGGTFace | 0.06341 | **0.05240** | 0.03950 | 0.03723 |

UVFaceFusion has the lower mean by 0.00180 IWD in the midface and 0.00322 IWD
on the nose; VGGTFace has the lower midface median by 0.00275 IWD. The mixed
ordering and single subject do not support a model ranking or significance
claim. Both alignments explicitly use the alar points, so the nose score is
conditional on nasal anchors and cannot independently validate width
placement. The reported mesh width/IWD is 1.0028 for UVFaceFusion and 0.9371
for VGGTFace; see the independent ratio table above for scan-mark sensitivity.
This custom diagnostic is not the official Pixel-Face ARMSE protocol, and its
structured-light reference is not a high-resolution stereophotogrammetry scan.
This first custom diagnostic contained only UVFaceFusion and VGGTFace; matched Face Studio meshes were generated and scored in the later Pixel-Face section.

![Pixel-Face scan and nose-surface distance projections](/D:/chom/face-studio/outputs/pixelface-public-nose-surface-error.png)

Reproduce the numeric output with `python research/score_pixelface_surface_sample.py`
and the visualization with `python research/visualize_pixelface_surface_sample.py`.
The raw measurements and input hashes are in
`research-data/pixelface-public/surface-comparison.json`.

`research-data/cross-dataset-ratios.json` contains the per-subject estimates, paired intervals, photo hashes, coverage, and alternate references.

### Cafca synthetic stress test

The official Cafca sample adds five photorealistic synthetic identities, with five renders selected near 0°, ±35°, and ±60° in the neutral scene. The ratio reference uses the same canonical coordinates on each distributed VHAP-fitted FLAME 2023 mesh. This is a fitted synthetic reference, so it tests transfer across appearance and shape distributions. [Cafca sample and reference construction](https://github.com/syntec-research/Cafca/blob/main/Dataset.md)

UVFaceFusion and VGGTFace each reconstructed four of five sets. Upstream face parsing left a missing or empty mask for the high-yaw image of subject 00003. Face Studio detected faces in all five views for two of the five subjects. MICA produced all five outputs. The common-subject table uses the same four sets for each listed method. The raw results retain the excluded identity and all photo hashes.

| Method | MAPE on four matched Cafca subjects |
|---|---:|
| VGGTFace | 11.49% |
| Local UV fit | 14.63% |
| MICA + five-mesh mean | 17.24% |
| Local UV fit with mesh prior | 18.88% |
| UVFaceFusion | 26.78% |
| UVFaceFusion + bounded DiffusionNet | 26.91% |
| UVFaceFusion + released DiffusionNet head | 27.64% |
| UVFaceFusion + AST-Face calibration | 35.79% |
| Learned anatomical surface readout | 39.95% |
| Local UV fit with mesh prior and calibration | 41.62% |

The AST-Face ratio scalar raised Cafca error by 9.01 percentage points. VGGTFace had lower error than UVFaceFusion on these four synthetic identities and higher error on AST-Face and both real datasets.

```powershell
python research/prepare_cafca_sample.py
python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/cafca-sample
python research/run_dense_benchmark.py vggtface --capture-set research-data/cafca-sample
node research/render-ratio-data.mjs <browser-executable> --exact-frames --capture-set research-data/cafca-sample
foreach ($subject in 0..4) { python research/run_mica_multiface.py --capture-set research-data/cafca-sample --subject $subject }
python research/run_surface_landmarker.py --runs cafca-sample-all
python research/score_cross_dataset_ratios.py
```

### Geometry-only depth-profile refinement

Topsakal et al. use local geometric extrema to identify facial landmarks on front-oriented meshes. The Face Studio adaptation reads depth along continuous surface profiles near the two alare and two inner canthi. It samples next to the open nostril and eye boundaries on the UVFaceFusion template. I tested an extrema-based shift and a curvature-profile match to the neutral template. Both are scale-free, use the reconstructed surface only, and keep the original estimate when both sides lack agreement. The published method's millimetre priors and chained initialization are replaced by local template neighborhoods. [Topsakal et al.](https://escholarship.org/uc/item/qt9cz9x6vh) · [Published code](https://github.com/research-digitized-rhinoplasty/3D-Facial-Landmark-Detection)

| Reference | Raw UVFaceFusion | Matched curvature profiles |
|---|---:|---:|
| AST-Face, 96 registered references | 6.57% | 4.69% |
| AST-Face, published alar crest | 5.81% | 5.10% |
| AST-Face, alternate eye denominator | 13.67% | 10.69% |
| Multiface tracked pilot | 28.64% | 25.23% |
| Stirling profile set | 1.88% | 0.95% |
| Stirling frontal swap | 0.35% | 2.85% |
| Cafca, four matched synthetic sets | 26.78% | 25.00% |

The curvature match reduced the registered AST-Face error by **1.87 percentage points** relative to raw UVFaceFusion (paired 95% interval −2.50 to −1.21). It also reduced the alternate-eye error by 2.98 points (−3.52 to −2.44). With the same AST-only calibration procedure applied separately to each estimator, the raw-mesh measurement led on registered AST-Face at 3.21% versus 4.01%. The curvature match changed eye points on 94 of 97 rendered meshes and did not move the nasal anchors. The direct extrema fit changed only eight eye pairs and increased the calibrated error from 3.21% to 3.82%. The eye-only effect and disagreement between the two Stirling view sets limit what this experiment establishes about anatomy or generalization.

### What to transfer from the NoW leaderboards

NoW's standard tables score one photo per reconstruction. Its participants have multiple iPhone X views and each has a separately acquired scan. The official evaluator aligns the reconstruction to the scan and reports distances from reference scan points to the predicted surface. The non-metrical track fits a global scale during alignment. The metrical track keeps the reconstruction's physical scale fixed. A nose-to-eye ratio is invariant to uniform scaling. Its accuracy depends on local geometry and landmark placement, which the leaderboard's aggregate surface distances do not identify. [Dataset](https://now.is.tue.mpg.de/dataset.html) · [Official evaluator](https://github.com/soubhiksanyal/now_evaluation) · [Non-metrical leaderboard](https://now.is.tue.mpg.de/nonmetricalevaluation.html) · [Metrical leaderboard](https://now.is.tue.mpg.de/metricalevaluation.html)

| Paper | NoW result | Relevance to Face Studio |
|---|---|---|
| [TokenFace](https://www.computer.org/csdl/proceedings-article/iccv/2023/071800i999/1TJixuIwLoQ) | 0.76 mm non-metrical and 0.97 mm metrical median on the leaderboards | Single-view component tokens support region-specific inference. These numbers cannot rank its alar or inner-canthus estimates. The leaderboard has no code link, and this benchmark did not execute it. |
| [FlowFace](https://arxiv.org/abs/2404.09819) | 0.87 mm single-view and 0.71 mm multi-view median non-metrical error in paper Table 3 | Closest precedent for using dense 2D correspondences, a shared 3D identity and local deformation across views. The [project page](https://felixtaubner.github.io/flowface/) lists its code as forthcoming. No official reproduction was executed. |
| [MICA](https://arxiv.org/abs/2204.06607) | 0.90 mm non-metrical and 1.08 mm metrical median on the leaderboards | Published pretrained weights are available. Face Studio runs the released single-image model independently on the same five images and averages the corresponding neutral landmarks. The averaging is our adaptation. Stirling appears in MICA's training sources. |
| [Dense Landmarks](https://microsoft.github.io/DenseLandmarks/) | Cited as the multi-view baseline in FlowFace | Already models each dense landmark as a 2D location with uncertainty. Cross-view weighting by itself is established prior work. |
| [Look Ma, no markers](https://arxiv.org/abs/2410.11520) | 0.89 mm non-metrical median on the leaderboard | Estimates cameras and fits geometry from arbitrary capture setups. The leaderboard's code link leads to the [synthetic dataset release](https://github.com/microsoft/SynthMoCap), which documents data access. |
| [SHeaP](https://arxiv.org/abs/2504.12292) | 0.95 mm non-metrical median on the leaderboard | The [official paper checkpoint](https://github.com/nlml/SHeaP) provides single-image FLAME parameter inference. The experiment below measures its first view and an adaptation that averages five neutral meshes. |

FlowFace Table 3 gives the most relevant published comparison on NoW. The multi-view median was 0.71 mm for FlowFace and 0.81 mm for Wood et al.'s dense landmark fit under their shared protocol. Table 5 reports a separate validation comparison: 0.71 mm without a MICA prior, 0.67 mm for the full method, and 0.68 mm without the dense per-vertex deformation. The 0.01 mm difference in that ablation motivates testing component widths directly before adopting a full deformation field. The next experiment should independently toggle local nasal and eye updates with camera estimates fixed, then report signed errors for both widths so that a gain from cancellation is distinguishable from an improvement in anatomy. [FlowFace paper, Tables 3 and 5](https://openaccess.thecvf.com/content/CVPR2024/papers/Taubner_3D_Face_Tracking_from_2D_Video_through_Iterative_Dense_UV_CVPR_2024_paper.pdf#page=7)

For a scan study, keep the ratio as the primary metric, alongside errors for each width and scan-to-mesh errors around the nose and eyes. Use an alignment based on non-target facial regions for those regional distances so that a local fit cannot remove the errors under study. NoW's released seven landmarks include the inner canthi and a point below the nose. Bilateral alare still need explicit annotation. Report the frozen metrical outputs in millimetres where scale is available. Treat reconstructions that receive the camera rig or a scale reference as a separate experimental condition. [NoW landmark handling](https://github.com/soubhiksanyal/now_evaluation/blob/main/scan2mesh_computations.py)

The [Florence 2D/3D Hybrid Face Dataset](https://micc.unifi.it/resources/datasets/florence-3d-faces/) contains real head-rotation videos and separate 3dMD scan geometry. It is a second candidate for selecting five views from a fixed pose schedule. The [dataset license procedure](https://www.micc.unifi.it/vim/3dfaces-dataset/index.html) requires an advisor or supervisor signature.

The [UEA 3D Face Database](https://uea3dfaces.wordpress.com/) is a close match for the five-photo protocol. The authors describe about 100 people with a frontal, two profiles, and two three-quarter photos at each of two conditions, plus separately captured Artec Eva scans. Use the authors' Scanning Set as the reference. The FaceGen and 3DDFA meshes were generated from photographs. A primary comparison can prespecify the controlled 2 m set and keep the natural 3.2 m set as a paired capture-condition test using the same scan labels. Distance and hairnet use both vary, so this experiment measures the combined change in conditions. Count participants once in the bootstrap with both capture conditions retained on each draw. Before scoring, verify image identities, scan units, nominal neutral expressions and four independent anatomical labels, with two raters blinded to predictions. The listed access procedure requires a signed agreement and supervisor endorsement for students. No UEA subject data has been run through the benchmark.

The [IdentAI database](https://panacea-coop.com/identai-database/) is another possible real-image external test. Its provider reports 111 people, 644 facial models and video collected under varied conditions. The page depicts three standardized photo angles and offers a sample through a request form. It does not establish that five neutral views and an independent scan are available together for each subject, or identify the scan acquisition method. Confirm those points and the measurement units before using it as a ratio reference. No IdentAI data was downloaded or scored.

The [Uniss-MDF study](https://www.sciencedirect.com/science/article/pii/S1077314225001079) captured 107 people with an Apple TrueDepth device. Its synchronized RGB and depth streams could test robustness across consumer capture conditions. The published 3D references come from the phone's depth acquisition, and the data release is by request. The [FaMoS study](https://openaccess.thecvf.com/content/CVPR2023/papers/Bolkart_Instant_Multi-View_Head_Capture_Through_Learnable_Registration_CVPR_2023_paper.pdf) captured calibrated multiview imagery and head scans. The [listed release](https://cove.thecvf.com/datasets/969) is account-gated and describes downloads of FLAME-registered meshes. Eligibility requires confirming the original input views and scan surfaces are available for the same subjects.

FaceBase explicitly distinguishes alare from the alar curvature point, and its subject-level data include specialist-marked bilateral alare and endocanthion. The controlled files could supervise a landmark readout on 3D geometry. They do not supply the five handheld photos needed for the target evaluation. A separate structured-light study has phone imagery and repeated comparative measurements, with data available by author request. Neither source is included in the numerical results here. [FaceBase technical notes](https://trackhub.facebase.org/resources/human/facial_norms/notes/) · [Phone photogrammetry study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13658478/)

### Multiface with independent reference cameras

This pilot adds three identities from the Multiface neutral capture. Each reconstruction used five hash-checked photos from one frame. Four landmarks were marked once per camera in three disjoint, near-frontal views of that frame, before comparing the corresponding reconstructions. The released camera intrinsics, distortion and extrinsics were used to triangulate the marks. This is a studio-rig test with separate reference views. It shares the capture system and has no separate hardware scan or second rater. [Multiface assets](https://github.com/facebookresearch/multiface/blob/main/documentation/DATASET_ASSET.md)

| Identity | Reference nose / inner-eye width | Reference ratio | Three two-camera ratios | Max reprojection residual |
|---|---:|---:|---:|---:|
| 7889059 | 34.15 / 32.81 mm | 1.0407 | 1.0283–1.0447 | 3.97 px |
| 002914589 | 32.16 / 32.56 mm | 0.9876 | 0.9764–0.9937 | 5.92 px |
| 8870559 | 33.72 / 32.76 mm | 1.0295 | 1.0191–1.0318 | 7.58 px |

| Method | Matched MAPE across all three | Change from raw UVFaceFusion |
|---|---:|---:|
| UVFaceFusion + frozen AST-Face calibration | 1.00% | −6.57 pp (−86.75%) |
| Local UV anchors + frozen AST-Face calibration | 1.29% | −6.28 pp (−82.92%) |
| Anatomical surface readout | 1.48% | −6.10 pp (−80.49%) |
| UVFaceFusion | 7.57% | Reference |
| Matched curvature profiles | 9.96% | +2.38 pp (+31.47%) |
| VGGTFace official model | 18.91% | +11.34 pp (+149.70%) |
| MICA official model + five-mesh mean | 19.45% | +11.87 pp (+156.79%) |

The original Face Studio pipeline returned a ratio on two of three sets. It had no face detection in the fifth view of 002914589. On the two common sets, original Face Studio scored 5.26% MAPE, calibrated UVFaceFusion scored 1.45%, and the anatomical surface readout scored 0.74%. These paired results and the three-person table have different denominators.

After fitting only a single rig scale and pose to non-target UVFaceFusion correspondences, the average absolute nasal-width error was 0.53 mm. The inner-eye distance was too wide in every case by 2.15–3.38 mm. The curvature match retained all three nasal widths and changed the mean absolute inner-eye error from 2.75 to 3.72 mm. That identifies the denominator as the larger source of error in this pilot. MICA's native output also overestimated inner-eye distance on all three and underestimated nasal width. With three identities and approximate annotations, the method ordering should be retested on a larger cohort with independently acquired scans.

Across the full range of reference ratios produced by leaving out one camera at a time, curvature matching was 2.36–2.42 percentage points worse than raw UVFaceFusion. The surface readout ranged from 0.15 points better to 1.24 points worse than calibrated UVFaceFusion. These are sensitivity bounds for the three references and do not quantify population uncertainty or annotation bias.

The three-set batch took 45.22 seconds for UVFaceFusion preprocessing and 60.36 seconds for inference on this workstation. VGGTFace took 44.61 seconds for preprocessing and 35.16 seconds for inference. These are observed batch wall times including startup, with other evaluation processes active.

Reproduce the same published Multiface captures and use the saved reference marks and hashes. Run the dense commands in the environment from [the dense benchmark setup](DENSE_FACE_BENCHMARK.md).

```powershell
python research/prepare_multiface_holdout.py --identities 7889059
python research/prepare_multiface_holdout.py --range-only --first-index 1 --identities 002914589 8870559
Copy-Item research/multiface_holdout_marks.json research-data/multiface-holdout/reference-marks.json
python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/multiface-holdout
python research/run_dense_benchmark.py vggtface --capture-set research-data/multiface-holdout
node research/render-ratio-data.mjs <browser-executable> --exact-frames --capture-set research-data/multiface-holdout
$env:PYTHONPATH = (Resolve-Path research-data/multiface-pilot/scoring-deps).Path
foreach ($subject in 0..2) { python research/run_mica_multiface.py --capture-set research-data/multiface-holdout --subject $subject --device cpu }
python research/score_cross_dataset_ratios.py
```

### Two additional real Multiface identities

I added two synchronized neutral cases and froze the single-rater four-point annotations on three disjoint reference views before comparing reconstructions. Their model inputs are five other cameras per capture. The references give ratios of 1.1014 and 1.0970. Leaving one reference camera out gave ranges of 1.0696–1.1177 and 1.0932–1.1017, respectively. The maximum triangulation residuals were 9.57 and 7.35 px. There is no new hardware scan for these subjects. [Multiface](https://github.com/facebookresearch/multiface)

| Method | Prior three subjects | Two new subjects | All five |
|---|---:|---:|---:|
| Local UV anchors + frozen AST calibration | 1.29% | **0.87%** | **1.13%** |
| UVFaceFusion + frozen AST calibration | **1.00%** | 2.17% | 1.47% |
| Anatomical surface readout | 1.48% | 3.94% | 2.46% |
| Raw UVFaceFusion | 7.57% | 8.66% | 8.01% |
| Matched curvature profiles | 9.96% | 18.73% | 13.47% |
| Official VGGTFace | 18.91% | 18.34% | 18.68% |
| Official MICA with five-mesh averaging | 19.45% | 19.54% | 19.48% |

Local UV anchors had 0.35 percentage points lower ratio MAPE than calibrated UVFaceFusion across five subjects. The paired bootstrap interval for the difference was −1.37 to +0.70 points. It also had higher AST-Face error than the baseline, 5.40% versus 3.21%. Its physical-width results explain why the five-subject ratio result is insufficient. With scale and pose estimated from the measured rig using non-target correspondences, local UV reduced nasal-width MAE from 1.05 to 0.70 mm, while increasing eye-width MAE from 2.19 to 7.71 mm. AST calibration changes the ratio and does not correct those physical widths.

The RTMPose crop ensemble with known camera geometry reduced mean absolute error in eye width from **2.19 to 1.58 mm** across five people, a **27.86%** reduction. The mean raw ratio error also fell from **8.01% to 6.11%** with the same predicted nasal width. With camera geometry estimated from the five input photos, this variant still lost to calibrated UVFaceFusion. The original Face Studio completed four of five subjects. On those four, calibrated UVFaceFusion improved mean ratio error from 5.54% to 1.81%.

```powershell
python research/prepare_multiface_holdout.py --output research-data/multiface-expansion --range-only --first-index 3 --identities 002643814 5372021
Copy-Item research/multiface_expansion_marks.json research-data/multiface-expansion/reference-marks.json
python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/multiface-expansion
python research/run_dense_benchmark.py vggtface --capture-set research-data/multiface-expansion
node research/render-ratio-data.mjs <browser-executable> --exact-frames --capture-set research-data/multiface-expansion
$env:PYTHONPATH = (Resolve-Path research-data/multiface-pilot/scoring-deps).Path
foreach ($subject in 3..4) { python research/run_mica_multiface.py --capture-set research-data/multiface-expansion --subject $subject --device cpu }
python research/score_cross_dataset_ratios.py
python research/score_eye_width.py --phase external --ensemble-crops
```

### Camera fit using anchors distributed across the face

I inspected the canonical anchor coordinates and found that the existing UV camera selector put all 126 correspondences in a narrow area around the mouth. This constrained reprojection locally and provided little direct evidence about the projection of the midface. The experimental selector samples 199 canonical vertices on a roughly uniform grid over the forehead, cheeks and chin. It excludes neighborhoods around the four target landmarks and the central mouth area. The camera estimator, UV model, eye detector and five-photo sets are otherwise the same.

| Evaluation | Calibrated UVFaceFusion | RTMPose crop ensemble, prior camera anchors, raw | RTMPose crop ensemble, distributed camera anchors, raw | Distributed anchors + own AST calibration |
|---|---:|---:|---:|---:|
| AST-Face, 96 subjects | 3.21% | 9.72% | 6.36% | 3.17% |
| Multiface, 5 subjects with held-out reference cameras | **1.47%** | 7.83% | 1.84% | 6.30% |
| Multiface tracked pilot, 1 subject | 23.57% | 28.24% | **22.79%** | 27.19% |
| Stirling, two view sets of one subject | 6.29% | 3.50% | 6.66% | **1.96%** |
| Cafca, 4 synthetic references | 35.79% | 32.91% | 38.95% | **31.04%** |

All entries are mean absolute relative ratio errors. On the five Multiface subjects, the same RTMPose ensemble improved from 7.83% to 1.84% when the camera anchors were spread over the face. Compared with calibrated UVFaceFusion, the difference was +0.37 points, with a paired subject bootstrap interval of −0.59 to +1.37 points. To check physical widths, I applied the same external rig-derived scale to every UVFaceFusion estimator after inference. The distributed-anchor fit reduced eye-width MAE from 2.19 to 1.12 mm versus the frozen mesh, while nasal-width MAE stayed at 1.05 mm. Its ratio and camera estimates use no rig measurements.

With the paired eyes fitted from the three Pixel-Face views, the same anchor change lowered the RTMPose crop-ensemble error from 17.97% to 17.75% against the released points, and from 11.03% to 10.83% against manual lateral-ala marks. The single-crop RTMPose readout still scored better on that capture. The 199-anchor geometry is the strongest candidate from the five-subject test, with mixed transfer to the other datasets.

Adding the shared focal-length constraint to the distributed anchors lowered the AST-Face calibrated error to 3.08%, from 3.17% with separate focal lengths. On the five real Multiface subjects it raised the uncalibrated ratio error from 1.84% to 1.93% and the eye-width MAE from 1.12 to 1.18 mm. Both variants remain plausible for the intended phone setup. These results do not isolate the effect of common intrinsics in actual handheld photos.

### Cross-view texture matching as a camera ablation

I aligned the same photos using SIFT and ALIKED with LightGlue. Matches had to be on the face, outside the target neighborhoods, and agree with the UV map and the first camera estimate. The refinement retained the original UV mesh correspondences and minimized Sampson errors on the matched pixels. Every fourth tentative match in a pair was reserved to check reprojection consistency. The camera estimator falls back to the original camera solution when fewer than 12 usable matches remain. [SIFT](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf) · [ALIKED](https://arxiv.org/abs/2304.03608) · [LightGlue](https://arxiv.org/abs/2306.13643)

SIFT activated on 2 of 96 AST-Face subjects and 3 of the 5 real Multiface subjects. The AST-Face calibrated crop-ensemble error changed from 4.39% to 4.39% after rounding. On Multiface the raw ratio error changed from 7.83% to 7.60%. LightGlue activated on all five, and the median Sampson error fell for withheld texture matches on every subject. Raw ratio error nevertheless increased to 8.23%. Combining LightGlue with the distributed anchors gave 2.00% raw ratio error on the five subjects, versus 1.84% for the distributed anchors alone. These experiments show that better agreement on generic image features does not necessarily improve this anatomical measurement.

```powershell
python research/score_eye_width.py --spread-anchors --ensemble-crops --phase ast
python research/score_eye_width.py --spread-anchors --ensemble-crops --phase external
python research/score_eye_width.py --texture-cameras --ensemble-crops --phase ast
python research/score_eye_width.py --texture-cameras --ensemble-crops --phase external
git clone https://github.com/cvg/LightGlue.git research-data/LightGlue
git -C research-data/LightGlue checkout 5a650c444718caffc2669dc0094cde908f42dd73
python -m pip install --no-deps --target research-data/lightglue-deps kornia==0.8.1 kornia-rs==0.1.9
$env:PYTHONPATH = "$(Resolve-Path research-data/LightGlue);$(Resolve-Path research-data/lightglue-deps)"
$env:TORCH_HOME = (Resolve-Path research-data/dense-torch-cache).Path
python research/score_eye_width.py --texture-cameras lightglue --ensemble-crops --phase external --keep-calibration
python research/score_eye_width.py --texture-cameras spread-lightglue --ensemble-crops --phase external --keep-calibration
```

### Published VGGT cameras on the same photos

The camera extractor uses UVFaceFusion's bundled VGGT release and exact inferred RGB crops. It records both original and preprocessed photo hashes. The benchmark uses the official camera head and aligns the frozen UVFaceFusion mesh to the predicted cameras via non-target correspondences. The resulting scale is arbitrary. In the widths evaluation, the measured rig supplies a common physical scale after inference. VGGT-to-mesh registration hit the iteration limit on two of 96 AST-Face subjects, which used the original estimated cameras. No external case needed this fallback. [VGGT paper](https://arxiv.org/abs/2503.11651)

VGGT with the RTMPose crop ensemble had 5.42% calibrated error on AST-Face and 12.78% calibrated error across five real Multiface subjects. Its raw error was 8.58% on the five. LightGlue with the original mouth-centered camera anchors had 4.39% calibrated AST-Face error and 15.80% calibrated error on the five real subjects. It activated on only one of the 96 rendered subjects despite activating on all five Multiface subjects.

```powershell
python research/run_vggt_ratio_cameras.py --runs multiface-holdout-all multiface-expansion-all multiface-pilot-all stirling-public-all cafca-sample-all all
python research/score_eye_width.py --vggt-cameras --ensemble-crops --phase ast
python research/score_eye_width.py --vggt-cameras --ensemble-crops --phase external
python research/score_eye_width.py --texture-cameras lightglue --ensemble-crops --phase ast
python research/score_eye_width.py --texture-cameras lightglue --ensemble-crops --phase external
```

Run the VGGT camera extraction in the dense CUDA environment. The released VGGT weight hash is `d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0`. The ALIKED and LightGlue weight hashes are `5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2` and `d975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503`, respectively.

### Region-specific geometric readout

The local UV fit had improved the nasal width while substantially worsening the eye width. I tested keeping the spread-camera RTMPose eyes and using only the nasal component of the local UV fit, with and without its existing mesh prior. A fourth candidate takes an equal geometric mean of the original nasal width and the regularized UV nasal width. This changes the anatomical measurements before division. The untuned equal blend was tested after examining the individual width errors, so its five-subject result is exploratory.

| Method, with no ratio correction unless specified | AST-Face ratio MAPE | Multiface five-subject ratio MAPE | Multiface nose MAE | Multiface eye MAE |
|---|---:|---:|---:|---:|
| Raw UVFaceFusion | 6.57% | 8.01% | 1.05 mm | 2.19 mm |
| UVFaceFusion + frozen AST calibration | **3.21%** | 1.47% | 1.05 mm | 2.19 mm |
| Frozen nose and spread-camera eyes | 6.36% | 1.84% | 1.05 mm | **1.12 mm** |
| Local UV nose and spread-camera eyes | 4.99% | 2.19% | 0.70 mm | **1.12 mm** |
| Regularized UV nose and spread-camera eyes | 3.97% | 1.73% | **0.67 mm** | **1.12 mm** |
| Equal geometric blend of frozen and regularized nose widths | 3.67% | **1.39%** | 0.80 mm | **1.12 mm** |

The equal blend reduced the five-subject ratio error by 6.62 points versus raw UVFaceFusion, with a paired bootstrap interval of −8.00 to −5.49 points. Its 0.08-point advantage over calibrated UVFaceFusion has a wider interval around zero, −1.49 to +1.10 points. Across the four real subjects the original Face Studio pipeline completed, the blend achieved 1.46% versus 5.54% for Face Studio. The blend's calibrated out-of-fold AST-Face error was 3.39%. On the same raw scale it improved the tracked Multiface pilot from 28.64% to 22.07%, but worsened Stirling from 1.11% to 6.19% and Cafca from 26.78% to 39.69%. On Pixel-Face it measured 18.81% and 11.83% against the two annotation rules. No result establishes an improvement uniform across datasets.

Run `python research/score_regional_ratio.py` after the dense and spread-anchor benchmarks to reproduce the regional comparison. The per-case output is `research-data/regional-ratio-benchmark.json`.

I rescored the frozen predictions on the same 96 AST-Face subjects using the two alternative landmark definitions. With the supplied alar-crest labels, the regional fit scored 5.92% versus 5.27% for calibrated UVFaceFusion, a difference of +0.64 points (paired 95% bootstrap interval +0.11 to +1.19). With the registered nose width and the published inner-eye normalization, it scored 6.91% versus 7.80%, a difference of −0.89 points (−1.36 to −0.42). The original reference gave 3.67% versus 3.21%. The predictions and original calibration folds were held fixed for all three readings. This is a reference sensitivity analysis because the published alar crest is anatomically distinct from the alare. [AST-Face](https://github.com/zhaopu99/AST-face) · [Landmark definitions](https://www.facebase.org/resources/human/facial_norms/notes/)

### Frozen Pan Shot phone-photo protocol

Use the first eight released subjects (IDs 00–07), capture 00, which the acquisition notes describe as looking straight with a normal expression. Use each subject's LG Optimus left-camera views at 0°, ±22.5°, and ±45°. Preserve the five original decoded frames and apply the standard model preprocessing to each method. Freeze the regional fit and its two AST-only comparator calibrations before examining results. The frontal Kinect RGB and range captures are reserved for reference and never enter a model. These are phone images from a controlled camera sweep. They expand the capture domain without introducing an independently calibrated laser or 3dMD scan. [Download and acquisition details](https://usmile.at/downloads) · [Capture definitions, Table 6.1](https://usmile.at/sites/default/files/publications/findling_13_msc_thesis.pdf#page=58)

The reference pipeline requires a verified crop-to-native depth match and identifiable landmarks with local depth support. It reports an approximate ratio from nominal Kinect intrinsics, together with sensitivity to a two-pixel marking change, nearby depth readings, and a ±3% change in focal length. The two-pixel range was fixed after inspecting the reference image resolution, before reviewing predicted ratios. The scoring script retains reconstruction failures, reports matched-subject performance, and checks whether the sign of the difference survives the per-reference sensitivity ranges. These intervals describe an explicit perturbation model. They do not include all RGB–IR alignment or annotation error.

The model runs completed all eight sets. The Kinect RGB crop was about 83 pixels wide and the marked intercanthal span was 11.6–14.6 pixels. Seven references were scored. Subject 06 was excluded from error metrics because the spectacle frame obscured the two eye corners at reference resolution; its model predictions still count in coverage. The recovered depth crops matched the native frontal depth samples at 99.97–100%. The archived TIFF integer words decode as float32 ranges in metres. I used nominal 57° by 43° depth-camera fields of view in the absence of device-specific intrinsics. [Kinect programming guide](https://schupen.net/lib/tu/Kinect%20for%20Windows%20SDK%20Programming%20Guide/Kinect.for.Windows.SDK.Programming.Guide.pdf#page=145)

| Method on the same five original phone photos | Matched subjects | MAPE against Kinect point estimates |
|---|---:|---:|
| Original Face Studio | 7 | **15.15%** |
| Regional fit with local UV nose only | 7 | 17.15% |
| Regional fit with the frozen equal nasal blend | 7 | 19.80% |
| UVFaceFusion + frozen AST calibration | 7 | 22.93% |
| Raw UVFaceFusion | 7 | 28.05% |
| Official VGGTFace | 7 | 33.52% |
| Official MICA with five-mesh averaging | 7 | 34.15% |

The frozen regional blend's error was 3.13 percentage points below calibrated UVFaceFusion and 4.66 points above original Face Studio. With the reference perturbations included, its paired difference could range from −4.01 to +5.71 points versus calibrated UVFaceFusion and from −8.26 to +5.33 points versus original Face Studio. The Kinect point estimates and image coverage establish a phone-photo stress test. The reference uncertainty prevents a ranking robust to the declared perturbations on this cohort.

\`\`\`powershell
python -m pip install --target research-data/pan-shot/pydeps py7zr==1.1.4
\$env:PYTHONPATH = (Resolve-Path research-data/pan-shot/pydeps).Path
foreach (\$Archive in 'mobile','depth','segmented') { python research/panshot_archive.py --archive \$Archive }
foreach (\$Archive in 'depth','segmented') { python research/panshot_archive.py --archive \$Archive --subjects 0 1 2 3 4 5 6 7 }
# The mobile archive uses BCJ2. Download the 7zr console executable from the official 7-Zip site.
python research/panshot_archive.py --archive mobile --subjects 0 1 2 3 4 5 6 7 --sevenzip research-data/pan-shot/7zr.exe
python research/prepare_panshot_benchmark.py
Copy-Item research/panshot_reference_marks.json research-data/pan-shot/reference-marks.json
python research/panshot_reference.py
node research/render-ratio-data.mjs <browser-executable> --exact-frames --capture-set research-data/pan-shot
python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/pan-shot --batch-size 4
python research/run_dense_benchmark.py vggtface --capture-set research-data/pan-shot --batch-size 4
\$env:PYTHONPATH = (Resolve-Path research-data/multiface-pilot/scoring-deps).Path
foreach (\$subject in 0..7) { python research/run_mica_multiface.py --capture-set research-data/pan-shot --subject \$subject --device cpu }
python research/score_panshot_benchmark.py
python research/plot_panshot_benchmark.py
\`\`\`

The paired framing ablation uses a square crop 1.5 times the larger side of the landmark bounding box from the existing original replay. It preserves all original photo selections, stores the parent hashes and crop affine for each frame, and applies the same crops to all rerun methods. It uses the same Kinect references and frozen AST scalars.

The original phone frames contain a median face landmark span of about 101 by 116 pixels. Cropping increased the face's share of the model input and added no camera detail. All methods completed all eight sets in both framing conditions. On the seven matched references, original Face Studio changed from 15.15% to 14.91%, calibrated UVFaceFusion from 22.93% to 23.78%, the regional fit from 19.80% to 21.66%, VGGTFace from 33.52% to 37.18%, and MICA from 34.15% to 34.31%. The regional fit's crop-minus-full-frame difference was +1.85 points at the marked reference ratios. The reference perturbation range for this difference was −3.42 to +2.47 points.

\`\`\`powershell
python research/prepare_panshot_crops.py
node research/render-ratio-data.mjs <browser-executable> --exact-frames --capture-set research-data/pan-shot-face-crops
python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/pan-shot-face-crops --batch-size 4
python research/run_dense_benchmark.py vggtface --capture-set research-data/pan-shot-face-crops --batch-size 4
foreach (\$subject in 0..7) { python research/run_mica_multiface.py --capture-set research-data/pan-shot-face-crops --subject \$subject --device cpu }
python research/score_panshot_benchmark.py --capture pan-shot-face-crops
python research/compare_panshot_framing.py
python research/plot_panshot_benchmark.py --capture research-data/pan-shot-face-crops
\`\`\`

### Controlled resolution stress test on Multiface

The downsampled condition preserves the 25 input photos, fields of view, angles, identities and held-out camera references used for the five native Multiface cases. The original Pixel3DMM mask sets a resize factor targeting 116 facial pixels in height per view, based on the median Pan Shot photo span. Each entire photo is area-resampled and saved as PNG. All methods rerun from the resized photos. No original masks, meshes or measured camera parameters enter inference. Pan Shot additionally varies lens, sensor, image processing, pose and reference quality.

| Method | Paired identities | Native MAPE | Downsampled MAPE | Change |
|---|---:|---:|---:|---:|
| Original Face Studio | 4 | 5.54% | 4.43% | −1.11 pp |
| Raw UVFaceFusion | 5 | 8.01% | 9.97% | +1.96 pp |
| UVFaceFusion + frozen AST-Face calibration | 5 | 1.47% | 3.57% | +2.10 pp |
| Regional fit with the frozen equal nasal blend | 5 | 1.39% | 2.77% | +1.38 pp |
| Official VGGTFace | 5 | 18.68% | 24.68% | +6.00 pp |

Across all five downsampled identities, the regional fit improved on calibrated UVFaceFusion by 0.80 points, or 22.3% relative. The paired 95% bootstrap interval was −1.97 to +0.46 points. The range under leave-one-reference-camera-out perturbation was −1.54 to +0.37 points. Across the four shared successful cases, the regional fit achieved 3.37% versus 4.43% for original Face Studio. The difference was −1.05 points, paired 95% interval −4.43 to +2.94. Original Face Studio failed to find view 4 for the same identity at both resolutions. The dense methods completed both sets for all five identities. The controlled loss of detail did not reproduce the ranking inversion seen against Pan Shot's Kinect point estimates.

```powershell
python research/prepare_multiface_low_resolution.py
node research/render-ratio-data.mjs <browser-executable> --exact-frames --capture-set research-data/multiface-low-resolution
python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/multiface-low-resolution --batch-size 5
python research/run_dense_benchmark.py vggtface --capture-set research-data/multiface-low-resolution --batch-size 5
python research/score_multiface_low_resolution.py
python research/plot_multiface_low_resolution.py
```

### 4DMaja real-video pilot with an independent DI4D scan

The authors paired a public talk video with a separate neutral DI4D facial scan of the same speaker taken within two months. Their official ZIP supports byte-range download. The pilot fixes the original frames 169, 193, 97, 1 and 349 before inference. These represent distinct head poses from an uneven sweep and include natural speech expressions. This is one identity with an independent scan. It does not replicate a neutral phone capture session. [4DMaja dataset and paper](https://ibug.doc.ic.ac.uk/resources/itwmm/)

I marked the alar extrema and medial eye corners directly on the untextured neutral scan under two light directions. The ratio at the central marks is 1.3499. Perturbing each coordinate by 0.020 mesh units gives a ratio range of 1.0443 to 1.7429. The OBJ coordinates are normalized, so the evaluator scores this dimensionless ratio and gives no physical width error. The interval describes marking sensitivity and is too wide to establish this case's ranking among the strongest methods.

| Method | Predicted ratio | Absolute percentage error | Change vs original |
|---|---:|---:|---:|
| Original Face Studio | 1.0913 | 19.15% | Reference |
| UVFaceFusion + frozen AST-Face calibration | 1.0848 | 19.63% | +0.48 pp |
| Regional fit with the frozen equal nasal blend | 1.0741 | 20.43% | +1.27 pp |
| Raw UVFaceFusion | 1.0128 | 24.97% | +5.81 pp |
| MICA + five-mesh mean | 0.9174 | 32.04% | +12.88 pp |
| Official VGGTFace, default | Incomplete | — | — |
| VGGTFace, relaxed bundle adjustment | 0.8670 | 35.77% | +16.62 pp |

The regional fit was worse by 0.79 points at the central scan annotation versus calibrated UVFaceFusion. Across the prescribed scan annotation range, the difference spans −1.02 to +0.99 points. One identity cannot provide a subject-level confidence interval.

The default VGGTFace run dropped view 4 after finding 173 inliers, below its 256-inlier threshold. It then returned an empty bundle-adjusted point set and no mesh. A distinct recovery run used the released argument interface, a 12 px reprojection threshold in place of 8 px, and a 128-inlier minimum in place of 256. The scorer verifies identical preprocessing files for all five views. This recovered a mesh and did not improve the ratio for the central scan marks. Its low bundle-adjustment residual of 0.081 px is compatible with large ratio error because the adjustment optimizes the same observed correspondences rather than independent anatomical dimensions.

```powershell
python -m pip install --target research-data/4dmaja-real/pydeps remotezip==0.12.3
$env:PYTHONPATH = (Resolve-Path research-data/4dmaja-real/pydeps).Path
python research/fetch_4dmaja_sample.py 169 193 97 1 349
python research/prepare_4dmaja_sample.py
node research/render-ratio-data.mjs <browser-executable> --exact-frames --capture-set research-data/4dmaja-real
python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/4dmaja-real --batch-size 1
python research/run_dense_benchmark.py vggtface --capture-set research-data/4dmaja-real --batch-size 1
& ./research/run_4dmaja_vggtface_recovery.ps1
$env:PYTHONPATH = (Resolve-Path research-data/multiface-pilot/scoring-deps).Path
python research/run_mica_multiface.py --capture-set research-data/4dmaja-real --subject 0 --device cpu
python research/score_4dmaja_sample.py
```

For larger scan-backed cohorts, H3DS v2 pairs calibrated iPad Pro imagery with a high-quality Artec Eva scan across 59 identities, with access reviewed through an academic email. Headspace offers an auxiliary five-original-view package alongside its 3dMD head scan dataset. Its photographs come from the scanner rig itself. They would support cross-site validation of the landmark readout, with a separate mobile cohort required for phone-domain validation. Students request Headspace through a supervisor. [H3DS v2](https://github.com/CrisalixSA/h3ds) · [Headspace](https://www-users.york.ac.uk/~np7/research/Headspace/)

### How much the ratio depends on which photo is missing

The original exact-replay evaluator requires all five detections. The subset-study replay keeps a separate output and can estimate a ratio if four original detections remain. There is no fifth-photo substitution. On complete groups, the study reruns the same fusion over every four- and three-view subset, keeping each image's original weight. It also tests the median of the full result and the five four-view ratios. For a fixed three-photo comparison, order subsets by estimated yaw span, using pose estimates from the full group before any subsetting. This simulates selecting a subset from five available photos. It does not simulate a three-photo capture from scratch. H3D-Net and H3DS also vary view count explicitly for surface reconstruction. [H3D-Net](https://openaccess.thecvf.com/content/ICCV2021/papers/Ramon_H3D-Net_Few-Shot_High-Fidelity_3D_Head_Reconstruction_ICCV_2021_paper.pdf#page=6) · [H3DS protocols](https://github.com/CrisalixSA/h3ds)

The original replay matches the full five-view results for all paired subjects. Accepting four detections recovers one AST-Face case (9.23% ratio error), the same Multiface identity at native and reduced resolution (15.84% and 15.83%), one Stirling set (14.48%), and two CaFCA sets (27.88% and 52.76%). Stirling's two captures represent one identity. Pan Shot and 4DMaja had no missing detections in the scored cases. The current evaluation never infers successful cases from unscored photos.

On 96 paired AST-Face renders, the subset median reduced raw MAPE from 14.21% to 14.04%. After applying the same fold-local scalar procedure separately to both methods, the five-view original scored 3.70% and the median scored 3.74%. The difference was +0.04 points, paired 95% interval −0.04 to +0.11. The median is currently an ablation. In the three-view comparison, the widest triplets beat the narrowest by 2.70 points on downsampled Multiface and 3.86 points on Pan Shot. They were 1.04 points worse on AST-Face and 7.89 points worse on the two matched CaFCA sets. Yaw span alone is an inconsistent selector for this ratio.

A second ablation estimated yaw with the ordinary five-view fusion, then reran fusion using a per-view weight of max(0.25, cos²(yaw)) in place of the fixed index weights. It keeps all photos and reduces the influence of more foreshortened landmarks. AST-Face out-of-fold calibration yielded 3.69% versus 3.70% for calibrated original Face Studio (difference −0.01 points, paired 95% interval −0.10 to +0.07). The raw yaw weights raised MAPE by 0.34 points on the native Multiface holdout, 1.14 points on the native expansion and 0.81 points on the downsampled sets. On Pan Shot they reduced error by 0.03 points. These results do not support weighting all regions with the same yaw curve.

For a matched four-photo benchmark of the official dense models, fix the removed view to index 4, corresponding to the second extreme view in the Multiface acquisition protocol. This is the view that Face Studio missed on subject 1. Keep the original held-out-camera references, checkpoint weights and AST-Face scale, and rerun mesh inference on the four original photos with that view absent.

| Method | Five-view coverage | Four-view coverage | Five-view MAPE on common cases | Four-view MAPE on common cases |
|---|---:|---:|---:|---:|
| Original Face Studio | 4/5 | 5/5 | 5.54% | 6.49% |
| Raw UVFaceFusion | 5/5 | 5/5 | 8.01% | 8.20% |
| UVFaceFusion + frozen AST calibration | 5/5 | 5/5 | 1.47% | **1.68%** |
| Regional equal nasal blend and spread-camera eyes | 5/5 | 5/5 | **1.39%** | 2.07% |
| VGGTFace | 5/5 | 5/5 | 18.68% | 20.20% |

With four input photos and all five subjects included, original Face Studio scored 8.36%. On the recovered case alone, calibrated UVFaceFusion had 0.13% error and the regional fit had 2.39%. The regional fit's loss from dropping the fifth view was +0.67 points, paired 95% interval +0.41 to +1.00. Its four-view error exceeded calibrated UVFaceFusion by 0.39 points with a paired 95% interval of −1.29 to +2.07. This tests one omitted angle on five subjects and does not establish a general four-view ranking.

The four-view UVFaceFusion batch used 47.4 s for preprocessing and 76.5 s for official inference, with 47.0 s and 49.6 s respectively for VGGTFace. These timings include startup and file I/O and exclude the separate regional fit.

```powershell
node research/render-ratio-data.mjs <browser-executable> --exact-frames --subset-study
foreach ($capture in 'multiface-holdout','multiface-expansion','multiface-low-resolution','pan-shot','pan-shot-face-crops','4dmaja-real','stirling-public','cafca-sample') {
  node research/render-ratio-data.mjs <browser-executable> --exact-frames --subset-study --capture-set "research-data/$capture"
}
python research/score_view_subsets.py
python research/plot_view_subsets.py
python research/prepare_multiface_four_views.py
python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/multiface-four-views --batch-size 5
python research/run_dense_benchmark.py vggtface --capture-set research-data/multiface-four-views --batch-size 5
python research/score_multiface_four_views.py
```

### Per-landmark view reliability

The original regional fit blends the frozen and locally fitted nasal widths and uses a separate inner-eye fit. The new comparison freezes the two existing camera solvers, the same five source photographs, the released UVFaceFusion model, RTMPose crops, held-out references, and all AST-Face folds. For the nasal fit, ray-test each landmark against the predicted mesh and weight visible UV samples by the absolute cosine between the view ray and local surface normal, with a floor of 0.15. For the inner-eye fit, use the square of the component of the fitted eye-width direction perpendicular to the camera ray, with the same floor. Test each change independently and together. The nasal fit also tests whether allowing each side to refine independently of the UV eye support changes the result. On the evaluated captures that change by itself returned the original estimates.

Visibility-aware alignment and landmark uncertainty are established methods. The experimental question here is whether independent viewing geometry weights for a named 3D ratio reduce both the ratio error and its two physical component errors. FlowFace learns dense correspondence and uncertainty, whereas this experiment holds the existing detectors fixed and computes weights from the mesh and camera estimates. [LUVLi, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Kumar_LUVLi_Face_Alignment_Estimating_Landmarks_Location_Uncertainty_and_Visibility_Likelihood_CVPR_2020_paper.pdf#page=1) · [FlowFace, CVPR 2024](https://felixtaubner.github.io/flowface/) · [FaceBase landmark definitions](https://www.facebase.org/resources/human/facial_norms/notes/)

| Method | AST-Face out-of-fold ratio MAPE | Native Multiface ratio MAPE | Downsampled Multiface ratio MAPE | Pan Shot ratio MAPE | Native Multiface nose / inner-eye MAE |
|---|---:|---:|---:|---:|---:|
| Calibrated UVFaceFusion | **3.21%** | 1.47% | 3.57% | 22.93% | 1.046 / 2.190 mm |
| Previous regional fit | 3.39% | 1.39% | 2.77% | 19.80% | **0.801 / 1.125 mm** |
| Nasal visibility and incidence | 3.71% | **1.24%** | **2.40%** | 20.17% | 0.815 / 1.125 mm |
| Eye width observability | 3.35% | 1.48% | 2.99% | **19.76%** | 0.801 / 1.157 mm |
| Both | 3.76% | 1.27% | 2.41% | 20.12% | 0.815 / 1.157 mm |

Calibrate each AST-Face method on its existing training folds. Keep all regional methods uncalibrated for the external columns and use the frozen AST-Face multiplier for the UVFaceFusion external control. The component errors use the published camera rig to scale the mesh for scoring. This operation does not affect inference. The UVFaceFusion scalar adjusts its ratio only, so its component errors describe the UVFaceFusion mesh after the same rig normalization.

The nasal method reduced native Multiface error by 0.15 points versus the previous regional fit (paired 95% interval −1.25 to +0.94), and by 0.23 points versus calibrated UVFaceFusion (−1.61 to +1.15). At reduced resolution, it gained 0.37 points over the previous fit (−1.49 to +0.94), and 1.16 points over calibrated UVFaceFusion (−2.62 to +0.45). The reduced-resolution difference versus the previous regional fit stays negative (−0.65 to −0.03) across the leave-one-reference-camera-out perturbations. This bound is conditional on the five existing identities and differs from the subject bootstrap. Ratio gains did not consistently improve component MAE.

On Stirling, the nasal weights changed 6.19% to 4.69% across two five-photo sets of one identity. On the four matched CaFCA renders, nasal weighting scored 39.25% versus 35.79% for calibrated UVFaceFusion. On 4DMaja, both weights scored 19.36% versus 19.63% for calibrated UVFaceFusion, within the pilot's scan-mark sensitivity. At the AST-Face alar-crest reference, nasal weighting raised raw error from 5.92% to 7.28% against the previous region fit. With the alternate eye normalization it lowered error from 6.91% to 5.72%. Neither landmark definition was used to fit the new weights.

```powershell
python research/score_view_reliability.py --phase ast
python research/score_view_reliability.py --phase external
python research/summarize_view_reliability.py
python research/score_nasal_weight_terms.py
python research/plot_view_reliability.py
```

#### Which nasal term contributes

Keeping the prior and the inner-eye fit fixed, test nasal visibility alone, incidence alone and incidence with a soft visibility multiplier. The last method uses a multiplier of 0.25 when the mesh predicts occlusion and 1.0 otherwise. This is exploratory model selection on the same external subjects.

| Nasal variant | AST-Face out-of-fold ratio MAPE | Native Multiface ratio MAPE | Downsampled Multiface ratio MAPE | Pan Shot ratio MAPE | Native Multiface nose-width MAE |
|---|---:|---:|---:|---:|---:|
| Previous regional fit | 3.39% | 1.39% | 2.77% | 19.80% | 0.801 mm |
| Hard visibility alone | 3.90% | **0.94%** | **2.22%** | 20.36% | 0.876 mm |
| Incidence alone | 3.45% | 1.59% | 2.81% | **19.75%** | **0.700 mm** |
| Incidence with soft visibility | 3.59% | 1.26% | 2.58% | 20.11% | 0.781 mm |

Hard visibility alone accounted for the largest ratio gain on Multiface. The difference versus calibrated UVFaceFusion was −0.53 points on native images (paired 95% interval −2.06 to +1.00) and −1.35 points after downsampling (−2.66 to −0.02). The latter difference stayed between −2.24 and −0.06 points under the declared reference perturbations. Those results come from the same five identities across resolutions and multiple exploratory comparisons. Hard visibility made nose width itself 0.075 mm worse on average than the previous regional fit. Soft visibility improved ratio and nose-width point estimates on native Multiface, with a paired interval that included zero for each gain. Incidence alone improved nose width more, while increasing ratio error. This divergence matters when using ratio gains to describe anatomical accuracy.

### Frozen visibility replication on fresh identities

The primary candidate was fixed to nasal incidence with a 0.25 multiplier for an occluded anchor. The controls were AST-calibrated UVFaceFusion and the previous regional fit. Input manifests, method source, the UV calibration record, and RTMPose weights were hashed before scoring. Hard visibility, incidence alone, raw UVFaceFusion, original Face Studio and VGGTFace were secondary comparisons. No parameters were fit on the new subject identities.

#### Fresh real phone photographs

Use Pan Shot subjects 08–15 from the same neutral five-angle LG Optimus protocol as subjects 00–07. The input photos and the separately acquired frontal Kinect references are disjoint. Six of eight reference annotations passed the original checks. Subject 08 was excluded because the archived depth crop matched only 7.6% of the native depth samples at its best placement. Subject 14 was excluded because eyewear obscured the reference eye corners. All methods returned a result for all eight sets. [Pan Shot dataset](https://usmile.at/downloads)

| Method | Fresh Pan Shot, 6 references | All Pan Shot, 13 references |
|---|---:|---:|
| Original Face Studio | **13.91%** | **14.58%** |
| Previous regional fit | 16.99% | 18.50% |
| Incidence only | 16.73% | 18.36% |
| Soft nasal visibility | 16.93% | 18.64% |
| Hard nasal visibility | 17.24% | 18.92% |
| Calibrated UVFaceFusion | 19.08% | 21.15% |
| Raw UVFaceFusion | 24.45% | — |
| Official VGGTFace | 33.55% | — |

On the six fresh references, soft visibility was 2.15 points better than calibrated UVFaceFusion (paired subject bootstrap 95% interval −4.85 to +0.50), 0.06 points better than the previous regional fit (−1.05 to +0.57), and 3.02 points worse than original Face Studio (+0.48 to +5.37). The reference-mark sensitivity range for the latter difference was −7.00 to +4.47 points. Pooling the disjoint Pan Shot cohorts makes the soft rule's estimate 2.51 points better than calibrated UVFaceFusion, 0.14 points worse than the previous regional fit, and 4.07 points worse than the app. The subject bootstrap treats the nominal Kinect reference marks as fixed. The rank can reverse under the prescribed reference perturbations.

#### Fresh synchronized rig photographs

Use Multiface v2 identities 002421669 and 5067077, both outside the prior five-person Multiface cohort and the separate tracked-mesh pilot. Select the five input and three disjoint reference cameras using the first available head transform in the neutral take as a pose estimate. Retrieve the first PNG in the frontal archive and its simultaneous counterparts. All inference uses original RGB images with its original preprocessing. The subject 8 far-side alar landmark was occluded in one reference camera and was triangulated using the other two. Reference sensitivity for that subject uses held-out view pairs and ±4 undistorted-pixel perturbations per visible mark. Reprojection errors are computed only for visible marks. The calibration rig enters the component scoring and supplies no camera inputs to the compared methods. [Multiface technical report](https://arxiv.org/abs/2207.11243) · [Official data release](https://github.com/facebookresearch/multiface)

| Method | Multiface v2 fresh ratio MAPE, 2 identities | Nose / inner-eye MAE after rig scaling |
|---|---:|---:|
| Calibrated UVFaceFusion | **2.73%** | 0.243 / 3.207 mm |
| Previous regional fit | 3.43% | 0.248 / 0.878 mm |
| Incidence only | 3.00% | 0.566 / 0.878 mm |
| Soft nasal visibility | 3.15% | 0.542 / 0.878 mm |
| Hard nasal visibility | 3.55% | 0.424 / 0.878 mm |
| Original Face Studio | 8.25% | — |
| Raw UVFaceFusion | 8.64% | — |
| Official VGGTFace | 15.84% | — |

All pipelines returned outputs for both subjects. Soft visibility reduced ratio error by 0.28 points compared with the previous regional fit and increased nose-width error by 0.29 mm. It increased ratio error by 0.42 points compared with calibrated UVFaceFusion (reference sensitivity −1.96 to +0.69). The original regional fit reduced the eye-width MAE by 2.33 mm relative to the raw UVFaceFusion mesh with the same evaluation scale. No visibility variant led on the ratio while also improving both physical errors. These two identities are insufficient for a stable population ranking. The full-archive downloads for the three unused v1 identities remained incomplete, so the fresh study includes only the two v2 identities selected and fetched by range.

```powershell
$pan = 'research-data/pan-shot-fresh'
$v2 = 'research-data/multiface-fresh-v2'
New-Item -ItemType Directory -Force $pan | Out-Null
foreach ($archive in 'mobile','depth','segmented') {
  Copy-Item "research-data/pan-shot/$archive-archive-index.json" $pan
}
if (-not (Test-Path "$pan/lg.7z")) {
  New-Item -ItemType HardLink -Path "$pan/lg.7z" -Target (Resolve-Path 'research-data/pan-shot/lg.7z').Path | Out-Null
}
$env:PYTHONPATH = (Resolve-Path 'research-data/pan-shot/pydeps').Path
foreach ($archive in 'mobile','depth','segmented') {
  python research/panshot_archive.py --output $pan --archive $archive --subjects 8 9 10 11 12 13 14 15 --sevenzip research-data/pan-shot/7zr.exe
}
python research/prepare_panshot_benchmark.py --output $pan --subjects 8 9 10 11 12 13 14 15
Copy-Item research/panshot_fresh_reference_marks.json "$pan/reference-marks.json"
python research/panshot_reference.py --capture $pan
python research/prepare_multiface_fresh_v2.py
Copy-Item research/multiface_fresh_v2_marks.json "$v2/reference-marks.json"
python research/score_frozen_visibility.py --capture $pan --kind pan-shot --freeze
python research/score_frozen_visibility.py --capture $v2 --kind multiface --freeze
foreach ($dataset in $pan,$v2) {
  node research/render-ratio-data.mjs <browser-executable> --exact-frames --capture-set $dataset
  python research/run_dense_benchmark.py uvfacefusion --capture-set $dataset --batch-size 4
  python research/run_dense_benchmark.py vggtface --capture-set $dataset --batch-size 4
}
python research/score_frozen_visibility.py --capture $pan --kind pan-shot
python research/score_frozen_visibility.py --capture $v2 --kind multiface
python research/score_combined_pan_visibility.py
python research/plot_frozen_visibility.py
```

### Learning how far to move each regional width

Use the frozen UVFaceFusion mesh widths as the starting point. Write the two local corrections as log-width changes from that mesh. The candidate takes an independently selected fraction of each change before dividing the resulting widths. A single scalar calibrates the final ratio, as it does for the UVFaceFusion comparator. Camera estimation, detector preprocessing, local optimization, photos and underlying mesh weights remain fixed.

For each of the five original AST-Face folds, jointly select the two correction fractions from 0, 0.25, 0.50, 0.75 and 1.0 using only the training subjects. Compare direct selection on the registered reference, direct selection with each correction clipped to its training 90th percentile in magnitude, and selection that minimizes the worst excess error over calibrated UVFaceFusion across the three available anatomical readings. In the third variant the ratio scalar still fits the registered reference. The alar crest and alare are anatomically distinct. The auxiliary readings represent sensitivity to what is measured, and are not interchangeable ground truth for the end goal. Report outer-fold scores, then select one frozen setting on all 96 AST-Face training subjects and apply it unchanged to external images. [FaceBase landmark definitions](https://trackhub.facebase.org/resources/human/facial_norms/notes/) · [Review of landmark accuracy by region](https://pmc.ncbi.nlm.nih.gov/articles/PMC13180338/)

| Method | AST-Face out-of-fold | Native Multiface | Same Multiface photos downsampled | Same Multiface identities, four photos | Fresh Multiface v2 | Fresh Pan Shot |
|---|---:|---:|---:|---:|---:|---:|
| Calibrated UVFaceFusion | 3.21% | 1.47% | 3.57% | 1.68% | **2.73%** | 19.08% |
| Previous regional fit | — | 1.39% | 2.77% | 2.07% | 3.43% | 16.99% |
| Previous regional fit with fold calibration | 3.39% | 1.88% | 3.65% | 2.39% | 3.37% | 17.87% |
| Blend selected on the registered reference | 3.01% | 3.88% | 5.45% | 4.08% | 4.39% | 19.64% |
| Same selection with bounded corrections | **3.00%** | 3.88% | 5.45% | 4.08% | 4.39% | 19.79% |
| Blend selected across three references | 3.11% | **0.90%** | 2.42% | **1.35%** | 2.99% | 16.94% |
| Same geometry with original UV calibration | 3.90% | 1.11% | **2.25%** | 1.49% | 3.02% | **16.21%** |
| New scalar on the original UV mesh | 4.08% | 2.44% | 4.51% | 2.64% | 3.11% | 19.87% |

The three-reference criterion selected a quarter of each width correction on the full AST training set. Fold-specific coefficients vary, with the nose fraction ranging from 0 to 0.25 and eye fraction from 0 to 0.50. Its AST improvements relative to calibrated UVFaceFusion are 0.11 points for the registered reference and 0.02 points for the released alar crest. Error against the alternate eye normalization is 7.80% for both. The paired intervals include zero for all three readings.

On downsampled Multiface, the quarter correction with the original UV scalar lowered error by 1.32 points (paired 95% interval −2.21 to −0.41). Its difference stayed between −2.16 and −0.12 points under reference-camera perturbations. The changed scalar alone increased error to 4.51%. The geometry change accounts for the gain on that cohort. The three-view Pixel-Face scan provides a negative control for transfer. Compared with calibrated UVFaceFusion, the three-reference blend increased error from 3.69% to 6.69% against the manual alare marks, and from 10.17% to 13.35% against the released near-alar points. It also increased error on the Stirling and CaFCA cohorts. Original Face Studio still led fresh Pan Shot at 13.91% under the central Kinect annotations.

With measured rig scale applied only for scoring, the quarter correction improves both physical widths against the raw UVFaceFusion mesh on native Multiface, from 1.046 / 2.190 mm MAE to 0.925 / 1.563 mm. The previous regional fit still has smaller physical errors of 0.801 / 1.125 mm despite higher ratio error. On fresh Multiface v2 the corresponding errors are 0.243 / 3.207 mm for the original mesh, 0.203 / 2.526 mm for the quarter correction, and 0.248 / 0.878 mm for the previous regional fit. The ratio scalar is excluded from component precision claims.

```powershell
python research/score_regional_shrinkage.py
python research/plot_regional_shrinkage.py
```

### Camera spread with five input photos held fixed

Use the same two Multiface v2 identities, the same synchronized frames, the same frontal camera, and the same held-out reference photographs. Keep five views and replace the oblique input cameras with choices nearest ±15° and ±30°, excluding reference cameras. The approximate rig yaw spans change from 107–109° to 58–60°. Those angles are calculated using the same neutral-take head-pose proxy as the wide set. The scored methods receive RGB only.

| Frozen method | Wide configuration | Narrow configuration |
|---|---:|---:|
| Fixed 35 cm Face Studio replay | 8.25% | 9.36% |
| Calibrated UVFaceFusion | **2.73%** | 5.48% |
| Previous regional fit | 3.43% | 3.00% |
| Soft nasal visibility | 3.15% | **2.51%** |
| Quarter-correction blend with its fitted ratio scalar | 2.99% | 3.85% |
| Same quarter correction with the original UV scalar | 3.02% | 2.90% |
| Official VGGTFace | 15.84% | 25.02% |

With narrow views, soft nasal visibility reduced mean absolute ratio error by 2.97 points versus calibrated UVFaceFusion. The range under reference annotation perturbations was −5.62 to +0.93 points. Using the quarter correction with the original scalar had a wide-to-narrow change of −0.12 points on the same two people. The independently predicted nose and eye widths also vary: with narrow views soft visibility has mean errors of 0.116 mm and 0.882 mm, compared with 0.191 mm and 4.177 mm for the raw UV mesh after the same scoring registration. Two people support a matched case study and cannot establish how much yaw spread a deployment needs. Studies of smartphone photogrammetry also find that measurement uncertainty varies by landmark, even with a structured-light reference. [Landmark uncertainty study](https://pubmed.ncbi.nlm.nih.gov/42432388/)

```powershell
python research/prepare_multiface_v2_narrow.py
python research/score_frozen_visibility.py --capture research-data/multiface-v2-narrow --kind multiface --freeze
python research/score_frozen_shrinkage.py --capture research-data/multiface-v2-narrow --freeze
node research/render-ratio-data.mjs <browser-executable> --exact-frames --capture-set research-data/multiface-v2-narrow
python research/run_dense_benchmark.py uvfacefusion --capture-set research-data/multiface-v2-narrow --batch-size 2
python research/run_dense_benchmark.py vggtface --capture-set research-data/multiface-v2-narrow --batch-size 2
python research/score_frozen_visibility.py --capture research-data/multiface-v2-narrow --kind multiface
python research/score_frozen_shrinkage.py --capture research-data/multiface-v2-narrow
```

### Audit of the Face Studio baseline

Earlier results called the fixed-distance replay Original Face Studio. That benchmark shares the production fusion algorithm and overlay measurement. It supplies a fixed 35 cm distance, the first-view weight and the first 468 landmarks. The actual upload path decodes images through `detectPhoto`, estimates pose and quality, and uses the current production `reconstruct` function. The app's photo-upload UI accepts one image. The two five-input conditions assemble five detected captures through the production reconstruction API: photo settings apply the profile prior without perspective correction, while scan settings use measured face transforms and the scan's focal-length logic where supported. The same source-PNG hashes were checked. Reducing the texture resolution only skips texture work, since the positions used to compute the ratio are generated before baking.

| Matched cohort | Cases | Fixed 35 cm replay | Single photo upload | Five photos, upload settings | Five photos, scan settings |
|---|---:|---:|---:|---:|---:|
| AST-Face renders | 94 | 14.21% | 15.94% | 16.89% | **12.96%** |
| All Pan Shot | 22 | 15.30% | 14.71% | **14.25%** | 15.00% |
| Downsampled Multiface | 4 | 4.43% | 7.47% | 7.97% | **3.16%** |
| Multiface v2, wide | 2 | 8.25% | 10.47% | 10.52% | **8.08%** |
| Multiface v2, narrow | 2 | **9.36%** | 10.47% | 12.41% | 9.56% |

The production scan settings reduced AST-Face replay error by 1.25 points (paired 95% interval −1.44 to −1.06) and downsampled Multiface error by 1.27 points (−1.93 to −0.61). For the four subjects all paths completed at reduced resolution, the three-reference quarter-correction blend scored 3.02% against 3.16% for the five-photo production scan settings. Earlier comparisons based on 4.43% fixed-distance replay overstate the advantage against the production scan geometry. On Pan Shot, the photo-settings gain over the old replay was 1.04 points at the marked ratios (paired 95% interval −1.54 to −0.51), and ranged from −1.65 to +2.51 points under the declared reference perturbations. The single-photo upload returned a result for all 97 AST cases, the previous replay for 96, and both five-view production conditions for 94. The 94-row table comparison uses the intersection.

To match the calibration budget, fit a scalar independently for each production path and UVFaceFusion on the same 94 common AST subjects in the original folds. Out-of-fold error is 3.22% for UVFaceFusion, 3.55% for five photos with upload settings, 3.64% for five photos with scan settings, 3.67% for a single upload, and 3.73% for the fixed-distance replay. Resampling intervals for the calibrated production differences versus UVFaceFusion all include zero. The separate AST-trained production scalars worsen the original uncalibrated production paths on the Pan Shot cohorts. The report keeps the raw and calibrated scores separate.

```powershell
$browser = '<browser-executable>'
foreach ($name in 'pan-shot-final','pan-shot-fresh','pan-shot','multiface-fresh-v2','multiface-v2-narrow','multiface-holdout','multiface-expansion','multiface-low-resolution') {
  node research/render-ratio-data.mjs $browser --exact-frames --production-study --capture-set "research-data/$name"
}
node research/render-ratio-data.mjs $browser --exact-frames --production-study
python research/score_production_baseline.py
python research/plot_production_baseline.py
```

### Remaining Pan Shot subjects and the full phone cohort

The final Pan Shot split includes subjects 16–29, staged from the same released archives with the same five angles, capture number and Kinect scoring rules used earlier. The thirteen original/fresh reference subjects and the nine final-split reference subjects are disjoint. The final split excludes three cases with obscuring eyeglasses and two with unmatched Kinect depth crops. Across the three splits, 22 of 30 subjects have eligible Kinect references. Face Studio and both official dense pipelines reconstructed all 30 sets. The reference geometry is approximate and its declared annotation perturbations are preserved.

| Method | Final split, 9 references | All Pan Shot, 22 references |
|---|---:|---:|
| Face Studio, five photos with upload settings | **15.35%** | **14.25%** |
| Face Studio, single photo upload | 15.76% | 14.71% |
| Face Studio, five photos with scan settings | 16.06% | 15.00% |
| Face Studio, fixed 35 cm replay | 16.34% | 15.30% |
| Previous regional fit | 19.67% | 18.98% |
| Quarter geometry correction with original UV calibration | 20.33% | 19.29% |
| Quarter geometry correction with fitted UV calibration | 21.11% | 20.06% |
| Calibrated UVFaceFusion | 22.79% | 21.82% |
| Official VGGTFace | 34.30% | — |

The fitted quarter correction remains 1.76 points better than calibrated UVFaceFusion on the central reference values pooled across Pan Shot. It is 4.76 points worse than the fixed-distance app replay and 5.80 points worse than the app's five-photo upload-settings reconstruction on those same 22 subjects. For the comparison with the fixed-distance replay, the 95% subject-bootstrap interval is +3.00 to +6.25 points and the reference perturbation range is −11.40 to +6.98 points. Uncertainty in the Kinect color and depth reference prevents a definitive ranking on this phone dataset.

To reproduce the final split, use the Pan Shot replication commands for subjects 16–29 with output directory `research-data/pan-shot-final`. Use the published `lg.7z`, Kinect depth and segmented archives, then copy `research/panshot_final_reference_marks.json` to the output as `reference-marks.json`. Run both official dense entry points, the fixed replay and the production replay. Run the visibility and shrinkage scorers with `--freeze` before scoring. After all three split reports are in place, run `python research/score_pan_shot_all.py` and `python research/score_production_baseline.py`.

### Fresh Multiface v1 and all native rig captures

The three earlier v1 transfers were completed using byte ranges. The new identities are 2183941, 6674443 and 6795937. Use the existing mid-neutral-frame and camera-choice protocol, with five input and three disjoint reference cameras. Reference marks were made on the source images before scoring model predictions. A four-pixel perturbation of each visible undistorted mark, combined with alternative reference-camera pairs, gives the reported sensitivity range. These references are separately triangulated from camera photographs and are not independent hardware scans.

| Method | Three fresh v1 identities | All ten native Multiface identities | Pooled nose / inner-eye MAE |
|---|---:|---:|---:|
| Calibrated UVFaceFusion | 21.81% | 7.82% | 0.772 / 4.494 mm |
| Previous regional fit | 22.77% | 8.21% | **0.706 / 3.085 mm** |
| Quarter correction with its fitted scalar | 21.51% | 7.50% | 0.730 / 3.918 mm |
| Quarter correction with original UV calibration | **20.73%** | **7.38%** | 0.730 / 3.918 mm |
| Fixed 35 cm Face Studio replay | 22.71% (2/3) | 10.51% (8/10) | — |
| Official VGGTFace | 38.38% (2/3) | 22.43% (9/10) | — |

The physical widths are scored across nine native cases with common successful rig registration and complete component outputs. Scaling is based on the input-camera rig with non-target correspondences and affects evaluation only. The two quarter-correction variants share identical geometry, so their physical errors agree by construction.

The quarter correction with the original UV scalar improved pooled native Multiface error by 0.45 points versus calibrated UVFaceFusion. The paired 95% interval was −1.47 to +0.60, and the range under the reference perturbations was −1.42 to +0.85. On the three fresh v1 cases the improvement was 1.08 points (−2.01 to −0.17), with reference sensitivity −1.29 to +1.30. The data support continuing the quarter correction for ratio research and keeping the previous regional fit for physical-width evaluation. The ranking between the quarter correction and calibrated UVFaceFusion is uncertain across held-out people.

One v1 subject missed three views in the fixed Face Studio replay and produced an empty VGGTFace face mask in view 4. UVFaceFusion still produced a mesh. One local UV fit lacked enough non-target observations to estimate its nasal cameras. The earlier regional solver used its existing nose fallback and fitted what it could with the spread-camera eye method. The quarter correction uses that same fallback geometry. The official VGGTFace failure remains visible in coverage. A guard in the scoring code skips undistortion when a calibrated reference-registration view has no valid UV pixels. Existing fully visible reference comparisons retain their original triangulation results.

```powershell
$v1 = 'research-data/multiface-fresh-v1'
python research/prepare_multiface_holdout.py --output $v1 --identities 2183941 6674443 6795937 --first-index 5 --range-only
Copy-Item research/multiface_fresh_v1_marks.json "$v1/reference-marks.json"
python research/score_frozen_visibility.py --capture $v1 --kind multiface --freeze
python research/score_frozen_shrinkage.py --capture $v1 --freeze
node research/render-ratio-data.mjs <browser-executable> --exact-frames --capture-set $v1
node research/render-ratio-data.mjs <browser-executable> --exact-frames --production-study --capture-set $v1
python research/run_dense_benchmark.py uvfacefusion --capture-set $v1 --batch-size 3
python research/run_dense_benchmark.py vggtface --capture-set $v1 --batch-size 3
python research/score_frozen_visibility.py --capture $v1 --kind multiface
python research/score_frozen_shrinkage.py --capture $v1
python research/score_native_multiface_all.py
python research/plot_external_validation_summary.py
```

### Pan Shot oblique Kinect reference pilot

I registered the released Kinect depth at ±22.5° to the original frontal Kinect capture for the same neutral sweep. The seven initially eligible subjects came from the first eight-subject cohort. The photographs and predictions were frozen. The Kinect was a separate sensor from the LG phone used for inference, though the reference views shared the same Kinect. The reconstruction fit translation and selected yaw from a grid around the capture angle using non-target forehead and cheek samples. A different checkerboard of surface samples provided a held-out median distance. The geometric screening used a 7 mm surface threshold and a separate within-landmark agreement check of 15 mm per mark. The latter was an exploratory screening threshold and was applied without optimizing predictions. [Pan Shot data](https://usmile.at/downloads) · [Capture thesis, Table 6.1](https://usmile.at/sites/default/files/publications/findling_13_msc_thesis.pdf#page=58)

| Oblique reference screening | Views |
| --- | ---: |
| Attempted | 14 |
| Released crop failed to match native depth | 5 |
| Failed held-out surface alignment | 3 |
| Passed surface alignment but failed landmark agreement | 6 |
| Accepted | 0 |

The six views that passed the surface check had held-out median distances of 4.00–6.96 mm. Their 12 transformed alare and inner-canthus points still differed from the frontal marks by 13.33–22.90 mm. Two cases from an initial run allowing alignment in either yaw direction returned finite ratio intervals before landmark screening. Those intervals were too wide to interpret, and inspection exposed inconsistent poses. The final angle-constrained pilot contributes no new reference ratios and provides no method ranking. Registration quality over the cheeks and forehead did not establish reliable correspondence at the two target regions.

Stage the neutral depth and segmented archives with the same indexes as the original cohort. Extract the two oblique angles for each subject with `research/panshot_archive.py --angles -22.5 22.5`, placing the output in `research-data/pan-shot-reference-triad`. Run `python research/panshot_reference_triad.py` from the repository root. The script loads the annotated angle pairs from `research/panshot_oblique_reference_marks.json` and writes the per-view results to `research-data/pan-shot-reference-triad/reference-triad-results.json`.

### Separate nasal and inner-eye updates

I replayed the archived UVFaceFusion geometry and local estimates with each quarter correction enabled independently. Every method uses the same predictions, cameras and UV ratio multiplier. Each AST subject uses its original training fold settings. The Multiface and Pan Shot columns use the first five native Multiface identities and first seven eligible Pan Shot references, respectively, where the source component widths were already persisted.

| Method | AST-Face out-of-fold, 96 subjects | Native Multiface, 5 subjects | Pan Shot, 7 subjects |
| --- | ---: | ---: | ---: |
| Calibrated UVFaceFusion | **3.21%** | 1.47% | 22.93% |
| Nose update only | 3.44% | **1.00%** | 22.50% |
| Eye update only | 4.50% | 1.26% | 21.04% |
| Both updates | 3.90% | 1.11% | **20.60%** |

The eye-only update increased AST-Face error by 1.29 percentage points (paired 95% interval +0.77 to +1.83). On Multiface, the nose-only update reduced error by 0.47 points (−0.92 to +0.06), with a reference sensitivity range of −0.68 to +0.07 points. On Pan Shot, both updates reduced error by 2.34 points at the central Kinect estimates (−2.90 to −1.86), while the reference perturbations changed the difference from −2.98 to +4.23 points.

On the five Multiface subjects, applying both updates reduced nose-width MAE from 1.05 to 0.92 mm and eye-width MAE from 2.19 to 1.56 mm after camera-based scale alignment. Mean signed errors moved from −0.69 to −0.52 mm for nose width and from +2.19 to +1.52 mm for eye width. The underlying width estimates improved on this cohort, even though the nose-only update had the lowest ratio MAPE. Run `python research/score_regional_ablation.py` to regenerate `research-data/regional-component-ablation.json`.

#### Replication on the remaining Multiface and Pan Shot subjects

The same two corrections, fitted on AST-Face, were tested on five more Multiface subjects and 15 further Pan Shot subjects with eligible references. The scorer recovered the archived eye widths on hash-matched photos and verified that recombining the regional corrections reproduced the frozen joint ratio before scoring either correction separately.

| Method | Additional Multiface, 5 | All Multiface, 10 | Additional Pan Shot, 15 | All Pan Shot, 22 |
| --- | ---: | ---: | ---: | ---: |
| Calibrated UVFaceFusion | 14.18% | 7.82% | 21.30% | 21.82% |
| Nose update only | 14.25% | 7.63% | 20.65% | 21.24% |
| Eye update only | **13.57%** | 7.41% | 19.32% | 19.87% |
| Both updates | 13.65% | **7.38%** | **18.69%** | **19.29%** |

The initial advantage of the nose-only method did not replicate. On the full Multiface set, both updates improved on calibrated UVFaceFusion by 0.45 percentage points, with a paired 95% bootstrap interval of −1.47 to +0.59 points. For the nine subjects with successful camera-based scale registration, applying both corrections lowered apparent nose-width MAE from 0.77 to 0.73 mm and eye-width MAE from 4.49 to 3.92 mm against the camera-triangulated references. Two subjects account for much of the large apparent eye-width error, and both have broad reference intervals.

The older Multiface reporting used camera-pair variation without extra pixel offsets. Later captures also perturbed the annotation coordinates. I reran reference sensitivity with the same ±4-pixel stress test across all ten subjects and preserved their nominal values and the main test cohort. The bounds varied visible pairs and pixel offsets at each landmark independently. The possible error difference for both updates versus UVFaceFusion was −1.93 to +2.33 points, and for nose-only versus both it was −2.05 to +1.75 points. Under this uniform test the tightest reference interval spans 24% of its nominal ratio. The exploratory interval-width subsets never replace the full cohort.

On Pan Shot, the two corrections improved on calibrated UVFaceFusion at the nominal Kinect references by 2.53 points (−2.99 to −2.12). Reference perturbations expanded the range to −3.12 to +4.79 points. Face Studio's five-photo upload pipeline scored 14.25% on those same 22 references. The combined method remains preferable to nose-only as a candidate for independent validation. Its advantage on uncalibrated phone photographs requires a firmer reference.

Two additional references clarify the evaluation options. Multi-view BabyMorph used three views and reported 3.29% normalized reconstruction error and 2.62 mm RMSE in an infant cohort. Those metrics concern 3D geometry and its subject data are confidential. A separate 58-participant study compared phone-video Gaussian splatting with repeated direct anthropometry, providing a precedent for a physical measurement endpoint alongside scan agreement. Its clips and measurements are available by request. The 3D Wide Faces release includes 92 participants and three Asus Xtion cameras, with depth-derived point clouds and five landmark types. It offers a sensor robustness test, with fewer simultaneous views and reference points different from the four needed here. [BabyMorph](https://www.sciencedirect.com/science/article/pii/S0957417426005877) · [Gaussian splatting and direct anthropometry](https://pmc.ncbi.nlm.nih.gov/articles/PMC13485164/) · [3D Wide Faces](https://www.mdpi.com/1424-8220/19/5/1103)

### SHeaP on the frozen inputs

I ran the released SHeaP paper TorchScript checkpoint on all 97 AST-Face sets, all 30 Pan Shot sets and ten distinct Multiface subjects. The official NoW code uses the supplied face boxes, expands each by 80%, pads to a square, and runs inference on 224-pixel inputs. Here SCRFD supplies the face box, and the other cropping operations come from SHeaP's released NoW preprocessing. The neutral shape uses zero expression and pose, as in the NoW code. The local decoder uses the FLAME2020 template and shape basis from the released MICA checkpoint, with the same four canonical UV landmarks used in the other dense baselines. Five-view fusion is an equal average of corresponding neutral landmarks from the five independent predictions. This experiment reproduces the pretrained network and adapts the preprocessing and readout to the Face Studio ratio benchmark. [SHeaP paper](https://arxiv.org/abs/2504.12292) · [Official inference code](https://github.com/nlml/SHeaP) · [MICA FLAME2020 configuration](https://github.com/Zielon/MICA)

| Method | AST-Face renders, 96 matched | Native Multiface, 9 matched | Pan Shot, 22 matched |
| --- | ---: | ---: | ---: |
| Calibrated UVFaceFusion | **3.21%** | 7.07% | 21.82% |
| Quarter corrections with original UV scalar | 3.90% | **6.79%** | **19.29%** |
| SHeaP first view, calibrated | 3.51% | 11.62% | 26.80% |
| SHeaP five-view mean, calibrated | 3.32% | 8.89% | 23.29% |
| SHeaP five-view mean, raw | 18.05% | 24.47% | 37.32% |

The common AST comparison uses the existing 96-subject outer folds. Each SHeaP input strategy receives its own training-fold multiplicative scalar. The final AST scalars were frozen before scoring any real-photo cohorts. SHeaP returned predictions for 97/97 AST sets and 30/30 Pan Shot sets. On Multiface, SCRFD missed photo 5 for subject index 6, leaving 9/10 SHeaP sets. Native Multiface uses separate cameras to estimate reference points. Pan Shot uses the 22 eligible Kinect references.

Compared with the first view, the calibrated five-view SHeaP average reduced error by 2.73 points on Multiface (paired 95% interval −4.50 to −0.63) and 3.50 points on Pan Shot (−4.06 to −2.98). It was still 1.83 points worse than calibrated UVFaceFusion on the same nine Multiface subjects (+0.90 to +2.74) and 1.47 points worse on Pan Shot (+0.37 to +2.66). The corresponding reference perturbation ranges were +0.27 to +2.05 and −3.87 to +3.05 points. The input pooling helps the released monocular predictor, with a larger domain gap than UVFaceFusion's joint reconstruction on these real-photo sets. Face Studio's five-photo upload settings averaged 14.25% on the same 22 Pan Shot references. SHeaP was 9.04 points higher there at the central reference estimates (+6.84 to +10.65).

Median crop and inference time per five-photo set, after model loading, was 0.13 s on AST-Face, 0.14 s on Pan Shot, and 0.82 s on Multiface on the RTX 5050 Laptop GPU with CPU face detection. The five-view adaptation performs five fixed-size monocular forward passes, whereas UVFaceFusion estimates cross-view geometry. The timing excludes weight verification and startup and includes no matched end-to-end UVFaceFusion rerun.

Use SHeaP revision `33f21125a1c353e1cb534cf9776fefd9e6cce719` and the [paper release checkpoint](https://github.com/nlml/SHeaP/releases/tag/v1.0.0) as `research-data/dense-weights/sheap-paper.pt`. The runner verifies its published SHA-256 and the MICA checkpoint hash. In the existing inference environment, install `trimesh==5.2.5`, `tqdm==4.67.1`, and `scikit-image==0.26.0`. Run:

```powershell
python research/run_sheap_ratio.py
foreach ($capture in ('pan-shot', 'pan-shot-fresh', 'pan-shot-final', 'multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1', 'multiface-fresh-v2')) {
    python research/run_sheap_ratio.py --capture "research-data/$capture"
}
python research/score_sheap_ratio.py
python research/plot_sheap_ratio.py
```

The results, paired intervals and coverage are in `research-data/sheap-ratio-comparison.json`. The plot visualizes subject-bootstrap intervals with the nominal references fixed. The separate reference perturbation intervals are in the JSON.

### Selecting the eye correction by predicting an omitted view

This experiment tests whether agreement with a fifth view can select how much to change the inner-eye width. Keep UVFaceFusion geometry, camera estimates, the nasal correction, and the original calibration fixed. For each view with two visible canthi, fit the eye pair using the other views, then score the projected eye-to-eye vector in the omitted image against RTMPose. Use the vector to reduce the influence of shared translation. Test fractions of 0, 0.25, 0.50, 0.75, and 1.0 of the fitted log-width change. Select the fraction with the lowest mean robust error normalized by camera and detector uncertainty, then apply that fraction to the full five-view fit. With fewer than three valid omissions the method keeps the previous fraction. Only the target eye observations are left out of each fold. The geometry and projection cameras already used all five photos. Reprojection-based subset selection is established in multiview geometry. This experiment tests whether its eye-width signal predicts anatomical accuracy under the existing Face Studio setup. [Structure-from-Motion Revisited](https://openaccess.thecvf.com/content_cvpr_2016/papers/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.pdf#page=5)

| Method | AST-Face renders, 96 | Native Multiface, 10 | Pan Shot phones, 22 |
| --- | ---: | ---: | ---: |
| Calibrated UVFaceFusion | **3.21%** | 7.82% | 21.82% |
| Existing nasal and eye corrections | 3.90% | **7.38%** | 19.29% |
| Eye correction selected by omitted views | 12.06% | 10.59% | 14.45% |
| Fixed full eye correction | 12.41% | 9.80% | **14.43%** |

The new rule selected the full correction on 92 of 96 AST-Face cases, eight of ten Multiface subjects, and 21 of 22 Pan Shot subjects. It almost always preferred the strongest detector fit when enough views were visible. Compared with the existing method, ratio MAPE increased by 8.16 percentage points on AST-Face (paired 95% interval +7.24 to +9.02) and 3.22 on Multiface (+0.97 to +5.37). Yet the estimated physical eye width MAE on nine scale-aligned Multiface cases decreased from 3.92 to 3.17 mm. This demonstrates that lowering error on the denominator alone can worsen the ratio.

Pan Shot error fell by 4.84 points against the existing corrections (−6.44 to −2.64). The declared Kinect reference perturbations gave a wider −7.03 to +11.72 point range. The Face Studio production replay was 14.25% on the same cases, a 0.20-point advantage over view-selected fitting (paired difference for view-selected minus production −1.16 to +1.49 points). The fixed full eye correction also slightly outperformed view selection on Pan Shot at the nominal references. The image-only selection step has no demonstrated advantage there.

The 4DMaja independent scan case improved from 18.44% to 14.77% relative error. On the two Stirling sets from the same person, the change left one set at 6.94% and worsened the other from 9.03% to 15.80%. The four synthetic CaFCA cases showed three fallbacks and one increase from 39.85% to 47.63%. The scan samples are case studies. Together these results show that detector reprojection agreement is insufficient to choose correction strength for ratio accuracy across capture conditions.

Run `python research/score_eye_view_validation.py` in the same environment as the regional ablation. It writes `research-data/eye-view-validation-results.json` with predictions, fixed-strength controls, visibility support and per-view selection losses. `--summarize-only` recomputes the fixed-strength controls from the stored fits.

### Combining RTMPose and SPIGA eye observations

This ablation tests whether using two independently implemented detectors reduces inner-eye landmark bias. Both released checkpoints use the WFLW landmark convention. I kept the five images, the original five-crop median for each model, the UVFaceFusion mesh and estimated cameras, the eye-visibility test, the nasal correction, and the training-fold calibration fixed. The three alternatives use SPIGA alone, the equal mean of native-pixel positions from RTMPose and SPIGA, and the same mean with lower weights when the detectors disagree. The two mean variants use the average of their crop variances. Disagreement weighting adds one quarter of the squared detector separation to this variance separately for x and y. It does not count correlated predictions as independent measurements. All variants use the existing paired fit and the existing strength of the local eye update. [SPIGA paper and models](https://huggingface.co/aprados/spiga) · [RTMPose](https://arxiv.org/abs/2303.07399)

| Method | AST-Face renders, 96 | Native Multiface, 10 | Pan Shot phones, 22 |
| --- | ---: | ---: | ---: |
| Calibrated UVFaceFusion | **3.21%** | 7.82% | 21.82% |
| Existing corrections with RTMPose | 3.90% | 7.38% | **19.29%** |
| SPIGA eye observations | 3.84% | **7.21%** | 19.51% |
| Equal mean of both detectors | 3.87% | 7.33% | 19.39% |
| Mean with disagreement weighting | 3.86% | 7.34% | 19.39% |

The SPIGA-only change lowered Multiface ratio MAPE by 0.17 points relative to the current corrections (paired 95% interval −0.59 to +0.20), and increased Pan Shot error by 0.22 points (paired interval +0.09 to +0.36). Reference perturbations included both gain and degradation in both cohorts. For nine metric-alignable Multiface subjects, apparent eye-width MAE changed from 3.92 mm with RTMPose to about 3.89 mm with SPIGA or either fusion approach. On the independent scan cases, the SPIGA change raised the 4DMaja error from 18.44% to 18.57% and reduced the two Stirling errors from 6.94% and 9.03% to 6.38% and 8.18%. Calibrated UVFaceFusion led both Stirling sets. The two detectors returned close estimates after local fitting, and fusion brought no reliable transfer advantage.

The dated SPIGA release emits a grid-sampling dependency warning under PyTorch 2.11 and ran to completion. To reproduce, set `PYTHONPATH` to the local SPIGA package as above and run `python research/score_eye_detector_consensus.py` after `score_eye_view_validation.py`. The first script to run is the view-selection scorer, which supplies the archived RTMPose controls. The detector-consensus runner verifies both checkpoint hashes and all photo hashes, checks the previous fitted RTMPose widths, and writes `research-data/eye-detector-consensus-results.json` with per-subject values and paired intervals.

### RealDenseFace dense correspondence as a source of landmarks

The RealDenseFace ViT-S checkpoint produces coordinate, relative-depth and uncertainty maps at 512 × 512 pixels. Its 5,023-vertex FLAME topology was checked against the UV atlas used to transfer the four evaluation landmarks. This provides dense scan-supervised correspondences with a different training signal from the WFLW detectors. The experiment interpolates four landmark observations from UV predictions at their enclosing FLAME triangles and fits their positions with the existing UVFaceFusion reconstruction and camera estimates. It evaluates the correspondence and uncertainty priors as an observation source with the existing mask-derived face box and the authors' crop expansion. It does not use the depth output or the authors' end-to-end solver. That fitter additionally requires FLAME2023 and the local CUDA extension. [RealDenseFace paper](https://arxiv.org/abs/2608.09238) · [Released weights](https://huggingface.co/LinzhouLi/RealDenseFace)

For a 2D diagnostic, I projected independently triangulated eye corners into 15 input photos within 35 degrees of frontal from the first five Multiface subjects. This uses calibrated cameras for evaluation only. The five-crop RealDenseFace median and five-crop RTMPose median use the same outer perturbations, with each network's own internal crop and coordinate convention. The measurements are averaged first per subject.

| Observation source | Mean endpoint error | Endpoint error / face span | Projected eye-width error |
| --- | ---: | ---: | ---: |
| RTMPose, one crop | 12.10 px | 1.01% | 6.02% |
| RTMPose, five crops | **11.17 px** | **0.93%** | **5.86%** |
| RealDenseFace, one crop | 14.29 px | 1.20% | 7.14% |
| RealDenseFace, five crops | 14.13 px | 1.19% | 7.09% |

RealDenseFace's five-crop projected-width error was 1.24 percentage points higher than RTMPose's, with a paired subject bootstrap interval of −0.36 to +3.09 points. The average signed bias on these views was +5.69% for RealDenseFace and +4.08% for RTMPose. Run `python research/score_realdenseface_landmark_projection.py` to regenerate the per-subject 2D diagnostic.

The main experiment freezes the released UVFaceFusion reconstruction, the estimated cameras, the local width-update strengths and the original UV ratio calibration. It independently replaces eye or nasal observations in the paired fit. RealDenseFace supplies one crop per image in this comparison. The retained RTMPose eye control uses the previous five-crop ensemble.

| Method | AST-Face renders, 96 | Native Multiface, 10 | Pan Shot phones, 22 |
| --- | ---: | ---: | ---: |
| Calibrated UVFaceFusion | **3.21%** | 7.82% | 21.82% |
| Previous local nose and eye corrections | 3.90% | 7.38% | 19.29% |
| Replace eye observations with RealDenseFace | 3.48% | **7.18%** | **18.95%** |
| Replace nasal observations with RealDenseFace | 3.74% | 7.67% | 21.34% |
| Replace both with RealDenseFace | 3.51% | 7.60% | 21.04% |

Replacing only the eye observations improved on the previous local corrections by 0.42 points on AST-Face (paired 95% interval −0.58 to −0.27), 0.20 on Multiface (−0.55 to +0.18), and 0.34 on Pan Shot (−0.54 to −0.15). Reference perturbations gave differences of −0.45 to +0.24 on Multiface and −0.62 to +0.80 on Pan Shot. Face Studio's production upload geometry remained at 14.25% on the same Pan Shot cases, 4.70 points below the dense-eye variant at the nominal references. The eye-only variant increased eye-width MAE from 3.92 to 3.94 mm on the nine scale-aligned Multiface subjects, so the ratio gain did not establish a gain in measured eye width. Changing both regions improved the individual 4DMaja case from 18.44% to 17.69%, and the two Stirling sets from 6.94% and 9.03% to 4.93% and 7.01%. The three sets cover two people with independently acquired scans.

As a separate budget-matched control, each variant fitted one ratio scalar on the same AST-Face training folds and froze its full AST fit for external inference. The eye-only variant scored 3.46% out of fold, 7.39% on native Multiface, and 19.90% on Pan Shot under that control. Retaining the original UV scalar gave the lower external error for this candidate. The eye-only substitution is the stronger of these dense-prior variants for further testing on independent scans.

The runner used the RealDenseFace checkout at `7d855a29931c95cc9016f75d49cead60adbcf0a3`, the published ViT-S checkpoint, CUDA PyTorch, and `timm==1.0.32`, `roma==1.5.4`, and `huggingface-hub==0.36.0`. From the Face Studio root, run `python research/score_eye_detector_consensus.py --realdenseface` after generating the view-selection benchmark used for the frozen controls. The runner writes `research-data/realdenseface-landmark-results.json`. Run `--dense-calibration-only` to regenerate the separate-calibration analysis from existing fits.

The depth-aware follow-up aligns RealDenseFace relative depth to visible non-target UVFaceFusion mesh points. UV coordinates are transferred through Pixel3DMM triangles into the RealDenseFace atlas. The initial experiment omitted this transfer, so previously reported depth results were invalid. The corrected run uses the same subjects and photographs.

| Dataset | Landmarks only | With corrected depth | Paired 95% interval for change |
| --- | ---: | ---: | ---: |
| AST-Face, 96 | 3.48% | 3.58% | −0.01 to +0.21 pp |
| Multiface, 10 | 7.18% | 7.14% | −0.72 to +0.44 pp |
| Pan Shot, 22 | 18.95% | 18.90% | −0.22 to +0.09 pp |

The reference-perturbation ranges for the change are −0.49 to +0.13 points on Multiface and −0.37 to +0.40 on Pan Shot. On nine Multiface subjects with metric alignment, eye-width MAE changed from 3.94 to 3.78 mm, with a paired interval of −0.49 to +0.08 mm. Perturbing the reference marks gives conservative mean difference bounds of −0.23 to +0.01 mm. These comparisons do not establish an accuracy gain.

For the AST alternate references, published alar-crest errors are 6.10% and 6.11%, and alternate eye-normalization errors are 7.02% and 6.95%. Both paired intervals include zero. The independent scan cases also have reference-sensitivity ranges crossing zero.

Run python research/score_depth_alignment.py with --all for AST or --capture followed by each external capture name, then run the depth reference definition, width, width sensitivity and scan sensitivity scorers in the research directory.

### Common-subject comparison of released models

This table uses a single intersection of subjects for all listed methods within each real-photo cohort. Each dense-model ratio scalar was fit on AST-Face and frozen for the external cohorts. The app row uses its uncalibrated five-photo upload settings. The RealDenseFace rows use its observations within our UVFaceFusion-based fit. SHeaP uses five independently predicted meshes averaged at the landmarks.

| Method | Native Multiface, 8 shared | Pan Shot, 22 shared |
| --- | ---: | ---: |
| Face Studio five-photo upload settings | 12.23% | 14.25% |
| UVFaceFusion with AST-Face calibration | 7.94% | 21.82% |
| UVFaceFusion with local nose and eye corrections | 7.44% | 19.29% |
| UVFaceFusion with RealDenseFace eye observations | 7.22% | 18.95% |
| Same observations with corrected depth | **7.14%** | 18.90% |
| SHeaP five-view mean with AST-Face calibration | 9.51% | 23.29% |
| VGGTFace with AST-Face calibration | 20.12% | **12.80%** |

The VGGTFace scalar is fitted on the same AST subjects as the other external scalars. Its Pan Shot nominal error was 1.46 percentage points below the app, with paired subject-bootstrap interval −3.52 to +0.73 and reference-perturbation range −6.46 to +7.57 points. The best point estimate on Pan Shot therefore differs from the earlier comparison that listed raw VGGTFace. On the eight matched Multiface subjects, the corrected depth candidate was 5.09 points below the app (paired interval −9.35 to −0.80), with a nominal reference-perturbation range of −6.42 to −1.27. These are small, domain-specific samples with uncertain reference annotations and different capture setups.

The scored-reference coverage is ten for UVFaceFusion and both local candidates on Multiface, nine for SHeaP and VGGTFace, and eight for the app. On Pan Shot all methods cover the 22 eligible references. The intersection avoids comparing means from different people while retaining failures in the coverage counts. Run `python research/score_common_real_benchmark.py` to regenerate the matched table and paired comparisons.

On the separate scan case studies, the frozen AST-calibrated VGGTFace error was 13.70% on 4DMaja, compared with 19.63% for calibrated UVFaceFusion. VGGTFace required the previously documented relaxed bundle-adjustment recovery on that case. The 4DMaja scan-mark sensitivity range for the difference is −6.88 to +7.67 percentage points. On the two Stirling photo sets of one person, calibrated VGGTFace scored 24.02% and 19.72%, compared with 5.10% and 7.48% for calibrated UVFaceFusion. The VGG-minus-UV error ranges under the declared Stirling scan mark perturbations are +5.20 to +21.49 and +3.49 to +13.90 points. Run `python research/score_vgg_independent_scans.py` to reproduce these results.

An exploratory two-model blend chooses a geometric-mean weight on a 0.1 grid using the AST-Face training subjects, with separate multiplicative scalars fitted within each training fold. All five folds selected zero weight for VGGTFace. Refitting on all 96 development subjects also selected zero. The frozen blend is therefore identical to calibrated UVFaceFusion on the matched external cases, and has no established advantage. This experiment selected weights only on rendered data. Pan Shot's apparent VGG advantage provides a motivation to test domain transfer on fresh, independently labelled photos. Run `python research/score_uv_vgg_blend.py` to reproduce the selection.

### Held-out-camera contour test

I evaluated the existing nasal contour fit on four additional Multiface subjects. Each subject had five input photos for UVFaceFusion and three disjoint held-out cameras for reference marking. The reference ratio was triangulated from the held-out marks. UVFaceFusion registration used only the five input cameras. The AST-Face ratio scalar was frozen before this evaluation. This is a stronger test of the contour idea than the earlier one-subject pilot, although the cohort is still small and the marks are manual.

| Cohort | Subjects | Calibrated UVFaceFusion MAPE | Calibrated UVFaceFusion + contour MAPE | Paired change |
|---|---:|---:|---:|---:|
| Multiface v2 fresh holdout | 8, 9 | 2.73% | 2.21% | −0.52 pp |
| Multiface expansion | 3, 4 | 2.17% | 0.81% | −1.37 pp |
| Combined | 4 | 2.45% | 1.51% | −0.95 pp |

The combined point estimate improves by 0.95 percentage points, or 38.5% relative to the calibrated UVFaceFusion error. The paired bootstrap 95% interval for the change is −2.74 to +0.85 percentage points. Two subjects improve, one is unchanged, and one degrades. The interval crosses zero, so this result does not establish a general accuracy gain.

The contour fit changes only the nasal width. The inner-eye distance remains the original UVFaceFusion measurement. On subject 8, the calibrated error increases from 0.58% to 2.27%. On subject 9, it decreases from 4.88% to 2.15%. Subject 3 is unchanged. Subject 4 decreases from 3.08% to 0.34%. The current implementation uses generic Canny edges and a coarse one-dimensional endpoint shift, so this is an evaluation of the existing pilot mechanism rather than the proposed direction-matched method.

The held-out reference itself is uncertain. With uniform independent ±3-pixel perturbations to every mark, the 95% ratio ranges were [1.092, 1.152] for subject 8, [1.085, 1.139] for subject 9, [1.080, 1.123] for subject 3, and [1.081, 1.113] for subject 4. Leave-one-camera-out triangulation was unavailable for some subject-8 landmarks because one marked point was intentionally hidden. These ranges are large enough that the four-subject result should be treated as preliminary.

Reproduce the result with:

```text
python research/score_contour_fresh_v2.py --dataset multiface-fresh-v2
python research/score_contour_fresh_v2.py --dataset multiface-expansion
python research/score_contour_reference_sensitivity.py
```

### Direction-matched contour ablation

I also tested a proposed refinement that keeps only image edges whose Sobel gradient has a minimum alignment with the projected nasal boundary, and searches endpoint shifts at 0.25 mm increments. The five input photos, registration, AST-Face calibration and held-out references remained unchanged.

| Contour variant | Combined calibrated MAPE | Change vs calibrated UVFaceFusion | Paired bootstrap 95% interval |
|---|---:|---:|---:|
| Generic Canny contour | 1.51% | −0.95 pp | −2.74 to +0.85 pp |
| Direction-matched gradient contour | 2.72% | +0.27 pp | −1.87 to +1.97 pp |

The direction filter worsened the combined point estimate by 11.0% relative to the baseline error. It improved the expansion subject 4 and worsened subjects 8, 9 and 3. This is a negative result for that ablation. The likely failure mode is that the projected mesh edge is not the same image gradient as the anatomical alar boundary under studio lighting. The filter therefore removes useful edge support and still accepts some unrelated shading edges. The current best next method should use a learned or explicitly annotated nasal contour detector, with a robust multi-view surface fit, rather than adding more hand-tuned image-gradient thresholds.

The directional outputs are saved in `research-data/multiface-fresh-v2/contour-holdout-results-directional.json` and `research-data/multiface-expansion/contour-holdout-results-directional.json`. Reproduce with `--directional` on `research/score_contour_fresh_v2.py`.

### SPIGA five-view landmark baseline

I ran the official pretrained SPIGA WFLW model on the same five input photos. The selected WFLW points were the two lateral nose-bottom points (55, 59) and the two medial eye corners (64, 68). I triangulated those four points directly from the five calibrated input cameras. This tests whether a strong 2D landmark model can replace the UVFaceFusion mesh readout.

| Method | Fresh v2 MAPE | Expansion MAPE | Combined MAPE |
|---|---:|---:|---:|
| Direct SPIGA triangulation | 26.24% | 25.54% | 25.89% |
| SPIGA with leave-one-cohort-out scalar | 3.41% | 1.88% | 2.64% |
| Calibrated UVFaceFusion reference | 2.73% | 2.17% | 2.45% |

The direct SPIGA result is poor because small 2D landmark errors become large 3D errors when triangulated from this camera rig. A scalar learned on the other cohort reduces the error substantially, but the calibrated result remains 0.19 percentage points worse than UVFaceFusion on these four subjects. This is a fairer comparison than fitting the scalar on the same subjects being scored. It also shows that replacing the mesh with a 2D landmark detector alone does not solve the ratio problem.

The SPIGA outputs and cross-cohort calibration are in `research-data/multiface-fresh-v2/spiga-ratio-results.json`, `research-data/multiface-expansion/spiga-ratio-results.json` and `research-data/spiga-cross-cohort-calibration.json`. Reproduce with `research/run_spiga_multiview.py`, `research/score_spiga_ratio.py` and `research/score_spiga_cross_cohort.py`. SPIGA uses its official WFLW checkpoint. The WFLW anatomical indices were checked against the published 98-point order.

### SPIGA observations on the UVFaceFusion mesh

I tested a hybrid correction that keeps the UVFaceFusion mesh and optimizes each endpoint to match SPIGA's 2D observations across the five cameras. An unconstrained 3D correction increased the combined calibrated MAPE to 18.24%. Restricting each pair to its existing width axis reduced the damage, but still increased the combined MAPE to 14.46%. The four-subject calibrated UVFaceFusion baseline remains 2.45%.

This rules out the current SPIGA observation model as a useful correction signal for these images. Its semantic points are not sufficiently aligned with the alare and endocanthion definitions used by the 3D reference. The evaluator retains both failed variants so future work does not accidentally reuse them as improvements. Run `research/score_spiga_surface_refinement.py` to reproduce the mesh and width-axis variants.

### Reliability-gated nasal contour

The contour pilot exposed an input-quality signal. Subject 8 had only 24 supported nasal contour observations and its contour correction worsened the calibrated error. The other three subjects had 42, 61 and 62 supported observations. I tested a fixed gate that requires at least 40 observations, equivalent to 20 supported samples per nasal side. When the gate fails, the method keeps the calibrated UVFaceFusion ratio.

| Method | Combined calibrated MAPE | Change vs UVFaceFusion |
|---|---:|---:|
| Calibrated UVFaceFusion | 2.45% | reference |
| Always apply generic contour | 1.51% | −0.95 pp |
| Apply contour only with ≥40 support points | **1.08%** | **−1.37 pp** |

The gate rejects the contour correction for subject 8 and accepts it for subjects 9, 3 and 4. Its paired bootstrap interval for the change is −2.74 to 0.00 points. The point estimate is encouraging, but the interval reaches zero and the cohort has four subjects. This is a reliability result, not a completed accuracy claim. The gate was fixed before scoring the opposite cohort in the leave-one-cohort-out checks. Run `research/score_reliable_contour_gate.py` to reproduce it.

As a sensitivity check, thresholds from 30 through 40 produce the same 1.08% result. A threshold of 20 gives 1.51%, while thresholds of 50–60 give 1.77%. This reduces concern that the result depends on one exact threshold, although it does not replace a larger external cohort.

### Pan Shot contour transfer test

I transferred the same contour implementation and the frozen 40-point gate to the Pan Shot final capture. This cohort contains 14 five-photo subjects, but five are excluded by the Kinect reference protocol because glasses obscure the medial eye corners, leaving nine eligible subjects. Unlike the Multiface holdout, Pan Shot has one frontal Kinect depth reference rather than disjoint calibrated reference cameras. It is therefore an independent real-photo transfer test, not a replacement for held-out-camera validation.

The contour optimizer found no nonzero nasal shift on any of the nine eligible subjects. Consequently, both the always-apply contour and the 40-point gate were identical to calibrated UVFaceFusion: 22.79% MAPE. The corresponding uncalibrated UVFaceFusion MAPE is 27.91%. This is a negative transfer result. The support counts were high, so the failure is not explained by the gate rejecting the cases. The likely issue is that Pan Shot's estimated camera geometry and Kinect-style lighting do not produce an image contour that the current Canny objective can safely interpret. The result argues against presenting the current hand-tuned contour as a general solution.

Reproduce with:

```text
python research/score_panshot_benchmark.py --capture pan-shot-final
python research/score_contour_panshot.py
```

### Quality-conditioned calibration experiment

I tested a more model-based correction that predicts the multiplicative ratio correction from the raw UVFaceFusion ratio and the five-view camera residual statistics: mean, spread, maximum and minimum reprojection residual. The ridge model was trained only on AST-Face. Its regularization value was selected by the existing five AST folds, then the final model was frozen before external scoring. No Multiface or Pan Shot labels were used for fitting or tuning.

| Cohort | Raw UVFaceFusion | Fixed AST scalar | Quality-conditioned model |
|---|---:|---:|---:|
| AST-Face, 96 subjects | 6.57% | 3.16% | 3.03% |
| Multiface holdout + expansion, 5 subjects | — | **1.47%** | 1.95% |
| Pan Shot final, 9 subjects | 27.91% | **22.79%** | 26.00% |

The learned quality model slightly improves the AST development error, but it is worse than the fixed scalar on both independent cohorts. This is a negative result for using camera residuals as a universal correction signal. The residuals measure registration consistency, not the domain-dependent anatomical bias in the nasal and eye endpoints. The implementation and frozen outputs are in `research/score_quality_conditioned_calibration.py` and `research-data/quality-conditioned-calibration.json`.

### Robust multi-view RTMPose endpoint fitting

I tested a direct landmark alternative that explicitly targets cross-view drift. RTMPose WFLW predicts the same four anatomical points in every photo. The baseline triangulates each point with DLT. The robust fit initializes with DLT, then minimizes all five reprojection errors with a soft-L1 loss, reducing the influence of a view whose landmark has drifted. The AST-Face scalar is fitted only on AST-Face and then frozen for external evaluation.

| Method | AST-Face MAPE | Multiface fresh-v2 | Multiface expansion | Combined external |
|---|---:|---:|---:|---:|
| Direct RTMPose triangulation | 16.37% raw | 18.18% raw | 19.22% raw | — |
| Robust RTMPose triangulation | 16.09% raw | 4.22% calibrated | 0.47% calibrated | **2.34%** |
| Calibrated UVFaceFusion | — | 2.73% | 2.17% | 2.45% |

The robust fit improves the combined four-subject point estimate by 0.11 percentage points, but the result is mixed: it is worse on fresh-v2 and substantially better on expansion. Leave-one-cohort-out calibration gives 2.42% combined, so the small gain with the AST scalar is sensitive to calibration choice. This is evidence that robust cross-view fitting is a viable research direction, not evidence of a finished improvement. The next validation should add more independently marked subjects before claiming superiority.

Reproduce with `research/score_rtmpose_robust_multiview.py`; the full per-subject output is `research-data/rtmpose-robust-multiview.json`.

I also ran the same frozen robust fit on the independent Pan Shot final cohort. The nine eligible subjects use UV correspondence cameras estimated from the five phone images, since Pan Shot does not expose the same calibrated camera rig as Multiface.

| Pan Shot method | MAPE |
|---|---:|
| Direct RTMPose, AST-calibrated | 24.26% |
| Robust RTMPose, AST-calibrated | 24.56% |
| Calibrated UVFaceFusion | **22.79%** |

Robust fitting therefore slightly worsens Pan Shot by 0.30 percentage points. The method should be described as a cross-view drift correction hypothesis with mixed evidence, not as a generally superior replacement. Reproduce with `research/score_rtmpose_robust_panshot.py`; output is `research-data/pan-shot-final/rtmpose-robust-results.json`.

### Uncertainty-weighted RTMPose ablation

As a follow-up, I used the RTMPose SimCC distribution spread as a per-view uncertainty and weighted each reprojection residual by its inverse spread. This did not improve the held-out Multiface data. With an AST-Face-fitted scalar, MAPE was 4.97% on fresh-v2 and 4.24% on expansion, or 4.60% combined, compared with 2.34% for the unweighted robust fit. Pan Shot was 23.88%, still worse than calibrated UVFaceFusion at 22.79%.

This negative ablation shows that detector confidence is not calibrated across views or capture domains. The robust loss is more useful than the raw SimCC spread, but neither is a complete solution to landmark drift.

### Robust-loss scale ablation

I also selected the soft-L1 reprojection loss scale on AST-Face folds. Candidate scales were 0.5, 1, 2, 4 and 8. AST cross-validation selected scale 8 with 3.71% MAPE, compared with 3.91% for the original scale 2. When frozen and evaluated externally, scale 8 produced 5.07% on Multiface fresh-v2 and 5.96% on expansion. The original scale 2 produced 4.22% and 0.47% respectively. This is a negative transfer result: tuning the robust threshold on rendered AST images does not generalize to real-camera images.

Reproduce with `research/score_rtmpose_loss_ablation.py`; output is `research-data/rtmpose-loss-ablation.json`.

### Three-view RANSAC triangulation ablation

I tested a harder outlier rejection strategy that fits every three-view subset for each landmark, scores each candidate against all five photos, and keeps the candidate with the lowest median reprojection error. With the frozen AST scalar, it scored 8.00% on fresh-v2 and 6.89% on expansion, substantially worse than the soft-L1 fit. The low reprojection residual does not guarantee that the selected 3D point has the correct anatomical meaning. Reproduce with `research/score_rtmpose_ransac_external.py`; output is `research-data/rtmpose-ransac-external.json`.

### Leave-one-view-out RTMPose ensemble

I tested a deterministic view-robust ensemble. Each of the five photos is omitted in turn, a robust four-view 3D fit is made, and the final ratio is the median of those five leave-one-view-out ratios. It lowers AST-Face development error to 3.47% after calibration, but external MAPE is 3.99% on Multiface and 23.90% on Pan Shot. It therefore does not improve over the all-view robust fit or calibrated UVFaceFusion. This is another negative result for view trimming without a learned view reliability model.

### AST-selected UVFaceFusion + RTMPose geometric blend

I tested whether UVFaceFusion and robust RTMPose make complementary errors. A geometric blend was selected on AST-Face only using the existing five-fold cross-validation. The selected weight is 0.65 UVFaceFusion and 0.35 robust RTMPose, with each method calibrated on AST-Face before blending.

| Cohort | Calibrated UVFaceFusion | Calibrated robust RTMPose | AST-selected blend |
|---|---:|---:|---:|
| AST-Face, 96 subjects | 3.16% | 3.76% | **2.86%** |
| Multiface fresh-v2, 2 subjects | 2.73% | 4.22% | 3.25% |
| Multiface expansion, 2 subjects | 2.17% | 0.51% | 1.60% |
| Multiface combined, 4 subjects | 2.45% | 2.36% | **2.42%** |
| Pan Shot final, 9 subjects | **22.79%** | 24.59% | 23.44% |

The blend slightly improves the four-subject Multiface point estimate by 0.03 percentage points, but it is worse on Pan Shot. This supports a conditional ensemble hypothesis, not a general accuracy claim. The weight was not tuned on either external cohort. Reproduce with `research/score_uv_rtmpose_blend.py`; output is `research-data/uv-rtmpose-blend.json`.

### Consolidated executed benchmark

The current frozen comparison is generated by `research/build_experiment_summary.py` and saved as `research-data/experiment-summary.json`.

| Method | Multiface holdout, 4 subjects | Pan Shot final, 9 subjects |
|---|---:|---:|
| Original Face Studio | — | **16.34%** |
| Calibrated UVFaceFusion | 2.45% | 22.79% |
| Reliability-gated nasal contour | **1.08%** | 22.79% |
| Robust RTMPose, AST scalar | 2.34% | 24.56% |
| UVFaceFusion + RTMPose blend | 2.42% | 23.44% |
| SPIGA, leave-one-cohort-out scalar | 2.64% | — |

The Multiface numbers are preliminary because they contain only four held-out subjects and manual reference marks. Pan Shot uses a different, noisier Kinect reference protocol. This table is a reproducibility summary, not a claim that one method is universally best.

### Literature implication and next build target

The executed ablations consistently fail when the correction depends only on reprojection residuals, detector confidence or hand-selected views. Recent 3D-aware landmark work takes a different route: FaceLift trains with multi-frame samples and 3D pseudo-labels so that the landmark representation itself becomes cross-view consistent, rather than correcting a finished ratio afterward. The next research implementation should therefore be a small multi-view landmark-correction head trained on AST-Face renders, with the UVFaceFusion mesh as the geometric prior and RTMPose observations as image evidence. Its output should be four corrected 3D endpoints, trained against the AST registered landmark coordinates or ratio labels, then frozen for Multiface and Pan Shot. This is materially different from the tested scalar calibration and robust fitting because the learned function can model pose-dependent, landmark-specific drift.

The current experiments establish the baseline and failure envelope needed for that build: generic contour correction transfers poorly, camera-quality calibration transfers poorly, robust RTMPose is capture-dependent, and fixed blending does not generalize. The learned endpoint-correction head has now been scored, but remains an experimental prototype: its AST held-out result is strong while transfer is mixed, and no production claim is made.

### First learned multi-view correction head

I implemented and ran the first learned prototype. For each subject, the model receives the raw UVFaceFusion ratio plus 40 landmark-specific residual features: the 2D RTMPose-minus-projected-UVFaceFusion displacement for four landmarks across five photos. A ridge head predicts the log multiplicative correction. The regularization value is selected only by AST-Face folds, then the model is frozen for external scoring.

| Cohort | Raw UVFaceFusion | Learned residual head |
|---|---:|---:|
| AST-Face, 97 subjects | 6.57% | **3.26% held-out** |
| Multiface fresh-v2, 2 subjects | 8.64% | 3.38% |
| Multiface expansion, 2 subjects | 8.66% | 9.48% |
| Pan Shot final, 9 subjects | 27.91% | 22.86% |

The head learns useful structure on AST-Face and improves the uncalibrated ratio on fresh-v2, but it does not beat calibrated UVFaceFusion on any independent cohort: the frozen UVFaceFusion baselines are 2.73%, 2.17% and 22.79% respectively. The earlier 2.19% value was an all-subject refit diagnostic; the subject-held-out value is 3.26%. This is a negative transfer result, but it validates the proposed architecture and exposes the remaining issue: the learned residual representation is still domain-specific. The model must be trained with real-photo variation or stronger 3D pseudo-label supervision before it can be a research contribution.

Reproduce with `research/score_learned_multiview_correction.py`; output is `research-data/learned-multiview-correction.json`.

### Real-photo adaptation test

To isolate domain shift, I trained the same residual head on three Multiface subjects and evaluated the fourth, repeating this leave-one-subject-out procedure across all four held-out subjects. The adapted head reduced raw MAPE from 8.65% to 3.12%. It still did not beat the frozen calibrated UVFaceFusion reference at 2.45%, and the experiment has only four subjects, so it is not a performance claim. It does show that a small amount of real-photo supervision changes the transfer behavior much more than AST-only fitting.

Reproduce with `research/score_real_adapted_correction.py`; output is `research-data/real-adapted-correction.json`.

The same adapted head was then trained on all four Multiface subjects and frozen before transfer to Pan Shot. It achieved **22.35% MAPE** on nine Pan Shot subjects versus **22.79%** for calibrated UVFaceFusion, a paired change of −0.44 percentage points with a subject-bootstrap 95% interval of −0.59 to −0.28 points. This is the first measured improvement over the calibrated UVFaceFusion baseline on an independent cohort, but the interval ignores Pan Shot's very wide Kinect reference uncertainty and the training set has only four real subjects. It should be treated as a promising domain-adaptation result that requires a larger real-photo training cohort.

I expanded the training set as a size sweep. Training on five real Multiface subjects (three holdout plus two expansion) gave 22.84% on Pan Shot. Adding the two fresh-v2 subjects, for seven real subjects total, gave 22.44%. The four-subject model remains the best point estimate at 22.35%, so the gain is not monotonic with training-set size. This reinforces that the current head is sensitive to cohort composition and is not ready for a general accuracy claim.

Reproduce the sweep with `research/score_real_training_size.py`; output is `research-data/real-training-size-sweep.json`.

I propagated the published Pan Shot ratio intervals through the adapted and calibrated UVFaceFusion errors. Under uniform sampling inside each subject's interval, the adapted head averaged 38.76% MAPE versus 38.92% for UVFaceFusion, a mean difference of −0.16 points. The paired 95% interval was −0.38 to +0.16 points, crossing zero. Thus the apparent −0.44-point gain at the nominal marks is not robust to the reference uncertainty. Reproduce with `research/score_real_adapted_reference_sensitivity.py`; output is `research-data/real-adapted-reference-sensitivity.json`.

### Leakage-safe mixed-domain training

I expanded the mixed-domain experiment with the available `multiface-fresh-v1` annotation cohort, reconstructing its reference ratios from the three marked annotation cameras. The shared UV camera solver rejected captures without enough valid correspondences; nine real subjects remained after this predeclared validity check. The real-data weight was selected only by leave-one-real-cohort-out validation across the four real cohorts (holdout, expansion, fresh-v1 and fresh-v2). The selected weight was **0.25** real samples per AST sample. After freezing that model, Pan Shot MAPE was **20.02%**, compared with **22.79%** for calibrated UVFaceFusion, an improvement of **2.77 percentage points** (12.2% relative reduction in MAPE) at the nominal marks.

The Pan Shot reference-interval sensitivity was rerun for the expanded model. The mean adapted-minus-UV difference was −0.88 points, but the 95% interval was **−2.24 to +1.04 points**. Thus the nominal gain is encouraging but remains inconclusive under the available Kinect reference uncertainty. The result is a stronger, leakage-safe candidate than the earlier seven-subject run, not a confirmed superiority claim. Reproduce with `research/score_mixed_domain_correction.py` and `research/score_mixed_domain_reference_sensitivity.py`; outputs are `research-data/mixed-domain-correction.json` and `research-data/mixed-domain-reference-sensitivity.json`.

A paired subject bootstrap using the nine central Pan Shot references gives a nominal difference of **−2.77 points**, with a 95% subject-resampling interval of **−3.46 to −2.14 points**. This confirms that the nominal improvement is consistent across the nine subjects; it does not override the wider reference-interval analysis, which is the more conservative test because it models uncertainty in the Kinect ratios themselves. Reproduce with `research/score_mixed_domain_pan_bootstrap.py`; output is `research-data/mixed-domain-pan-bootstrap.json`.

As an additional transfer check, I applied the **expanded** frozen mixed-domain head (nine real training subjects, selected weight 0.25) to the two-subject Stirling Public cohort. It scored **5.15% MAPE**, versus **1.11%** for raw UVFaceFusion and **6.29%** for the AST-calibrated UVFaceFusion comparison. It improves the calibrated baseline by 1.14 points, but degrades the raw mesh ratio by 4.04 points. With only two subjects and a different scan protocol, this confirms that the learned correction remains domain-dependent and must not replace the raw reconstruction universally. Reproduce with `research/score_mixed_domain_stirling_expanded.py`; output is `research-data/mixed-domain-stirling-expanded.json`.

I also tested a simple safety gate that applies the correction only when the predicted log-ratio adjustment is below a threshold. The threshold was selected by the same four-cohort leave-one-cohort-out validation; it selected 0.20, and it changed neither Pan Shot (20.02%) nor Stirling (5.15%). This negative result rules out magnitude-only gating as the next improvement: the model needs a better view-consistency or geometry-aware uncertainty signal, not just a cutoff on correction size. Reproduce with `research/score_mixed_domain_gate.py`; output is `research-data/mixed-domain-gate.json`.

### Explicit cross-view consistency features

I augmented the residual head with per-view residual means, deviations from the five-view mean, landmark-wise norm statistics and cross-view dispersion terms. With the original ridge strength (10), this reduced Pan Shot MAPE to **16.44%**, an improvement over the mixed-domain head (20.02%) but still slightly worse than the current Face Studio baseline (16.34%); Stirling was **7.03%**, worse than both UV baselines. A regularization sweep selected a much stronger ridge penalty (1000) by leave-one-cohort-out validation, but that model transferred poorly: Pan Shot **21.25%** and Stirling **7.56%**. This is a negative result for the current consistency feature design and shows that the cohort CV ranking is unstable with only nine real training subjects. Reproduce with `research/score_consistency_head.py`; output is `research-data/consistency-head.json`.

As a lower-dimensional follow-up, I removed the individual 40 residual coordinates and retained only the raw ratio plus cross-view summary statistics. Leave-one-cohort-out selected a real-data weight of 0.0625. This version scored **17.77%** on Pan Shot and **3.28%** on Stirling. It is more stable than the full consistency feature model on Stirling, but still does not beat the 16.34% Face Studio Pan Shot baseline. Reproduce with `research/score_consistency_summary.py`; output is `research-data/consistency-summary.json`.

Finally, I tested a leakage-safe ratio-space blend between the original Face Studio readout and the mixed-domain UV correction. The blend weight was selected on the three real cohorts where both predictions are available (heldout, expansion and fresh-v2), and was **0.70** for the learned prediction. On Pan Shot, the original readout scored **16.34%**, the learned correction **20.02%**, and the blend **18.68%**. The blend therefore does not recover the original baseline's performance and is rejected. Reproduce with `research/score_original_learned_blend.py`; output is `research-data/original-learned-blend.json`.

The earlier local-UV blend result (16.04%) is superseded by a method-consistency audit. Its weight was selected using `Local UV anchors` on the external training rows but evaluated using the different Pan Shot method `Local UV nose and spread-camera eyes`. Reconstructing the latter method on the available Multiface rows and using it unchanged on Pan Shot gives **16.48%**, versus **16.34%** for the original Face Studio readout (+0.14 points). The corrected interval-sampled difference is +0.16 points with a 95% interval of −2.89 to +3.11. The 16.04% number must not be used as an improvement claim. Reproduce with `research/score_fair_local_blend.py`; output is `research-data/fair-local-blend.json`. The direct local-anchor results remain separately poor on Pan Shot.

The local-UV blend is therefore domain-dependent and cannot yet be promoted as a universal replacement.

### Subject-level cross-validation for mixed-domain correction

The earlier mixed-domain head selected its real-photo weight by leaving out one entire cohort at a time. I reran that selection with a stricter leave-one-real-subject-out protocol across the nine valid Multiface subjects. Each held-out subject was excluded from fitting and weight selection; Pan Shot remained untouched until final scoring.

Subject-level CV selected a real-data weight of **0.0625**, rather than the cohort-level value 0.25. The selected model had 8.41% mean MAPE across the nine held-out real subjects in CV, compared with 8.76% for weight 0.25 and 11.99% for AST-only fitting. After refitting on all nine real subjects, Pan Shot MAPE was **20.33%**, versus **22.79%** for calibrated UVFaceFusion and **16.34%** for the original Face Studio readout. The paired subject-bootstrap interval for the adapted-minus-calibrated change was **−3.06 to −1.89 percentage points**. This confirms that the nominal gain over calibrated UVFaceFusion is not an artifact of cohort-level weight choice, but it still does not beat the original Face Studio baseline and remains subject to the wider Kinect reference-interval uncertainty.

The per-subject output is `research-data/mixed-domain-subject-cv.json`; reproduce with `research/score_mixed_domain_subject_cv.py`. This strengthens the adaptation evidence without justifying replacement of the production readout.

### Multi-task width head audit

I also implemented the proposed endpoint-level variant as a two-output head. It predicts separate log corrections for normalized nasal width and normalized inner-eye distance, then forms the ratio from the corrected components. The real-photo weight was selected with the same subject-level CV and the model used the same residual features.

The result was **20.33% Pan Shot MAPE**, exactly matching the single-output mixed-domain head. This is expected for the current linear formulation: after taking the difference between the two predicted log corrections, only the ratio correction remains identifiable. The two-output head therefore adds no information under a ratio-only loss. It is not a new contribution yet. A genuinely new endpoint method must add independent supervision or geometry, such as scan-level endpoint coordinates, cross-view reprojection loss, or component-wise physical-width evaluation with a fixed metric scale.

Reproduce with `research/score_multitask_component_adaptation.py`; output is `research-data/multitask-component-adaptation.json`.

### Learned 3D endpoint-offset head

I then implemented a genuinely different model. For each real Multiface training subject, the released camera rig and independently marked reference points define four 3D endpoint targets. I registered the UVFaceFusion mesh to that rig, mapped the reference endpoints back into the mesh coordinate system, and trained a ridge head to predict four landmark-specific 3D offsets from the same five-view RTMPose residual features. The correction acts on the four points before the ratio is computed. Pan Shot labels were not used in training, regularization selection or model selection.

Leave-one-real-subject-out CV over nine Multiface subjects selected ridge regularization **0.01**. The frozen head scored **18.97% MAPE** on the nine-subject Pan Shot cohort, versus **22.79%** for calibrated UVFaceFusion and **16.34%** for the original Face Studio readout. The nominal gain over calibrated UVFaceFusion is 3.82 percentage points, but the gain over the original is a 2.64-point degradation. Uniform sampling inside the declared Pan Shot reference intervals gave an endpoint-minus-calibrated-UV mean difference of −1.29 points with a 95% interval of **−3.60 to +1.98**, and endpoint-minus-original of +0.99 points with an interval of **−1.97 to +2.92**. Therefore this is a real endpoint-level research prototype, not a validated accuracy improvement yet.

Reproduce with `research/score_endpoint_offset_head.py`; output is `research-data/endpoint-offset-head.json`. The next required test is a larger independently scanned cohort, because the current nine Pan Shot references are too uncertain to establish a winner.

### Out-of-fold endpoint / Face Studio blend

I tested whether the endpoint head contributes complementary information to the original Face Studio ratio. The blend weight was selected on out-of-fold predictions for the eight Multiface subjects with a valid original Face Studio replay, then frozen before Pan Shot scoring. The selected weight was **1.0**, so the real-photo validation preferred the endpoint head alone. On Pan Shot the resulting prediction scored **18.62%**, versus **16.34%** for the original readout and **22.79%** for calibrated UVFaceFusion. The nominal degradation from the original was 2.28 points. Reference-interval sampling gave a mean blend-minus-original change of +0.85 points with a 95% interval of **−1.91 to +2.69**, so the transfer result is uncertain but does not support deploying the blend.

Reproduce with `research/score_endpoint_original_blend.py`; output is `research-data/endpoint-original-blend.json`.

### Face-span normalization ablation

The endpoint head's residuals were initially normalized by image size. I reran the identical model with each residual divided by the reconstructed face-mask span instead. This reduced Pan Shot MAPE from 18.97% to **17.64%**, while calibrated UVFaceFusion remained 22.79% and original Face Studio remained 16.34%. The change is therefore +1.30 points relative to the app and −5.15 points relative to calibrated UVFaceFusion.

The gain is not statistically established under the available reference marks. Interval sampling gave endpoint-minus-original mean +0.28 points with a 95% interval of **−3.93 to +5.30**, and endpoint-minus-calibrated-UV mean −2.00 points with an interval of **−8.30 to +6.81**. This is a useful feature-design improvement for the research prototype, not a production recommendation. Reproduce with `research/score_endpoint_face_normalized.py`; output is `research-data/endpoint-face-normalized.json`.

An out-of-fold blend using the face-span features again selected endpoint weight **1.0**. With the eight Multiface subjects that have an original replay, the frozen transfer score was **17.95%** on Pan Shot, versus 16.34% for original Face Studio. The interval-sampled blend-minus-original mean was +0.36 points with a 95% interval of **−3.78 to +5.15**. The blend does not recover the original baseline. Reproduce with `research/score_face_normalized_original_blend.py`; output is `research-data/endpoint-face-normalized-original-blend.json`.

As a separate-domain check, I applied the frozen face-span endpoint head to the independent 4DMaja real-photo case. It scored **21.19%** error, versus **19.15%** for original Face Studio and **19.63%** for calibrated UVFaceFusion. The scan annotation interval is wide (ratio 1.044–1.743), and this is one identity, but the direction is another negative transfer result. Reproduce with `research/score_endpoint_4dmaja_transfer.py`; output is `research-data/endpoint-4dmaja-transfer.json`.

I also tested a frozen reliability gate using endpoint-offset norm, maximum coordinate offset and residual RMS. The gate threshold came from out-of-fold Multiface predictions. It selected endpoint correction for all nine Pan Shot cases and therefore returned **17.95%**, identical to the ungated face-span model trained on the same eight replayable Multiface subjects. Reliability signals did not identify a safe subset. Reproduce with `research/score_endpoint_reliability_gate.py`; output is `research-data/endpoint-reliability-gate.json`.

The Pan Shot evaluator also exports the direct local-anchor readouts. They perform poorly on this cohort: **Local UV anchors + AST-Face calibration = 28.97% MAPE** and **Local UV anchors with mesh prior + AST-Face calibration = 26.68%**, compared with **22.79%** for calibrated UVFaceFusion and **16.34%** for the original Face Studio readout. The separately reconstructed local-nose + spread-eye method is **16.48%** and is also not an improvement. The local-anchor method that helps some Multiface cohorts is not transferable to Pan Shot as a standalone replacement.

I also tested a disagreement gate: select local anchors only when their calibrated ratio is within a log-ratio threshold of the original readout. Leave-one-cohort-out selection favored a very strict threshold (0.01), which selected the original readout for every Pan Shot subject and left its MAPE unchanged at 16.34%. Relaxing the threshold to 0.20 or higher admitted the bad local-anchor estimates and increased Pan Shot error above 27%. This conditional variant is rejected.

### Existing Face Studio reconstruction settings

Before adding another learned correction, I compared the two existing five-view reconstruction settings from the frozen production replay. On the same nine eligible Pan Shot subjects, the photo settings scored **15.35% MAPE**, versus **16.06%** for scan settings and **15.76%** for the single-upload setting. The current `ratio-results.json` original readout is 16.34% because it comes from the separate exact replay path; the production settings file uses the same frozen photo hashes but a different reconstruction configuration. The photo-settings result is therefore a practical baseline candidate, not a new model. Its interval-sampled difference versus the current original was −0.24 points, with a 95% interval of −0.88 to +0.73, so the gain remains inconclusive. Reproduce with `research/score_pan_production_settings.py`; output is `research-data/pan-production-settings.json`.

I also attempted a component-supervised head that predicts separate normalized nose-width and inner-eye-width corrections before forming the ratio. It achieved **3.26% AST-Face held-out MAPE**, but transferred to **22.87% Pan Shot MAPE**, slightly worse than calibrated UVFaceFusion (**22.79%**) and far worse than the original Face Studio baseline. Component-wise supervision does not solve the domain shift. Reproduce with `research/score_component_head.py`; output is `research-data/component-head.json`.

### Permutation-invariant endpoint head

The ordered five-view endpoint head assumes that view index 0 has the same meaning across capture setups. That is not guaranteed when phone sweeps start at different yaw angles. I therefore replaced the ordered residual coordinates with permutation-invariant statistics for each landmark: mean, median, standard deviation, minimum and maximum of the normalized x/y residuals, plus mean, median and standard deviation of residual magnitude. The target remains the same landmark-specific 3D endpoint offset, trained on the nine independent real Multiface subjects; Pan Shot labels remain held out.

Leave-one-real-subject-out CV selected ridge **lambda 100**. The frozen head scored **15.6928% nominal MAPE** on the nine-subject Pan Shot final cohort, versus **16.3379%** for the exact original Face Studio replay and **22.7893%** for calibrated UVFaceFusion: a nominal **−0.6451 percentage-point** change versus the original and **−7.0965 points** versus calibrated UVFaceFusion. The improvement is not yet statistically established: uniform sampling within the declared Kinect ratio intervals gave a mean endpoint-minus-original change of **−0.2131 points**, with a 95% interval of **−2.2652 to +2.5259**. The interval still crosses zero.

As a separate-domain transfer check, the frozen head scored **14.7830%** on the independent 4DMaja case, versus **19.1544%** for original Face Studio and **19.6344%** for calibrated UVFaceFusion. This is encouraging but only one identity with a wide reference interval (1.044–1.743), so it cannot establish generalization. The method is a stronger research candidate than the ordered endpoint head because it removes a known capture-order assumption, but it still needs a larger independently scanned real-photo cohort and metric endpoint annotations before it can replace the production readout.

Reproduce with `research/score_endpoint_set_invariant.py` and `research/score_endpoint_set_invariant_4dmaja_transfer.py`; outputs are `research-data/endpoint-set-invariant.json` and `research-data/endpoint-set-invariant-4dmaja-transfer.json`.

I then froze the same head and evaluated the additional available cohorts without any retuning. On the two Stirling subjects it scored **20.08%**, versus **6.29%** for calibrated UVFaceFusion (the original Face Studio readout was available for only one subject and scored 14.07%). On the four scorable CaFCA synthetic subjects it scored **55.23%**, versus **35.79%** for calibrated UVFaceFusion and **50.08%** on the two subjects with an original Face Studio readout. These are clear negative transfers. CaFCA's references are VHAP-fitted FLAME pseudo-references rather than physical scans, so they are a domain stress test, not a replacement for the real-photo benchmark. The broader evidence now says the set-invariant representation is promising on Pan Shot and 4DMaja but not a universally safe correction; it must remain an experimental branch until a larger real-photo scan cohort is tested.

Reproduce the cross-cohort transfer with `research/score_endpoint_set_invariant_external.py`; output is `research-data/endpoint-set-invariant-external.json`.

### Leakage-safe endpoint/UV blend

Because the endpoint head failed on Stirling and CaFCA, I tested a conservative mixture instead of silently deploying it. The endpoint weight was selected on leave-one-real-subject-out Multiface validation only; the selected weight was **0.35**, with the remaining 0.65 assigned to calibrated UVFaceFusion. On Pan Shot the blend scored **19.58%**, worse than the endpoint head alone (15.69%) and the exact original Face Studio replay (16.34%). It did reduce the endpoint head's external failures: 4DMaja **17.94%**, Stirling **11.11%**, and CaFCA **42.59%**, but calibrated UVFaceFusion remained better on Stirling (6.29%) and CaFCA (35.79%). This is another negative result for a fixed blend; the problem is domain identification, not simply reducing the correction magnitude.

Reproduce with `research/score_endpoint_set_invariant_blend.py`; output is `research-data/endpoint-set-invariant-blend.json`.

### Feature-domain gate

I also tested whether a standardized distance from the nine-subject Multiface feature distribution could identify when the endpoint head should be disabled. The threshold was selected by leave-one-subject-out validation and froze at **1.103**. It preserved calibrated UVFaceFusion on both Stirling (**6.29%**) and CaFCA (**35.79%**), but it also disabled the endpoint head for most Pan Shot subjects, raising Pan Shot to **21.36%**. This is a negative result: the current residual-statistics feature space does not separate “safe” Pan Shot cases from harmful cross-domain cases. Reproduce with `research/score_endpoint_set_invariant_domain_gate.py`; output is `research-data/endpoint-set-invariant-domain-gate.json`.

### Adding the Multiface pilot to training

The local Multiface pilot has five calibrated views and a four-point reference lifted from one approximate image-space marking pass. I added it as a tenth training subject, performed the same subject-level CV and froze the selected ridge value (**0.01**). The nominal Pan Shot score fell to **13.69%**, versus **16.34%** for original Face Studio and **15.69%** for the nine-subject set-invariant head. However, the reference-interval endpoint-minus-original mean was **−0.95 points** with a 95% interval of **−5.52 to +5.45**, and transfer degraded badly: Stirling **18.71%** and CaFCA **67.95%**. 4DMaja was **19.48%**, no better than calibrated UVFaceFusion. Because the pilot labels are explicitly approximate and the cross-cohort transfer worsened, this is not evidence of a validated improvement; it is a sensitivity result showing that adding one weakly annotated subject can move the Pan Shot point estimate substantially.

Reproduce with `research/score_endpoint_set_invariant_plus_pilot.py`; output is `research-data/endpoint-set-invariant-plus-pilot.json`.

### Camera-yaw ordered endpoint head

As a representation ablation, I sorted the five residual observations by the estimated camera yaw before fitting the endpoint head. This preserves left/right pose information while removing arbitrary file-order dependence. With the same nine real Multiface training subjects and subject-level CV, the frozen head scored **14.742%** on Pan Shot, nominally 1.596 points below original Face Studio. The interval-sampled difference was **−0.368 points**, with a 95% interval of **−5.189 to +4.556**. Transfer was mixed: 4DMaja **10.35%**, Stirling **14.81%**, and CaFCA **65.16%**. Thus yaw ordering is a useful feature ablation and improves the one-subject 4DMaja point estimate, but it does not solve domain transfer or establish a significant Pan Shot gain.

Reproduce with `research/score_endpoint_yaw_ordered.py` and `research/score_endpoint_yaw_ordered_external.py`; outputs are `research-data/endpoint-yaw-ordered.json` and `research-data/endpoint-yaw-ordered-external.json`.

#### Pixel-Face nose-centered ARMSE-style check

I added a second, paper-inspired scan metric to check whether the ranking above depends on the custom midface/nose sphere score. Pixel-Face describes a bidirectional closest-point mesh error after landmark alignment, with the ground-truth interocular scale normalized to one, the crop centered at the nose tip, and radii from 0.6 to 1.0. I use the verified scan landmarks 82/83 (alar points), 55/58 (medial canthi), and 46 (central anterior nose tip), and a single similarity alignment from the first four points, without ICP. Distances are normalized by the scan inner-canthal distance (IWD). We estimate surface integrals from deterministic area-weighted query samples, but compute each nearest distance by exact point-to-triangle projection among the 32 centroid-nearest target faces; K=16 versus K=32 changed no reported value. This remains ARMSE-style rather than the exact Pixel-Face metric or its official benchmark.

| Nose-centered crop radius | UVFaceFusion symmetric RMS distance / IWD | VGGTFace symmetric RMS distance / IWD | UVFaceFusion mapped nose-tip error / IWD | VGGTFace mapped nose-tip error / IWD |
|---:|---:|---:|---:|---:|
| 0.6 | **0.05586** | 0.05819 | 0.04989 | 0.09574 |
| 0.8 | **0.05211** | 0.05385 | 0.04989 | 0.09574 |
| 1.0 | **0.05046** | 0.05526 | 0.04989 | 0.09574 |

UVFaceFusion has the lower point estimate for all three crops on this one capture. The tip mapping projects Face Studio's canonical tip vertex onto each model's canonical surface before applying the capture's alignment; this adds correspondence uncertainty to the tip-distance diagnostic. This does not prove general superiority: there is one identity, one structured-light scan, and the same four-point alignment includes the alae. The paper's own metric uses its stated interocular normalization and exact mesh distances, whereas this local experiment uses IWD normalization and area-weighted query sampling with exact point-to-triangle projection over the 32 centroid-nearest target faces (K=16 and K=32 agree). [Pixel-Face paper, evaluation protocol](https://arxiv.org/abs/2008.12444)

Reproduce with `python research/score_pixelface_armse_style_sample.py`. Full directional scores, sample counts and photo hashes are in `research-data/pixelface-public/armse-style-comparison.json`.

### Face Studio on matched Pixel-Face views

Face Studio's current FaceLandmarker and `fuseShape` were run on the three frozen Pixel-Face images; the registered scan was not loaded during reconstruction. The photo-source thin-profile prior variant yielded width/IWD 1.2251, with ratio APE 25.65% against released near-alar marks and 18.27% against manual lateral-ala marks. Nose-tip error was 0.2215 IWD; nose-centered symmetric RMS surface errors at radii 0.6/0.8/1.0 IWD were 0.13715/0.14081/0.13873. The perspective-aware research ablation improved these to 0.12775/0.13121/0.13173, but width ratio only moved to 1.2116 and remained far worse than the scan references. UVFaceFusion and VGGTFace had lower errors on this one scan. Alignment uses the same alar and medial-canthal scan points for every model, conditioning nasal placement. This is a single three-view studio-rig check, not a test of the full five-photo phone workflow and not population evidence.

The same three input hashes were verified for all models. Outputs and provenance: `research-data/pixelface-public/facestudio-meshes.json`; full measurements: `research-data/pixelface-public/armse-style-comparison.json`; visual map: `outputs/pixelface-face-studio-matched-comparison.png`. Reproduce from `research/pixelface-face-studio-runner.html`, parse with `python research/parse_pixelface_face_studio_runner.py`, and score with `python research/score_pixelface_armse_style_sample.py`.

### RealDenseFace-trained nasal mesh corrector transfer

I next applied the frozen scan-trained Face Studio mesh correction to the same three Pixel-Face images. The corrector was trained on the 232-subject RealDenseFace-Ava256 training split. Its local nasal correction and the separate nose-length calibration were selected on RealDenseFace training folds; the Pixel-Face scan was excluded from mesh inference and parameter selection. Pixel-Face still differs from training: three synchronized rig views versus five calibrated views, and only one subject is available here.

The transfer reduced Face Studio's ratio error against both available scan references. For the photo-path thin-profile mesh, width/IWD ratio APE fell from 25.65% to 7.20% against the released near-alar reference and from 18.27% to 0.90% against the manual lateral-alar reference. Nose-tip error fell from 0.2215 to 0.0894 IWD. Nose-centered symmetric surface RMS at crop radii 0.6/0.8/1.0 IWD fell from 0.13715/0.14081/0.13873 to 0.06667/0.07726/0.08353. These results show transfer improvement over raw Face Studio on this scan, not superiority to the dense baselines: UVFaceFusion scored 0.05586/0.05211/0.05046 IWD and had ratio APE 2.86%/3.19% against the two references. The corrected Face Studio is closer to the less certain manual lateral-alar reference, but is still less accurate against the released near-alar reference.

The perspective-aware input plus correction had ratio APE 6.96%/0.68%, tip error 0.0997 IWD, and surface RMS 0.07314/0.08521/0.09249. The generic input plus correction had ratio APE 7.97%/1.62%, tip error 0.0876 IWD, and surface RMS 0.06703/0.07774/0.08410. Adding the separately calibrated length stage made only a very small surface change and increased tip error in these variants; the data do not support retaining it for this Pixel-Face transfer. Because model variants were already evaluated on this one sample, this comparison is exploratory rather than a new blind test.

Reproduce inference with `python research/transfer_realdenseface_corrector_to_pixelface.py`, then regenerate the shared scan score with `python research/score_pixelface_armse_style_sample.py`. The inference meshes, training configuration, input-photo hashes, and UV mesh hash are in `research-data/pixelface-public/realdenseface-corrector-transfer.json`; all baseline and corrected scores are in `research-data/pixelface-public/armse-style-comparison.json`. The scorer uses the same alignment and point-to-triangle surface procedure described above, so its alar-conditioned placement limitation still applies.

### Surface-aware DINO corrector transfer (negative ablation)

I also ran the frozen RealDenseFace five-view area-guard5 `VertexViewCorrector` on the same Pixel-Face photo-path mesh. Its model accepts a variable number of view tokens, so I supplied the three available views. The external scan was not used in inference. Since this capture lacks the training pipeline's calibrated PnP cameras and parser masks, the transfer samples DINOv2 features at FaceLandmarker points within face-centered square crops, uses a convex hull for view support, and supplies Face Studio's estimated yaw as an approximate viewing direction. Thus it is a transfer stress test, not matched-preprocessing validation.

The surface-aware correction improved raw Face Studio's nose surface RMS from 0.13715/0.14081/0.13873 to 0.10880/0.10810/0.10566 IWD at radii 0.6/0.8/1.0, but it was worse than the simpler scan-trained local nasal correction (0.06667/0.07726/0.08353) and UVFaceFusion (0.05586/0.05211/0.05046). Its ratio APE was 12.38%/5.77% against the two scan references and its tip error was 0.1540 IWD. Adding the matched UVFaceFusion ratio exactly restored its 1.00283 ratio and 2.86%/3.19% APE, but increased surface error to 0.11800/0.11648/0.11224 IWD. That ratio-only deformation therefore did not improve geometry on this mesh. Both variants had zero degenerate triangles and zero orientation reversals against the raw Face Studio mesh; the 1st-to-99th percentile local triangle area ratios were 0.492–6.013.

I added a camera-sampling ablation to separate feature-coordinate choice from the model transfer. A scan-free PnP solve used the Face Studio mesh, detected 2D points and the app's documented default 63-degree vertical FOV. Reprojection RMS was 2.36–2.39 px across the three views, with 440–450 RANSAC inliers. PnP-projected sampling gave surface RMS 0.10898/0.10798/0.10486 IWD and tip error 0.1543 IWD, nearly unchanged from direct-landmark sampling (0.10880/0.10810/0.10566 and 0.1540). The PnP+UV-ratio hybrid had 0.11815/0.11598/0.11125 IWD versus 0.11800/0.11648/0.11224 for landmark+UV-ratio. Thus camera projection sampling itself did not account for the large gap on this subject; model/domain and remaining preprocessing differences remain plausible causes. This one-sample ablation cannot distinguish them conclusively.

### Three-view nose-ring candidate on 3dMDLab: two-view transfer stress test

The RealDenseFace three-view-trained nose-ring checkpoint was also run through the available 3dMDLab adapter. The adapter supplies two external views, so this is a view-count-mismatched transfer stress test, not a matched three-view test. It also uses self-calibrated poses and a mixture of RetinaFace parser masks and Face Studio projection fallbacks; external scans are used only for scoring/alignment. Across four independent people, candidate nose surface error was 10.16% IWD versus 8.15% for raw Face Studio (worse in all four), face surface was 22.41% versus 21.01%, and ratio APE was 7.31% versus 6.82% (wide interval crossing zero). The result indicates poor performance in this two-view adapter but cannot isolate model-domain generalization from view and preprocessing mismatch. Do not describe it as a matched-view model comparison. Full diagnostics and per-subject scores: `research-data/3dmdlab-nose-ring1-transfer.json`.

To address that view-count mismatch, I trained the same model and nose-ring objective with random two-of-five RealDenseFace inputs, then transferred it through the identical two-view 3dMDLab adapter. The mismatch is reduced, although the external cameras and masks remain self-calibrated/adapted. Results remained negative: nose surface 10.24% IWD vs 8.15% Face Studio, worse on 4/4; face surface 22.29% vs 21.01%, worse on 4/4; ratio APE 6.90% vs 6.82%, with a wide interval crossing zero. Matching the number of views did not recover external nose or face geometry, so view count alone does not explain the transfer gap. The four-person sample and adapter differences still prevent a broad generalization claim. Report: `research-data/3dmdlab-nose-ring1-two-view-matched-transfer.json`; checkpoint/report and in-domain validation: `research-data/skullptor-normal-estimator/surface-aware-projected-corrector-area-guard2-top1-nose-ring1.json`.

I tested one inference-only localization diagnostic on this same two-view transfer: zero the learned displacement at the predefined nose vertices while retaining the correction elsewhere. This did not restore the baseline nose geometry because neighboring vertices still move. Nose surface error was 10.69% IWD versus 8.15% for raw Face Studio (worse 4/4); face surface error was 22.41% vs 21.01% (worse 4/4), and ratio APE was 6.90% vs 6.82%. Exact nose-vertex suppression is therefore insufficient; either the neighboring deformation or the external feature/camera adapter remains responsible. Treat this as a four-person diagnostic, not an optimized external result. Reproduce with `research/transfer_projected_vertex_corrector_to_3dmdlab.py --checkpoint research-data/skullptor-normal-estimator/surface-aware-projected-corrector-area-guard2-top1-nose-ring1-best.pt`.

This negative transfer does not establish that the area-guard5 model is worse under its intended five-view calibrated inputs. It shows that this three-view, changed-crop and changed-visibility adapter is not yet a competitive Pixel-Face inference path. Reproduce with `python research/transfer_surface_aware_corrector_to_pixelface.py`, then rerun `python research/score_pixelface_armse_style_sample.py`. Checkpoint hash, preprocessing details, exported meshes and topology checks are in `research-data/pixelface-public/surface-aware-corrector-transfer.json`.

### Three-view nose-ring candidate on Pixel-Face

I also transferred the RealDenseFace three-view model trained with nose-vertex correspondence and a one-ring half-weight falloff. The scan was excluded from inference. Under the same four-point alar/medial-canthal alignment and three-view input, nose-centered symmetric surface RMS was 0.10080/0.10563/0.10476 IWD at crop radii 0.6/0.8/1.0. Tip error was 0.11227 IWD. UVFaceFusion scored 0.05586/0.05211/0.05046 and 0.04989 IWD, respectively; therefore the candidate remains substantially worse on this independent one-person scan. Its ratio-corrected variant exactly matches UVFaceFusion's width/IOD and is not independent evidence of ratio accuracy. This confirms negative cross-dataset transfer for the new nose-specific correction under this adapter. It remains uncertain whether the gap is caused by model generalization or the three-view/crop/visibility adapter mismatch. See `research-data/pixelface-public/surface-aware-three-view-nose-ring1-transfer.json` and the updated `research-data/pixelface-public/armse-style-comparison.json`.

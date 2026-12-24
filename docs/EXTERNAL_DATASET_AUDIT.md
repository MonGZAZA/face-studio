# External multi-view face benchmark audit

This audit separates datasets that can validate the five-photo ratio method from datasets that only look similar on paper.

| Dataset | What is actually available | Five real phone-like views? | 3D ground truth? | Decision |
|---|---|---:|---:|---|
| FaceScape | 359 subjects × 20 expressions of multi-view images, camera parameters and corresponding reconstructed meshes; access requires a non-commercial research request | No: controlled capture, roughly 60 views, not phone photos | Yes | Best external benchmark if access is granted |
| BU-3DFE | 100 subjects × 25 expression scans; two associated texture images at about ±45° | No: two views only | Yes | Useful two-view sanity check, not a five-view benchmark |
| Bosphorus | 105 subjects and 4,666 structured-light scans, poses/occlusions, manually labeled landmarks; research registration required | No: scans are single-capture observations, not five synchronized phone photos | Yes | Useful landmark/geometry stress test, not direct protocol match |
| CRBP | Six fixed projections rendered from Bosphorus meshes; downloadable image package | No: rendered projections, not real photographs | Indirectly, through source meshes | Good reproducible rendered ablation, not independent real-photo evidence |
| NoW | 2,054 iPhone X images from 100 subjects; validation provides scans/landmarks for 20 subjects, while the 80-subject test scans are not released | Mostly single-image evaluation; varied pose/expression/occlusion/selfie images | Yes for the validation split | Strongest phone-capture scan benchmark identified, but download requires an account and the license is personal, non-transferable and non-commercial; not suitable for product training/deployment without separate permission |
| Florence Superface | 20 subjects with Kinect RGB/depth video plus an independent 3dMD scan per subject; page reports about 0.2 mm or better RMS scan error | No: controlled Kinect capture with head yaw, not casual phone photos | Yes | Best small open research candidate for an independent scan-distance check; download form, non-profit research use |
| TUM FaceGrabber | 40 subjects; Kinect color, depth, point clouds and Kinect-registered face models; preview and modality archives listed on the project page | No: Kinect video sequences, not casual phone photos | Kinect-derived geometry only | Publicly downloadable MIT database; useful RGB-D/capture robustness check, but do not treat its registered model as independent metric scan truth |
| 3D Wide Faces (3DWF) | Public CC-BY-NC-SA 4.0 release; 92 subjects, ten marker poses, RGB-D source images, 2K registered point clouds and 88 high-definition E57 scans | No: controlled three-camera Kinect capture | Yes, E57 scan files are listed; raw RGB-to-scan alignment still needs verification | Strong accessible controlled-geometry candidate. 854 complete 2K records audited; their annotated JPGs contain overlays and sparse clouds have 26 mm median landmark-to-cloud distance, so use raw RGB and high-definition scan after pairing validation. Five published points do not define alar width |
| FRAV3D | [NIST catalog](https://tsapps.nist.gov/BDbC/Search/Details/322) lists 106 subjects with paired 2D texture and 3D VRML scans across 16 controlled captures per person | No: scanner-room captures; not casual phone photos | Scanner-derived mesh per capture | Potential larger geometry cohort for research-only evaluation, but the current lab host was inaccessible during this audit and [an older survey](https://bmva-archive.org.uk/theses/2012/2012-hansen.pdf) says it was not being distributed; do not count it as available until the lab confirms access and terms |
| GavabDB | [NIST catalog](https://tsapps.nist.gov/BDbC/Search/Details/320) describes 549 textureless face meshes from 61 identities | No: no paired photographs or texture | 3D surface meshes | Could inform shape-prior experiments only, not image-to-scan validation; the cataloged university host failed DNS resolution during this audit, so the data are not currently available from the cited endpoint |
| EURECOM Kinect Face | 52 subjects across two sessions, with RGB, Kinect depth, 3D data and six manual landmarks; access requires an organization representative and usage agreement | No: controlled Kinect still captures | Kinect-derived 3D data | Potential RGB-D and landmark robustness set; access request required |
| Pixel-Face public example | Three synchronized real RGB views plus a released structured-light scan; full dataset requires a signed agreement | Yes, but only one public subject and three views | Yes | Executable external sanity check, not a population benchmark |
| [3DFAW-Video](https://3dfaw.github.io/) | 66 participants with handheld iPhone 6 video arcs and corresponding high-resolution DI4D dense face scans; paper reports approximately 0.2 mm RMS scan precision; 13 iPhone subjects are in the held-out test fold | Yes for mobile capture, but a video arc rather than five separately taken photos | Yes, with trimmed validation/test meshes | Best newly identified capture match if access is granted. [EULA](https://3dfaw.github.io/3DFAW-Video_EULA-ICCV2019.pdf) limits recipients to full-time faculty, researchers or organization employees (not students) and non-profit internal research. Official evaluator expects 51 landmarks on reference meshes, but test-package availability must be checked |
| HSRD-100 | 10 people × 10 photogrammetry poses, source photos and scans; CC BY 4.0. The 246 GB repository allows per-member HTTP-range retrieval, and only five photos plus one LOD2 mesh were staged locally | No phone capture; 112-camera rig and full-body poses | Scan mesh and source photos, but the feasibility check failed registration: best full-body silhouette IoUs were 0.58–0.70 and five-view endpoint reprojection errors remained 55–442 px | Screened out of accuracy scoring until camera/scan registration is repaired; current local subset is only a geometry/ingestion diagnostic |
| Florence 2D/3D Hybrid Face | 3D scans paired with controlled and PTZ video sequences; access is through a download form | Video head rotations, but no public five-view camera calibration in the access page | Yes | Potential future transfer set; not ingestible under the current protocol |
| H3DS v2 | 59 calibrated RGB views/scenes with camera parameters and a low-resolution head scan; access requires a research token | Yes: select five calibrated views, but capture is iPad/studio rather than casual phone | Yes, lower-resolution scan | Best currently identified gated multi-view scan benchmark; useful for fixed-camera transfer |
| RealDenseFace-Ava256 validation pilot | Public Hugging Face package with registered FLAME meshes, camera metadata and segmentation | Five calibrated views are available, but the capture is studio-rig rather than casual phone | Yes, registered 5,023-vertex mesh | Recomputed after v-origin correction; small pilot and automatic registrations remain diagnostic |
| iBUG 3dMDLab_real | Eight 2048 × 2448 images from four people, 68-point annotations and registered LSFM scan meshes; official ITWMM evaluation code is public | No: two controlled images per subject, two expressions | Yes | Downloaded and run as a four-subject external check; ratio and custom local surface results are documented separately; too small for generalization |
| UEA 3D Face Database | About 100 people; control and natural photographs in five orientations plus Artec Eva scanning-set OBJ meshes | Yes: frontal, left/right profile and left/right three-quarter photographs | Yes: the scanning set is explicitly described as ground-truth 3D structure | Strong five-view transfer candidate; free only for non-commercial academic research at an accredited institution, with an agreement initiated and endorsed by a PI/faculty supervisor |
| Agrawal et al. WACV 2020 smartphone video dataset | 200 iPhone X video sequences from 100 people (two capture conditions per person); paper reports Artec Eva ground-truth scans for 10 subjects. Official paper and supplement describe the release but no verifiable data endpoint or scan-specific access terms were found in this audit | Yes: profile-to-profile handheld video, richer viewpoint coverage than five stills | Yes for a 10-subject subset according to the paper; availability of those scans is unverified | High-priority access lead for phone-to-scan transfer, but do not count as usable or download-ready until official endpoint, contents and terms are confirmed |
| Texas 3DFRD | 1,149 simultaneously captured color/range pairs from 105 people; registered to each other at reported 0.32 mm spatial resolution and 25 manually marked anthropometric fiducials | No: cooperative fixed-position stereo capture, not phone photos | Yes: paired range surface | Excluded from this project at the user's direction; no data or results from it should be used |

## Recommendation

The cleanest external validation path is:

1. Request FaceScape access and use neutral-expression tuples only.
2. Select five fixed views from the supplied calibrated multi-view images, keeping the corresponding mesh hidden from the estimator.
3. Derive the ratio from the held-out mesh using the same anatomical landmark protocol used for AST-Face and Multiface.
4. Report results separately for FaceScape, Multiface and Pan Shot; do not pool them into one headline number.
5. Use CRBP only as a reproducible rendered stress test, explicitly labeled synthetic/rendered.

FaceScape is the largest identified option that combines many views, camera parameters and corresponding meshes. H3DS v2 is the most direct multi-view scan benchmark because it exposes calibrated RGB views and a scan, although its capture is iPad/studio and access is token-gated. Neither is immediate data for the current branch because access approval is required. BU-3DFE and Bosphorus are valuable backups, but neither satisfies the exact five-photo protocol.

### Open-data recheck (2026-12-22)

I rechecked current dataset cards and official access pages while looking for a
freely downloadable phone-photo cohort with physical 3D scan references.
RealDenseFace-Ava256 remains the most usable matched image-and-geometry data
already in this worktree: its Hugging Face card lists 243 training and 13
validation subjects, calibrated views and registered 5,023-vertex meshes, but
also warns that registrations may contain errors and the data inherit the
CC BY-NC 4.0 terms. Its source is a studio rig, so it cannot establish casual
phone transfer. The NoW dataset is the closest phone capture match: its
official page lists 2,054 iPhone X images and scans, but downloads require an
account and its license is personal, non-transferable and non-commercial.
FaceScape supplies hundreds of thousands of calibrated multi-view images and
meshes, but is non-commercial and restricted to eligible university or
research-institute applicants. UEA offers five-direction photos and Artec
scans, but access requires a signed agreement initiated and endorsed by a PI.
These are not unrestricted open downloads. HSRD-100 remains the permissively
licensed image-plus-scan option, but it is controlled photogrammetry rather
than phone capture and its local pairing audit did not validate alignment.
CAfCA is synthetic and has photometric FLAME pseudo-ground-truth, so it is
useful for controlled ablations rather than independent physical accuracy.

The best newly identified capture match is 3DFAW-Video: its official challenge
page describes an iPhone 6 handheld video arc paired with high-resolution DI4D
scan sequences, and the challenge paper reports approximately 0.2 mm RMS scan
precision. It is not an unrestricted open download: the official page requires
a signed EULA. It is also not a five-separate-photo protocol, and scan/mesh
annotations do not directly supply the four Face Studio anatomical endpoints.
It is therefore a conditional validation route if the required EULA access is
available, not data currently available to this project.

The recheck did not identify a newly accessible dataset that simultaneously
provides casual phone images, independent metric face scans, anatomical
endpoint marks, and access without an account, institutional agreement, or
license restriction. The official 3DFAW evaluator expects 51 landmark indices
on reference meshes, but the paper explicitly documents those annotations for
training and does not clearly state their held-out iPhone availability. Check
the test package before assuming a locked ratio score is possible; otherwise,
two blinded raters must mark the endpoints on its trimmed scans. The new mesh
experiments remain diagnostics until independent phone-to-scan evidence is
available; studio or synthetic data cannot substitute for it. Texas 3DFRD is
explicitly excluded at the user's request.

The official 3DFAW ARMSE score uses landmark initialization followed by
similarity ICP with scale and a 95 mm prediction crop around the nose tip.
Those choices suit a broad surface-reconstruction challenge, but scale fitting
can change alar-to-eye ratios. If 3DFAW is used, report official ARMSE and a
separate ratio computed from the held-out scan endpoints, after checking their
availability and anatomical definitions.

### Prepared ingestion path

The branch now contains `research/prepare_facescape_benchmark.py`. Once the licensed FaceScape package is available, it validates the official `params.json` records, ignores views marked invalid or missing image files, chooses the nearest valid cameras to the fixed yaw targets −60°, −30°, 0°, 30° and 60°, and rejects a tuple if any target is more than 20° away instead of silently substituting a frontal view. It writes the five-view manifest with camera matrices and image paths and accepts both ASCII and binary little-endian PLY meshes. It requires an explicit four-index landmark mapping for left/right alare and left/right endocanthion; it never guesses vertex indices. `research/test_facescape_benchmark.py` covers view selection, coverage rejection and ratio extraction with a temporary fixture.

This is preparation only, not a FaceScape result: no licensed FaceScape images or meshes are present in this worktree, so no FaceScape accuracy number is reported.

The branch now also contains `research/prepare_h3ds_benchmark.py`. It uses the
official `h3ds` loader, refuses to run without a complete approved H3DS v2
archive, selects five unique calibrated views nearest the fixed azimuth targets
−60°, −30°, 0°, 30° and 60°, and records the scan path without exposing it to
inference. `research/test_prepare_h3ds_benchmark.py` verifies unique view
selection on a synthetic camera fixture. The current worktree has no approved
H3DS archive, so the preparation command fails explicitly rather than
substituting another dataset.

The official NoW evaluation repository is now vendored under
`research/external/now_evaluation`. `research/prepare_now_validation.py` checks
the official `imagepathsvalidation.txt`, validation images, scans and scan
landmarks and writes a manifest without substituting another dataset. It fails
explicitly when the registered NoW download is absent.

I also checked the repository's public sample archive. It contains one tuple but only two distributed images, so the importer correctly rejects it as incomplete for a five-view benchmark. The sample binary PLY was parsed successfully; this validates the file reader, not the research evaluation.

The OpenDataLab mirror was checked on 2026-12-22. Its public page confirms the
same 100-subject/2,054-image/3D-scan description, but the repository client
requires an OpenDataLab login and access key before it will return the file
list (`openxlab dataset get --dataset-repo OpenDataLab/NoW_Benchmark ...`). No
archive was downloaded, so this mirror is not treated as an executable
benchmark source. This avoids silently substituting an unverified copy for the
official NoW evaluation protocol.

A subsequent public-web search found a Hugging Face item named `NJUyued/NoW`,
but its card describes the unrelated **Noise of Web** image--text retrieval
dataset (100K web image/caption pairs), not the NoW face-reconstruction
benchmark. Its 3.53-GB `NoW.zip` is therefore not used or cited as a face
dataset. The official NoW page remains the only accepted access authority for
the face images and scans; it states that validation scans/landmarks are
provided after registration while test scans remain withheld.

After preparation, `research/materialize_facescape_inputs.py` undistorts the five selected images with the supplied camera distortion coefficients, writes `captures/<subject>/0.png` through `4.png`, copies the reference mesh, and emits a Face Studio-style `input-manifest.json`. `research/test_materialize_facescape_inputs.py` verifies the five-image output and metadata preservation.

## Access verification (December 2026)

The official project pages were rechecked before treating any dataset as
available. FaceScape currently reports 847 identities x 20 expressions in the
public release, with 359 identities x 20 expressions of multi-view images,
camera parameters and reconstructed shapes. It requires a signed
non-commercial research agreement and does not permit arbitrary portrait
publication. This is a strong candidate, but it is not present in the
worktree, so no result is reported.

HSRD-100 feasibility was tested without downloading its full archive. The
range extractor `research/fetch_hsrd_subset.py` retrieved five JPEGs and their
XMP files from one pose, and the XMP files contain camera rotations, positions,
distortion coefficients and focal-length metadata. Face Studio's MediaPipe
landmarker detected 478 points in all five selected frontal/near-frontal views
(`research-data/hsrd100-subset-v4/detector.json`). This establishes that the
capture is technically ingestible, but it is not yet a fair ratio benchmark:
the scan is full-body, the image-orientation/intrinsic convention still needs
validation, and no independent scan-defined nasal/inner-eye landmark annotation
has been produced. After correcting a portrait-image principal-point bug, the
calibrated triangulation diagnostic still produces approximately 160 px mean
endpoint reprojection error (the resulting detector-consensus ratio is 1.281).
I also compared the exported scan against HSRD's released silhouettes using
`research/score_hsrd_silhouette.py`: per-view nuisance fitting reached only
0.58--0.70 IoU, and applying those nuisance parameters did not improve endpoint
reprojection (it rose to 163--202 px). This is useful for debugging but not
accurate enough to serve as scan truth.
The sample is therefore retained as a future registration test, not added to
accuracy tables.

### 3DWF public release audit

The official e-cienciaDatos Dataverse API identifies 3DWF as CC-BY-NC-SA-4.0.
The 120,253,674-byte MarkerDataset-2K archive contains 92 annotated records in
Marker1 and 854 complete image/2D-label/point-cloud/3D-landmark records across
ten poses. The overlaid JPGs must not be used as reconstruction input because
they display the target marks. `research/audit_3dwf_dataset.py` checks pairing
and reports a 26 mm median nearest-cloud distance for the provided 3D landmarks
(105.7 mm p95), making this low-density export unsuitable for fine facial
measurement.

The separate high-definition scan archive has 88 E57 scans named with the
numeric subject IDs present in the RGB-D files: 1 through 92, with 20, 21, 62,
and 84 absent. The local `3dwf-scan1.e57` is byte-identical to the archive
member `3DWFScansHD/1.e57`, which supports pairing it to Marker1 subject 1. The
3DWF paper also describes comparing Faro clouds against each subject's
Marker1 RGB-D cloud. The archive checksum is MD5
`31c450acd240643051612d8985eba193`; all 656,025,838 bytes verified. The
metadata inventory found 266,222–1,315,779 points per scan (median 515,979)
and widely varying coordinate bounds, so scan 1's manual crop cannot be
reused directly for the cohort. Reproduce with
`research/audit_3dwf_faro_inventory.py`; the inventory is
`research-data/3dwf-faro-inventory.json`. The
separate source RGB-D archive also supports HTTP range access. I range-fetched
the clean frontal Camera1 images for all 92 Marker1 subjects (9.1 MB); subject
1's raw image matches the separately overlaid annotation image. On this clean
cohort, Face Studio detected all five labels in 92/92 images, with 2.61 px
mean and 2.45 px median point error (p90 4.25 px). Median eye-center distance
relative error was 2.92%.

A small 3D landmark diagnostic aligns MediaPipe's predicted 3D points to the
two eye centers and nose tip, then measures the two held-out mouth corners.
The global MediaPipe depth multiplier selected on 69 subjects was 1.0. On 23
held-out subjects, the mean mouth-corner error was 13.30% of eye-center
distance at that scale, versus 94.48% for a flat-depth ablation; the paired
subject-bootstrap difference was -81.18 percentage points (95% CI
[-84.88, -77.36]). The scale sweep did not select a change from the current
unscaled depth. This experiment is not a standalone reconstruction score: it
uses three scan labels for per-subject alignment, and the labels are sparse
Kinect-derived points. It supports keeping the depth cue in this diagnostic,
but does not establish improved full-face reconstruction.

The clean synchronized Camera1/2/3 RGB views are now staged for all 92 subjects;
MediaPipe found all 478 landmarks in 90 subjects across all three views. The
actual production `src/reconstruct/fusion.ts::fuseShape` was run on those 90
subjects and scored by aligning each predicted shape to the two eye centers
and nose tip, then evaluating the two mouth corners. On the hash-held-out 22
subjects, Camera1 alone had 12.75% mean mouth-corner error (normalized by eye
distance) and 8.07% mouth-width relative error. Three-view fusion with
perspective disabled had 12.96% and 7.51%, respectively. Enabling the app's
iris-derived perspective correction for fusion had 13.02% and 6.89%. The
paired mouth-corner change versus single view was +0.20 percentage points
(bootstrap 95% CI [-0.85, 1.29]) without perspective and +0.26 points ([-0.97,
1.49]) with it; each comparison improved 11/22 or 10/22 subjects. Thus the
current fusion implementation did not improve the held-out mouth-corner
metric; lower mean width error is a secondary result and not evidence of
better point accuracy. These estimates are noisy and depend on per-subject
three-anchor alignment. The views are controlled Kinect captures, and the
five labels do not test the target alar-width / inner-eye-distance ratio.

The final alignments span a median 61.1 degrees of estimated yaw (p10 55.1,
p90 67.8), so the fusion comparison is not explained by three nearly frontal
pose estimates. Equal-side-camera fusion residual was higher (median 0.0837
cm) than the single-view residual (0.0300 cm).

The first matched Faro pilot now runs on subject 1. The manual scan-1 face crop
contains 10,869 points. A single scale is initialized from the point-cloud
extent ratio and then held fixed during trimmed rigid ICP from the Marker1
2K cloud to the Faro points (no per-iteration scale adjustment). Registration
residual is 5.63 mm median and 19.31 mm p90. The transformed 2K eye-center
distance is 55.27 mm. Applying the same common scan transform after each
model's identical three-point similarity fit to the two eye centers and one
mouth corner yields symmetric scan/mesh point-cloud distances of 12.47 mm for
Face Studio (22.56% IOD), 11.44 mm for UVFaceFusion (20.69% IOD), and 13.46 mm
for VGGTFace (24.36% IOD). The scan-to-mesh direction now uses all 10,869 crop
points, and the reverse direction samples 12,000 mesh surface points. This is
an n=1 protocol pilot only. It uses a
manually fixed scan crop, coarse 2K labels for alignment, and a common ICP
registration; it is not a region-wise or population result. The scan's
held-out nose-tip annotation is still Kinect-derived, not manually marked on
the Faro scan, so the pilot does not establish nasal landmark accuracy. The
mesh-derived width ratios are 1.137 (Face Studio), 0.975 (UVFaceFusion), and
0.907 (VGGTFace), but no Faro alar or inner-canthal marks exist to score ratio
accuracy. No model winner is claimed.

An earlier exploratory scale-updating ICP run reported a 1.54 mm median
residual. That value is rejected: unconstrained scale collapsed toward a
small local match, and the scratch transform omitted the initial orientation
and scale. Do not use it. The corrected fixed-scale method above is
reproducible in `research/score_3dwf_faro_scan1_pilot.py`; its machine-readable
output is `research-data/3dwf-faro-scan1-pilot.json`. 3DWF is now an executed
single-scan geometry pilot, but still not a multi-subject independent
method-accuracy benchmark. Other 3DWF reproduction entry points are
`research/fetch_3dwf_raw_rgb.py`, `research/score_3dwf_landmark_detection.py`,
`research/score_3dwf_five_point_shape.py`, `research/run_3dwf_fusion.mjs` and
`research/score_3dwf_fusion.py`.

The frozen mixed AST-Face / RealDenseFace scan-supervised correction was also
applied to this exact three-view mesh. It worsened the one-subject symmetric
Faro point-cloud distance from 12.47 to 13.70 mm (+1.22 mm), and the held-out
Kinect-derived nose-tip label error from 0.93 to 5.00 mm. Because this pilot
uses one manually cropped scan and noisy Kinect-based alignment/labels, these
numbers are descriptive and cannot estimate population performance. They do,
however, agree with the negative transfer seen on all four independent
3DMDLab subjects. The scorer and correction runner are
`research/score_3dwf_faro_scan1_pilot.py` and
`research/run_mixed_shape_correction_3dwf_faro.mjs`; the correction input is
hash-matched to the exact three photo views and mesh. Results are stored in
`research-data/3dwf-faro-scan1-pilot.json`.

### Follow-up ablations

An 18-setting sweep over `fuseShape` depth weight {0, 0.05, 0.1, 0.25, 0.5,
1.0} and smoothing {0, 0.5, 1.0} selected depth weight 0.05 and smoothing 0
on the 69 training subjects. On the held-out 23, this candidate had 12.87%
mean mouth-corner error, versus 13.30% for the existing single-view MediaPipe
depth diagnostic. The paired change was +0.12 percentage points (95% CI
[-0.79, 1.11]); it did not establish an improvement. The separate 90-subject
production fusion experiment retains its 22-subject split and values above.
An endpoint-specific sweep also raised the fusion information weights for
vertices 61 and 291 from {1, 2, 4, 8, 16}; training selected the unchanged
weight 1. On the 22-subject production held-out split it matched the baseline
three-view result (12.96% corner error), so this direct weighting change did
not improve the endpoint metric. A camera-selection sweep considered camera 1
with camera 2, camera 1 with camera 3, and all three cameras, with side-view
weights from 0.05 to 2. Training selected all three cameras with each side
view weighted 0.25. Held-out error was 12.71%, a -0.04-point change from
camera 1 alone (95% CI [-0.69, 0.63], 12/22 subjects improved). The interval
includes no change, so this result does not justify a production change.

The raw RGB-D archive exposes synchronized 640x480 depth rasters. I fetched
only the 276 Marker1 depth members (about 45.5 MB compressed; 585 MB expanded)
and sampled each semantic point from a local depth neighborhood. With a scalar
selected on the same 69 training subjects, replacing MediaPipe z by measured
Camera1 Kinect depth increased held-out mouth-corner error from 13.30% to
18.96% of eye distance; the paired change was +5.66 points (95% CI [0.91,
10.87]), with 7/23 subjects improved. The depth-raster sample is diagnostic:
it uses 3DWF RGB-D sensor input, assumes same-pixel RGB/depth registration, and
does not apply a full calibrated camera model. It is not an RGB-only app
result. Reproduce with `research/fetch_3dwf_raw_depth.py` and
`research/score_3dwf_sensor_depth.py`.

The UEA 3D Face Database is a newly identified candidate that is unusually
close to the requested protocol. Its official description reports roughly 100
participants, five neutral orientations (frontal, left/right profile and
left/right three-quarter), and an Artec Eva scanning set in OBJ format that it
calls the ground truth of the 3-D structure. It is real photography rather than
rendered imagery, but the public description does not expose per-image camera
intrinsics/extrinsics, so the first evaluation would need a calibrated
single-view readout or a scan-to-image registration step. Access requires a
PI-endorsed signed data-use agreement; no UEA files are present in this
worktree, so it is a candidate and not an executed benchmark.

To make the next step reproducible without assuming a private archive layout,
`research/prepare_uea_benchmark.py` accepts an explicit CSV containing each
subject's five orientation files and OBJ scan. It validates that every image
and scan exists, rejects duplicate or incomplete subjects, and writes a JSON
manifest with the scan retained as reference-only metadata. The accompanying
`research/test_prepare_uea_benchmark.py` exercises both a valid fixture and the
missing-orientation failure path. This is an ingestion gate, not a UEA result.

NoW is the most accessible *evaluation design* for metric ground truth: it has
2,054 iPhone X photographs from 100 subjects and a separate approximately
120k-vertex 3D scan per subject. However, only the 20-subject validation split
provides scans and landmarks for the public evaluation protocol; the Downloads
link currently redirects to the official sign-in page, so even that validation
archive is not available in this worktree without an account. The 80-subject
test scans are withheld and require submission to the organizers. NoW's official task is single-image
reconstruction, so selecting five images per subject would be a new protocol,
not a published NoW score. The branch therefore keeps NoW as a future
single-view/five-view transfer benchmark, but does not claim a result without
the registered download.

H3DS v2 is explicitly gated by an academic access token. Its official utility
repository confirms 59 subjects, calibrated images, meshes and camera
parameters, and provides a native evaluation function. The existing H3DS
preparation runner intentionally fails when the approved archive is absent.

I rechecked additional mobile and sparse-view candidates after the user
confirmed they do not have NoW or another phone-to-scan cohort. The 2025
UNISS-MDF release is highly relevant: its official paper describes more than
100 participants and synchronized mobile RGB/depth in controlled and
uncontrolled settings, but states the data are available on request. Its
public GitHub repository contains a description and examples, not the dataset
itself. FaceHD-100 is a high-quality nine-view scan/image set used by HRN, but
the official project page still marks its dataset link “Coming soon.” Neither
is directly downloadable for an independent benchmark today. The [official
UNISS-MDF paper](https://www.sciencedirect.com/science/article/pii/S1077314225001079)
and [HRN project page](https://younglbw.github.io/HRN-homepage/) are the
current access sources.

The public Pixel-Face repository contains one synchronized three-view example
and its registered scan, which is already staged under
`research-data/pixelface-public`. It is useful because it is an independent
capture system with actual scan geometry, but it cannot establish a general
five-photo result: there is one subject, three views, and the complete 8,483-
sample release is agreement-gated. The measured Pixel-Face results are kept in
`docs/EXTERNAL_RATIO_VALIDATION.md` and are reported as a sanity check only.

Sources: [FaceScape project/data page](https://nju-3dv.github.io/projects/FaceScape/), [FaceScape multi-view documentation](https://github.com/zhuhao-nju/facescape/blob/master/doc/doc_mview_model.md), [H3DS access and evaluation documentation](https://github.com/CrisalixSA/h3ds), [NoW dataset page](https://now.is.tue.mpg.de/dataset.html), [NoW metrical evaluation](https://now.is.tue.mpg.de/metricalevaluation.html), [Pixel-Face repository](https://github.com/zyg11/Pixel-Face), [RealDenseFace-Ava256 dataset card](https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256), [HSRD-100 dataset card](https://huggingface.co/datasets/digitalrealitylab/HSRD-100), [UEA 3D Face Database](https://uea3dfaces.wordpress.com/), [Florence 2D/3D Hybrid Face](https://micc.unifi.it/resources/datasets/florence-3d-faces/), [BU-3DFE description](https://cove.thecvf.com/datasets/529), [Bosphorus/BU-3DFE dataset summary](https://cgvg.polito.it/3DDB.html), and [CRBP project page](https://sahil301290.github.io/CRBP-3D-to-2.5D/).

The new search found one materially different Florence resource from the 2D/3D Hybrid Face row above: [Florence Superface](https://micc.unifi.it/resources/datasets/florence-superface/) has 20 people with synchronized Kinect RGB/depth video and a separate high-resolution 3dMD scan (the project page reports about 0.2 mm or better average RMS error). It is a useful small independent-geometry validation candidate, available for non-profit research through a download form. Its capture is controlled Kinect video, so it cannot answer casual-phone generalization on its own.

[TUM FaceGrabber](https://www.ce.cit.tum.de/mmk/facegrabber/) lists the database under MIT and exposes a preview plus separate color, depth, landmarks and registered-face archives. The downloaded preview is present at `research-data/facegrabber-preview.zip` (178,569,455 bytes). Its ZIP inventory has 2,100 encrypted data files for **one subject** (`ID_001`), across the neutral head-scan sequence (90 frames), six expression sequences (30 frames each) and a random sequence (150 frames). Each sequence has matching FaceRaw, HDFace, HDFace2D, KinectColorRaw and KinectDepthRaw files. A decrypted synchronized frame was readable as 1920×1080 RGB JPEG and 512×424 16-bit depth PNG; the corresponding PCD records contain 7,791 full point-cloud points and 1,347 Kinect registered face points. The archive includes its MIT license text. This verifies the data format and pairing for an importer prototype, but the single-subject preview is not a useful accuracy or generalization benchmark. Because the registered face model is generated by Kinect, any future results must be labeled sensor-derived and scored separately from 3dMD/structured-light reference scans. The official page asks researchers to download the preview first to avoid unnecessary data transfer.

[EURECOM Kinect Face](https://rgb-d.eurecom.fr/) has RGB, raw depth, 3D and manual landmarks for 52 people in two sessions, but its official page requires a representative of an organization and a usage agreement. It is not a directly open student download.

Florence 2D/3D Hybrid Face is not treated as an available benchmark yet. The
official project page describes scanner meshes paired with controlled and PTZ
videos, but the download is behind a form and the public description does not
expose calibrated per-frame camera matrices needed for five-view triangulation.
It remains a candidate for future access, not a result in this branch.

### RealDenseFace-Ava256 validation benchmark (recomputed after UV-origin correction)

The first UV transfer was anatomically wrong: projected inner-eye points fell
below the alar points in all 65 views. Applying `v' = 1 - v` for the
UVFaceFusion-to-RealDenseFace atlas conversion restores the expected order in
all 65 views and lowers the mean distance to RTMPose endpoint proxies from
74.78 px to 23.83 px. The preparation script now enforces this projected-order
check.

On the corrected 13-subject studio-rig pilot, UVFaceFusion reached **7.545%**
MAPE and VGGTFace **13.318%**. Face Studio reached **12.643%** on 11 valid
replay subjects. On that intersection, UVFaceFusion's change versus Face
Studio was -4.820 points (paired 95% bootstrap interval [-11.892,+0.641]); the
interval crosses zero. VGGTFace's change was +0.290 points ([-7.893,+7.703]).
These small-cohort results are diagnostic, not phone-photo population claims.

The AST-trained endpoint head reached 8.824% versus 7.545% raw UVFaceFusion
(+1.279 pp; interval [-3.172,+5.795]). A target-trained ridge head reached
6.107% under subject-held-out evaluation (-1.438 pp versus raw; interval
[-3.614,+1.055]); a nested MLP reached 7.822%. These intervals do not establish
an improvement over raw. Few-shot means with 1/2/4/8 labeled subjects were
8.273%, 8.225%, 7.714%, and 7.576%, versus 7.545% raw. RealDenseFace-only
training reaches 27.460% on Pan Shot, and the best training-selected pooled
model reaches 23.412%, still worse than Face Studio at 16.338%.

The local-patch refiner reached 7.374% versus RTMPose at 12.810%, but its paired
change versus RTMPose has a 95% interval [-11.100,+1.145]. Versus raw
UVFaceFusion, its change is only -0.171 pp ([-3.381,+3.831]). On Pan Shot it
reaches 25.889%, so no phone-photo improvement is established.

Corrected moment alignment reaches 6.975% with a paired interval crossing zero;
shrinkage and selective correction reach 7.794% and 9.202%; Huber and blend
candidates do not beat the target-trained ridge. The mapping audit and results
are documented in
`docs/REALDENSEFACE_ENDPOINT_MAPPING_AUDIT.md`.


### Public DAD-3DNet pretrained model diagnostic

I ran the official DAD-3DNet pretrained FLAME model on the exact 485 frozen
AST-Face renders used by the existing Face Studio comparison (97 subjects,
five views each). DAD’s own named FLAME vertex groups provided approximate
inner-eye and nasal-wing endpoints; these are not guaranteed to match the
Face Studio scan landmarks exactly. The reproducible runner is
`research/run_dad3dheads_ast.py`; per-subject and per-view values are in the
ignored research artifact `research-data/dad-3dheads-ast-five-view.json`.

The raw five-view median had 7.75% MAPE over 97 subjects. Under the existing
five subject folds, a single multiplicative scale fitted on each training
fold and evaluated on held-out subjects gave 4.11% MAPE for DAD versus 3.70%
for the existing Face Studio prediction over 96 matched subjects. The paired
DAD-minus-Face-Studio MAPE change was +0.41 percentage points (subject
bootstrap 95% interval [-0.05, +0.88]); DAD did not establish an improvement.
Median per-view inference time was 0.023 seconds on the available CUDA device.

This is useful as an external shape-prior diagnostic on synthetic views of
registered scans, not a real-phone validation. The approximate endpoint map
and scan-render domain prevent a claim about anatomical accuracy on phone
photos. DAD’s public image dataset itself remains gated and non-commercial;
only the released checkpoint and code were used locally. The repo and dataset
terms are documented at the [official DAD-3DHeads repository](https://github.com/PinataFarms/DAD-3DHeads)
and [dataset card](https://huggingface.co/datasets/t-martyniuk/DAD-3DHeadsDataset).


### Next research candidate: Pixel3DMM

Among the recent public methods checked for this task, Pixel3DMM (2025) is the
closest fit for a measurable anatomical-ratio experiment: it predicts dense
surface normals and FLAME UV correspondences, then optimizes a parametric face
mesh. Its paper reports training on registrations from three high-quality face
datasets (over 1,000 identities and 976k images) and a posed-face benchmark.
The existing Pixel3DMM source and UV checkpoint are already staged locally,
but a direct run is blocked in this Windows environment by missing PyTorch3D
and nvdiffrast CUDA extensions (and other project dependencies). The official
project describes video/multi-image tracking as a supported mode, so the next
technical step is to make its inference environment runnable and compare its
five-view output on the same frozen AST-Face cohort. This is still synthetic
scan-render evidence; phone-photo accuracy requires a separate phone-to-scan
cohort.

FaceLift (ICCV 2025) is a useful visual reconstruction reference, but it emits
3D Gaussian heads and its model weights have a separate Adobe Research License.
It is not a direct replacement for the current measurable FLAME/mesh ratio
pipeline. DAD-3DNet is older and its same-fold AST diagnostic did not beat the
existing baseline, so it remains an external check rather than the proposed
next model.

### AST-trained geometry correction on held-out phone cohorts

I then tested whether the existing whole-shape PCA/ridge correction transfers
from AST-Face to two separate Pan Shot phone-photo cohorts. The model rank and
ridge penalty were selected by five-fold subject-disjoint AST ratio MAPE under
the app photo depth prior; its blend strength was also chosen using AST folds
only. Pan Shot references were used only for scoring. All 75 phone image hashes
were verified against the capture manifests and detector replay.

The AST-only selection chose rank 30, lambda 1, and a full correction blend.
On Pan Shot final (9 subjects), midpoint MAPE changed from 15.36% to 26.39%
(+11.04 pp; paired subject-bootstrap 95% interval [+9.25, +12.75]); none of
the nine subjects improved. On the separate fresh cohort (6 subjects), MAPE
changed from 13.23% to 23.43% (+10.20 pp; interval [+4.28, +14.62]); one
subject improved. Sampling the wide scan-reference intervals gives mean
changes of +3.95 and +3.55 pp, with intervals spanning zero in both cohorts.
This is a negative midpoint-label transfer result, with substantial
uncertainty in the phone references.

The replay JSON does not retain detector camera transforms or per-view
sharpness values. Re-fusion reproduces the stored Face Studio ratio to mean
absolute relative differences of 1.30% and 1.45% on these cohorts. Raw and
corrected outputs are compared from the same re-fused meshes, but this fidelity
gap is a limitation. This is a small transfer pilot, not a general phone
accuracy estimate. Runner: `research/run_ast_shape_correction_phone_transfer.mjs`;
results: `research-data/ast-shape-correction-phone-transfer.json`.

### Photo-mode depth-prior strength ablation

Because the current photo prior strength was originally justified mainly by
front-view profile tests, I swept Thai and canonical priors at depth weights
0 through 4.0. A nested five-fold AST selection chose Thai prior depth 4 in
every fold; held-out AST MAPE was 16.48%, only 0.25 percentage points below
the current Thai depth-1 configuration (16.72%). On Pan Shot, freezing the
AST-selected Thai depth 4 changed re-fused MAPE from 15.36% to 15.35% on the
final cohort and from 13.23% to 13.28% on the fresh cohort. Even selecting the
best configuration separately on each phone cohort changed MAPE by less than
0.06 pp on final and 0.06 pp on fresh, and those oracle results are not
deployable estimates. This does not establish a phone measurement gain.

The selected depth 4 did improve registered AST mesh geometry: after
per-subject similarity alignment, mean vertex error fell from 4.98 mm at depth
1 to 4.47 mm at depth 4. The paired subject-bootstrap 95% interval for the
change was [-0.53, -0.49] mm. However, the independent RealDenseFace surface
comparison contradicted that gain: on 11 held-out real-capture subjects,
depth 4 increased fixed-anchor symmetric surface error from 44.43 mm to
44.76 mm (+0.33 mm; paired subject-bootstrap 95% interval [+0.22, +0.42]).
Its scan-derived ratio MAPE also increased by 0.09 pp. I therefore retained
depth 1 in the production path. This is an AST-domain gain that did not
transfer to the available real-capture surface cohort.

The runner verifies all 485 AST render hashes and each phone capture against
its detector replay and manifest: `research/run_photo_prior_depth_ablation.mjs`;
results: `research-data/photo-prior-depth-ablation.json`.

RealDenseFace predictions are reproducibly generated by
`research/run_realdenseface_prior_surface_predictions.mjs` and scored by
`research/score_realdenseface_prior_surface.py`. The comparison uses the
held-out registered FLAME mesh, scan-derived anchors, and no free ICP; these
are fitted surfaces from a controlled real-capture system, not raw scanner
point clouds.

### RealDenseFace-trained whole-shape correction

I trained a PCA/ridge shape corrector on 232 complete subjects from the
official RealDenseFace train split. The first target builder snapped each Face
Studio vertex to its nearest registered FLAME vertex. I improved that
supervision by projecting each point to the exact closest point on the
registered FLAME triangle surface with libigl. Across the training subjects,
the average target projection distance fell from 6.33 mm to 5.82 mm. The
retrained model selected rank 50, lambda 1, and full blend by five-fold
subject-held-out per-vertex error; training-fold OOF mean vertex error fell
from 7.85 mm to 3.51 mm.

On 11 held-out RealDenseFace validation subjects, fixed-anchor symmetric
surface error fell from 44.39 mm raw to 43.03 mm corrected (-1.37 mm; paired
subject bootstrap 95% interval [-1.71, -1.09]). Scan-derived alar/inner-eye
ratio MAPE fell from 14.95% to 11.75% (paired interval [-5.61, -0.81] pp).
This is stronger same-domain evidence than the earlier nearest-vertex target
model, which scored 43.25 mm and 12.33%.

On the same scans, UVFaceFusion scored 43.54 mm surface error and 7.82% ratio
MAPE; VGGTFace scored 44.51 mm and 12.93%. The updated correction's surface
difference from UVFaceFusion was -0.52 mm (paired interval [-1.13, +0.13]),
which does not establish a surface advantage. Its ratio MAPE remained higher
than UVFaceFusion by 3.93 pp (interval [-0.44, +9.52]). Against VGGTFace, the
surface difference was -1.48 mm ([-2.21, -0.71]); the ratio difference was
uncertain.

The more exact scan targets increased the phone-domain gap. On Pan Shot final
(n=9), MAPE rose from 15.36% to 21.15% (+5.79 pp; paired interval [+3.39,
+7.97]); on the fresh cohort (n=6), it rose from 13.23% to 17.07% (+3.84 pp;
interval [-2.05, +8.21]). Sampling the broad phone reference intervals crosses
zero on both cohorts. This remains a RealDenseFace-domain research model, not
a general photo-path improvement. Runners: `research/run_realdenseface_shape_correction_inputs.mjs`,
`research/prepare_realdenseface_shape_targets.py`,
`research/train_realdenseface_shape_correction.mjs`,
`research/score_realdenseface_shape_correction_surface.py`, and
`research/score_realdenseface_shape_correction_panshot.mjs`.

#### Mixed AST-Face and RealDenseFace supervision

To test whether synthetic high-quality AST-Face scans reduce the capture-domain
gap, I combined 96 AST-Face registered identities with the 232 RealDenseFace
training identities. Candidates were selected by five-fold subject-held-out
surface-target error, averaging the AST-Face and RealDenseFace OOF errors
equally; phone labels and validation subjects were excluded. The selected
rank-50, lambda-1 model reduced OOF mean vertex error to 2.48 mm on AST-Face
and 3.61 mm on RealDenseFace.

On the 11 held-out RealDenseFace subjects, the mixed model scored 43.05 mm
surface error and 11.32% ratio MAPE, close to the RealDenseFace-only model at
43.03 mm and 11.75%. Phone transfer was modestly less harmful than the
RealDenseFace-only model: Pan Shot final MAPE was 20.05% (versus 21.15% for
RealDenseFace-only and 15.36% raw; paired change versus raw +4.70 pp, 95%
interval [+1.83, +6.92]); fresh MAPE was 16.38% (versus 17.07% and 13.23%;
change +3.15 pp, interval [-2.10, +7.09]). This narrows but does not close the
phone-domain gap. Paired mixed-minus-RealDenseFace-only changes were +0.024 mm
surface error (95% interval [-0.092, +0.145]) and -0.43 pp ratio MAPE
([-1.71, +0.81]) on RealDenseFace. The mixed correction reduced Pan Shot
final error by 1.10 pp relative to the RealDenseFace-only correction
([-2.18, -0.04]), but that cohort still remained 4.70 pp worse than raw Face
Studio. The fresh-cohort reduction was 0.69 pp ([-1.82, +0.41]). The mixed
model remains research-only; capture-domain routing is evaluated below.
Runner and outputs:
`research/train_mixed_domain_shape_correction.mjs`,
`research-data/realdenseface-shape-correction-mixed-predictions.json`,
`research-data/realdenseface-shape-correction-mixed-surface-score.json`, and
`research-data/realdenseface-shape-correction-mixed-panshot-transfer.json`.

I then applied the scan-free topology guard to the same frozen mixed model on
the exact five-view Pan Shot and fresh phone inputs. The per-capture blend was
selected using only the raw and proposed meshes, without phone labels. It
reduced the correction's error but did not beat raw Face Studio:

| Cohort | Raw MAPE | Full correction | Topology-guarded | Guard minus raw (95% paired bootstrap CI) | Guard improved |
|---|---:|---:|---:|---:|---:|
| Pan Shot final (n=9) | 15.36% | 20.05% | 18.61% | +3.25 pp [+0.78, +5.25] | 1/9 |
| Pan Shot fresh (n=6) | 13.23% | 16.38% | 15.03% | +1.80 pp [-1.91, +4.21] | 1/6 |

This confirms the topology guard is useful for preventing invalid triangles
and reduces overcorrection, but it does not resolve phone-domain measurement
bias. The phone result remains below the required accuracy goal. Reproduce
with `research/score_realdenseface_shape_correction_panshot.mjs
realdenseface-shape-correction-mixed-predictions.json
realdenseface-shape-correction-mixed-panshot-topology-transfer.json`; full
per-subject records are in
`research-data/realdenseface-shape-correction-mixed-panshot-topology-transfer.json`.

#### Independent Multiface ratio transfer

I applied the frozen mixed model and AST-only / RealDenseFace-only controls to
the three held-out Multiface five-view cohorts. One of the seven listed
subjects lacked a complete five-view FaceStudio landmark replay, leaving six
eligible subjects. The ratio references come from four manual alar/inner-eye
marks triangulated with the released cameras on separate annotation views.
Against those references, re-fused raw FaceStudio MAPE was 9.89%; the AST-only
shape model reached 5.64%, the RealDenseFace-only model 1.86%, and the mixed
model 1.39%. The mixed model improved all six cases; its paired subject
bootstrap change from re-fused raw was -8.50 pp (95% interval [-11.30,
-6.07]). Leaving one annotation camera out produced 16 valid sensitivity
fits, with MAPE 9.29% raw and 1.53% corrected. Those repeated fits are a
reference-sensitivity check, not extra independent subjects.

These six references occupy a narrow ratio range (1.030–1.121), and the mixed
model predictions also shrink into a narrow range (1.042–1.109). A constant
equal to the mean training-target ratio scored 2.76% MAPE on these six cases;
the mixed correction scored 1.39%, so it did better than that simple
population-mean baseline. The narrow held-out ratio range still limits any
claim about personal-shape reconstruction.

The older saved production replay ratio had 6.44% MAPE, while the original
research re-fusion differed from that stored output by 0.0373 on average. A
follow-up close production-settings replay with recomputed quality weights is
reported below; it reduced this discrepancy to 0.0085 on average and showed a
lower corrected ratio error. It remains a six-subject, ratio-only transfer
result, not a dense-surface validation; the held-out Multiface subjects have no matched
metric scan surface score here. Notably, the RealDenseFace-only one-class OOD
gate rejected these Multiface captures even though the mixed correction
improved their ratio references. That gate is therefore a conservative
abstention signal, not a complete rule for deciding where the correction can
help. Runner and results:
`research/run_mixed_shape_correction_multiface.mjs`,
`research/score_mixed_shape_correction_multiface.py`, and
`research-data/realdenseface-shape-correction-multiface-score.json`.

#### Capture-domain gate experiment

Because the learned correction helps on RealDenseFace but hurts on Pan Shot,
I evaluated a capture-appearance gate that chooses raw Face Studio for phone
captures and the learned correction for studio captures. In leave-one-Pan-Shot-
cohort-out tests, the gate classified all 15 scored held-out phone participants
as phone and all 11 complete RealDenseFace validation captures as studio. It
therefore preserved raw Face Studio phone MAPE (13.23% on fresh and 15.36% on
final) while selecting the correction for RealDenseFace (43.03 mm surface
error, versus 44.39 mm raw). Repeating the check after removing image width,
height, and aspect-ratio features retained 100% phone sensitivity in both
cohort directions and zero phone false positives among those 11 studio
captures; the least confident held-out phone probability was 0.768.

This is a small, two-phone-cohort domain check, not evidence that the gate
recognizes every phone or studio capture. Pan Shot capture settings may still
leave other appearance cues that distinguish these cohorts, and the 11 studio
cases are too few to establish a dependable false-route rate. The gate is
therefore an offline research result and is not enabled in the app. Runner and
per-capture results: `research/evaluate_capture_gate_shape_correction.py` and
`research-data/realdenseface-shape-correction-domain-gate.json`.

I then stress-tested the binary phone/studio interpretation on independent
capture systems. The classifier called all five CAFCA subjects phone under
both feature variants. With dimensions removed, it also called the 4DMaja
capture phone. This shows that a low phone probability cannot safely be
interpreted as proof that the RealDenseFace correction is appropriate.
Per-subject results are in
`research-data/realdenseface-shape-correction-crossdataset-gate.json`,
generated by `research/evaluate_capture_gate_crossdataset.py`.

I added the 92-subject 3DWF three-camera cohort to this audit. The binary
phone/studio classifier called 41/92 and 29/92 subjects phone under the two
training folds when image dimensions were included, but called 0/92 phone in
both folds when dimensions were removed. The phone label therefore does not
identify correction support for this unseen rig. The later multi-domain
support gate rejected all 92 3DWF subjects in every applicable fold, although
four subjects (five without dimensions) passed in at least one fold when the
held-out Multiface support cohort changed. This fold instability means 3DWF
must remain unsupported by the correction policy; it is not proof that the
gate will recognize every new capture system. The three-view 3DWF protocol
also differs from the five-view shape-correction training protocol. The n=1
Faro pilot showed the mixed shape corrector worsened geometry (12.47 to 13.70
mm symmetric distance), while Pixel3DMM UV consensus produced a small favorable
change (12.47 to 12.44 mm), described below. Neither result estimates a cohort
effect. Both cross-dataset gate runners include this
cohort now; the multi-domain result is in
`research-data/realdenseface-multiface-supported-domain-gate.json`.

I then applied the UV-consensus correction selected on the other 68 complete
3DWF identities to held-out subject 1's full Face Studio mesh. Against the
same Faro pilot crop, symmetric point-cloud distance moved from 12.472 to
12.435 mm; the held-out Kinect nose-tip label error moved from 0.926 to
0.513 mm. This is consistent with a small favorable point estimate but is one
subject, uses noisy Kinect alignment/labels, and shares the crop limitations
already stated for the Faro pilot. It does not overturn the 22-subject
mouth-corner test, whose paired interval includes zero, or establish a
population surface improvement. Results are in
`research-data/3dwf-faro-scan1-pilot.json`; the complete three-view held-out
benchmark is in `research-data/3dwf-pixel3dmm-uv-consensus-score.json`.

As a fail-safe, I evaluated a one-class RealDenseFace appearance-distance
check using Ledoit-Wolf Mahalanobis distance. The threshold was set to the
95th percentile of leave-one-subject-out distances for the 243 RealDenseFace
training subjects. It accepted all 13 RealDenseFace validation captures and
rejected all 22 Pan Shot captures. It also rejected all 17 independently held
out captures from 3DMDLab (4), 4DMaja (1), CAFCA (5), and Multiface (7).
Removing width, height, and aspect ratio features gave the same accept/reject
counts. This gives a useful conservative abstention signal for Pan Shot and
the tested non-RealDenseFace cohorts, but it does not define a complete
eligibility rule: the later Multiface test found improved ratios on six
subjects that this OOD check rejects. The independent cohorts remain small,
so the distance check is not enabled in the app. Runner and per-subject scores:
`research/evaluate_realdenseface_ood_gate.py` and
`research-data/realdenseface-shape-correction-ood-gate.json`.

#### Multi-domain support-family gate

I revised the eligibility check to represent RealDenseFace and Multiface as
separate supported capture families. Each family has its own Ledoit-Wolf
distance threshold; a capture must be within at least one family and the
balanced phone classifier must not label it phone. Folds held out each entire
Multiface cohort in turn and tested the other Pan Shot cohort; the phone
training cohort and the Multiface test cohort were excluded from fitting.

Across both feature variants (with and without image dimensions), the gate
accepted all 13 RealDenseFace validation captures and all six Multiface cases
with complete reconstructions and reference ratios. It rejected all 22 Pan
Shot captures to the raw path and all 10 additional captures from 3DMDLab (4),
4DMaja (1), and CAFCA (5). In the held-out Multiface cohort with three listed
identities, the one incomplete FaceStudio replay was rejected and both scored
identities were accepted. This resolves the earlier OOD gate's false rejection
of the measured Multiface improvement in these cross-cohort tests.

  The independent dense-scan 3dMDLab transfer check now confirms why those
  captures should abstain: the mixed correction worsened ratio MAPE from 6.82%
  to 16.25% and increased both nose and central-face surface error on all four
  subjects. A RealDenseFace model trained on pairs nearest the same +37-degree
  yaw also failed to transfer there (13.23% ratio MAPE, versus 6.82% raw, and
  worse scan surfaces). Matching nominal pose alone was insufficient. See
  `docs/3DMDLAB_EXTERNAL_SCAN_RESULTS.md` for paired scan metrics and per-subject
  output.

The gate is still a small research evaluation: only two Pan Shot cohorts and
six scored Multiface identities are available, and the Multiface raw-replay
parity caveat remains. It is not enabled in the app. Fold-level probabilities,
domain distances, and routes are in
`research/evaluate_supported_domain_capture_gate.py` and
`research-data/realdenseface-multiface-supported-domain-gate.json`.

  To isolate that replay mismatch for the ratio endpoint, I applied the mixed
  model's multiplicative correction (`mixed corrected ratio / re-fused raw
  ratio`) to each stored Face Studio ratio. This diagnostic lowered MAPE from
  6.44% to 3.63% across the same six subjects (paired change −2.81 percentage
  points, subject-bootstrap 95% CI [−5.92, −0.13]). The result is consistent
  across the three two-subject cohorts (5.24%, 3.56%, and 2.10% MAPE after
  adjustment). It uses the exact stored app measurement as its starting point,
  but it is a ratio-only proxy: it does not reconstruct or validate a corrected
  production mesh. Full paired results are in
  `research-data/realdenseface-shape-correction-multiface-score.json`.

  I then reran the mixed shape correction with current Face Studio photo-mode
  fusion: sharpness-derived view weights, the selected frontal view, orthographic
  fitting, and the Thai profile prior. Sharpness was recomputed from the exact
  frozen capture images using the app's face oval, 160-pixel crop, masked
  Laplacian variance, and quality-to-weight rule. On the six manual-reference
  cases, the directly corrected mesh ratio scored **1.41% MAPE**, versus
  **9.69%** for the current photo-settings production reconstruction (paired
  change −8.28 pp, subject-bootstrap 95% CI [−11.55, −5.45]). The uncorrected
  reconstructed ratios differed from the current production ratios by 0.0085
  on average (maximum 0.0124), so the reproduction is close but not bit-exact;
  Pillow's area resize approximates the browser crop. This is stronger evidence
  than the ratio-multiplier proxy above, but it remains six Multiface identities
  and validates only the measured ratio, not dense whole-face accuracy.
  Reproduction uses `research/prepare_multiface_production_weights.py`,
  `research/run_mixed_shape_correction_multiface.mjs`, and
  `research/score_mixed_shape_correction_multiface.py`.
## Follow-up audit: smartphone-video scan benchmark and staged Stirling sample

The current staged Stirling ESRC files are not a multi-subject scan benchmark.
`research/prepare_stirling_sample.py` explicitly stages the official one-person
example (identity M1000) into two capture-condition rows. The rows reuse the
same identity and the same `M1000_N.obj` scan; they are useful for a paired
capture-condition case study, not held-out-subject reconstruction validation.
The full Stirling database advertises 45 male and 54 female neutral meshes,
but its official site requires a signed license agreement before access.

A newly identified capture-protocol match is Agrawal, Pahuja and Lucey's
*High Accuracy Face Geometry Capture using a Smartphone Video* (WACV 2020).
The paper describes 200 iPhone X video sequences from 100 identities (two
lighting/background conditions each) and high-accuracy Artec Eva scans for 10
subjects recorded immediately after the videos. Its evaluation reports both
accuracy and completion against those scans and a 1.24 mm mean / 0.95 mm
median accuracy for its own multi-view method. Those published numbers are not
comparable to Face Studio's current results because the inputs, mesh coverage,
registration and scoring protocols differ. The paper says the dataset is made
available, but its paper and supplementary material do not provide a verified
download endpoint or access terms. The linked CMU technical-report page also
describes the dataset without listing a download. Therefore this is the best
newly found potential external validation cohort, but it is not yet an
accessible dataset and no download or access request has been attempted.

Sources: [Stirling sample and full-database access](https://pics.stir.ac.uk/ESRC/examples.htm),
[Stirling 3D mesh sets and license terms](https://pics.stir.ac.uk/ESRC/3d_images.htm),
[Agrawal et al. paper](https://openaccess.thecvf.com/content_WACV_2020/papers/Agrawal_High_Accuracy_Face_Geometry_Capture_using_a_Smartphone_Video_WACV_2020_paper.pdf),
[supplementary material](https://openaccess.thecvf.com/content_WACV_2020/supplemental/Agrawal_High_Accuracy_Face_WACV_2020_supplemental.pdf),
[CMU technical-report page](https://publications.ri.cmu.edu/3d-face-geometry-capture-using-monocular-video).

This does not change model selection. It does change the next data step:
verify the Agrawal dataset's actual access route and license before spending
time on another correction trained against studio scans. If that release is
not obtainable, 3DFAW-Video remains the closest known phone-capture scan
benchmark, subject to its EULA eligibility and non-profit research terms.

## External scan cohort follow-up: 3DWF Faro crop audit (23 Dec 2026)

The staged 3DWF release remains the strongest accessible path for increasing external scan count: it contains RGB-D data for 92 people and 88 high-definition Faro scans under CC-BY-NC-SA-4.0. However, the current pipeline has a usable manually cropped Faro face region for only subject 1. The paper describes deriving a face ROI from the frontal RGB bounding box and projected facial landmarks, then reports average minimum distances of 16–23 mm between its low-cost ROI cloud and Faro data. This supports using 3DWF as a coarse geometry source, but it does not provide a verified scan-side face mask or the alar/inner-canthal labels needed for our nose-width ratio.

I tested whether the current top-of-scan crop could scale beyond subject 1. Against the existing manual scan-1 face crop (10,869 points), the old candidate retained 99.85% recall but only 8.89% precision. A 540-setting grid over top-seed quantile, vertical extent and XZ radius selected a crop with 99.97% recall and 8.92% precision. The precision did not improve meaningfully. This is one subject only, so it is a crop-feasibility result, not evidence of cohort-wide mask accuracy. Do not score 88 scan surfaces using this rule.

Next data work should use an independently verified scan-side ROI per subject or a documented camera-to-Faro registration. The low-resolution 2K cloud and five projected landmarks can support sparse nose-tip and mouth-corner diagnostics, but not the full set of nose measurements. Until scan-side regions are validated, keep 3dMDLab as the small independent surface pilot and label 3DWF Faro as not yet ready for population-level surface benchmarking. Reproduce the scan-1 crop experiment with `research/audit_3dwf_face_crop_grid.py`; its grid is `research-data/3dwf-face-crop-grid-scan1.json`.

Sources: [3DWF paper](https://www.mdpi.com/1424-8220/19/5/1103), [official e-cienciaDatos record and license](https://edatos.consorciomadrono.es/dataset.xhtml?persistentId=doi%3A10.21950%2FUBTZOR).

### 3DWF automatic crop registration negative control

I also tested whether trimmed ICP could recover a face registration from the broad top-of-scan candidate despite its low crop precision. On subject 1, the automatic candidate contained 122,024 points and gave a 7.36 mm median residual. That residual was deceptively plausible: its fitted scale mapped the 2K eye distance to 92.60 mm, while the manual-face-crop alignment gave 55.27 mm. Across the five 2K landmarks, the automatic transform differed from the manual reference by 244 mm mean (235 mm median). The automatic result is therefore a wrong local registration despite its modest residual. Do not use residual alone or this crop rule to score the Faro cohort. The only available manual target remains subject 1, so no external population result follows. Reproduce with `research/audit_3dwf_auto_crop_registration_scan1.py`; output is `research-data/3dwf-auto-crop-registration-scan1.json`.

### 3DWF ICP initialization sweep

To check whether the broad-crop failure was just one unlucky axis initialization, I retained all 24 proper rigid-orientation starts. Every start preserved the same crop-derived scale and mapped inter-eye distance (92.60 mm), outside the 40–90 mm sanity interval. The best residual remained 7.36 mm; none approached the manual-crop transform (landmark deviation 244 mm mean for the best-residual start). A plausible residual-based selection among these starts is not available. This confirms that the automatic crop plus current ICP initialization is not ready for cohort scoring; the next approach needs a face-specific location/scale cue before registration. This is still a single-subject negative control. Reproduce with `research/audit_3dwf_registration_start_selection_scan1.py`; output is `research-data/3dwf-registration-start-selection-scan1.json`.

### 3DWF FPFH/RANSAC global registration negative control

I tested Open3D FPFH feature matching with RANSAC on the broad scan-1 crop, using a 55 mm IOD scale initialization from the 2K point cloud, followed by local point-to-point ICP. The algorithm reported RANSAC fitness 0.730 / 6.85 mm inlier RMSE and post-ICP fitness 0.999 / 5.84 mm RMSE. Despite these apparently strong local scores, the five mapped landmarks were 485 mm mean (491 mm median) from the manual-crop alignment. This is another false-good registration caused by an ambiguous target region. The IOD is 55 mm by construction from the scale prior, so it is not an independent accuracy check. FPFH plus RANSAC does not rescue the 3DWF crop problem. The E57 contains XYZ only in the staged scan, so RGB matching is unavailable from these files. Reproduce with `research/audit_3dwf_fpfh_global_registration_scan1.py`; results are in `research-data/3dwf-fpfh-global-registration-scan1.json`.

## Application mesh and measurement export linkage

The studio exposes both an ASCII PLY mesh export and a JSON ratio/measurement export. I checked the live export call sites and found that the ratios were already computed from `result.positions`, but the JSON descriptor was built from the original `model.positions`. The metadata therefore described the pre-edit geometry even when the saved ratios described the edited geometry. The export now builds its JSON geometry descriptor from the exact `result.positions` array sent to the PLY exporter, names `face-studio-mesh.ply` as its paired mesh, and writes a shared deterministic FNV-1a 64-bit geometry fingerprint into both files. Both exports use centimetres. The fingerprint is for pairing and accidental mismatch detection, not cryptographic integrity. This fixes provenance linkage for one user-triggered export pair; it does not establish measurement accuracy against 3D ground truth. Next, add a round-trip verifier that parses the PLY, recomputes the fingerprint and measurements, and compares them with the JSON.

## Nasal-weighted reprojection ablation (23 Dec 2026)

The 48-setting fit ablation trained/selects on 232 RealDenseFace-Ava256 training identities and froze before its 11-subject validation. The objective jointly considered whole-face and 12-nose-point corresponding-vertex error, width/IWD APE, nose-length APE, and nasal-height APE. The selected nasal observation weight was zero; the tested hypothesis that an extra reprojection emphasis on a four-ring nasal patch would improve the mesh was not supported. The selected general five-view fit improved fixed-anchor whole-face error by 0.078 mm and 12-point nose error by 0.135 mm versus raw Face Studio (paired subject-bootstrap 95% CIs [−0.125, −0.027] and [−0.235, −0.039]). Width/IWD MAPE improved 1.24 percentage points but its CI crossed zero; nose-length APE regressed 0.69 points (CI [+0.18, +1.17]) and nasal-height APE improved 0.61 points (CI [−1.19, −0.08]). This is a mixed result, not a joint nose-accuracy win. Against mapped UVFaceFusion, the 11-subject point means favored the candidate on whole-face, 12-point nose, ratio and nose-length error; nasal-height CI crossed zero. It remains a five-calibrated-view RealDenseFace experiment and does not establish casual-phone or external-scan performance. Reproduction and all candidate summaries: `research/experiment_realdenseface_nasal_weighted_reprojection.py` and `research-data/realdenseface-nasal-weighted-reprojection.json`.

Access update: REALY's official instructions require the Headspace/LYHM agreement to obtain its 100-scan benchmark archive. UEA's official page describes Artec Eva scan ground truth and paired five-direction photos, but requires a PI/faculty-endorsed academic data-use agreement. Neither dataset is locally accessible for this run, so neither is counted as an available test cohort. Sources: [REALY access instructions](https://github.com/czh-98/REALY), [UEA dataset and access terms](https://uea3dfaces.wordpress.com/).

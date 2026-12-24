# Pixel3DMM normal predictor pilot

## Question

Can the released Pixel3DMM FLAME-space normal predictor run in the current
Face Studio research environment, on the exact benchmark crop already used for
the UV-prior smoke check?

## Reproducible setup

- Input: `research-data/dense-benchmark/uvfacefusion/all/input/001_0.png`,
  converted to RGB and resized to 512 x 512. This is a Face Studio benchmark
  render, not a real photograph; visual inspection shows the low-detail
  generated mesh appearance.
- Model: official Pixel3DMM normal checkpoint at
  `research-data/pixel3dmm/pretrained_weights/normals.ckpt`.
- GPU environment: `research-data/dense-cuda-build-venv`.
- Inference: official `p3dmm_system` checkpoint loader and network, with an
  all-ones mask, no gradients, and the model in evaluation mode.
- Command: `research-data/dense-cuda-build-venv/Scripts/python.exe
  research/run_pixel3dmm_normals_smoke.py`.
- Checkpoint size: 1,469,022,184 bytes.
- SHA-256:
  `e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da`.

## Result

Inference completed and returned `normals` with shape `[1, 1, 3, 512, 512]`.
The saved visual check is `research-data/pixel3dmm-normals-smoke.png`; the
machine-readable record is `research-data/pixel3dmm-normals-smoke.json`.
Predicted vector-length statistics before normalization were mean 0.8208,
5th percentile 0.6534, and 95th percentile 1.0021. The inference log notes
missing/unexpected FLAME-related keys under `strict=False`; this pilot uses the
normal prediction network only, not a FLAME fitting stage.

## Interpretation and limits

This verifies that the official normal checkpoint is available, loads, and
produces a normal map on the local GPU. It does **not** show that the normals
improve mesh geometry, nose shape, or measurement accuracy. A normal map is
not itself a metric 3D surface: turning it into geometry needs camera/scale
information, integration or a parametric surface fit, masks, and a controlled
comparison with registered 3D ground truth. The all-ones mask and one crop are
only a smoke input; they do not reproduce the full Pixel3DMM preprocessing and
tracking pipeline. Because the crop is a Face Studio render, it is not a
real-photo generalization sample either.

The upstream Pixel3DMM tracker calls for FLAME2023 assets that require separate
licensed access. Thus a full paper-pipeline reproduction remains incomplete.
Do not add this pilot to accuracy tables or claim a SOTA result from it.

## Literature finding and next use

The Pixel3DMM paper provides a credible reason to test dense normals as a
geometric cue: its method predicts pixel-aligned normals and UV coordinates,
then jointly fits FLAME with normal, UV-derived 2D-vertex, landmark, and
regularization terms. It reports over 15% lower L2-Chamfer error than its
strongest baselines for posed geometry on its own NeRSemble benchmark. That
number is not comparable with Face Studio's AST-Face or RealDenseFace results.
The paper's normal supervision uses NPHM and FaceScape; Ava256 is used only for
UV supervision because its geometry is not high fidelity. The published normal
map is in FLAME coordinates, so a normal-only research ablation may be useful
with scan targets already registered to FLAME, but only after the image crop,
camera transform, visibility, and normal orientation are verified. The full
Pixel3DMM result also depends on UV correspondences and FLAME fitting; it cannot
be attributed to the normal map alone.

This points to a more informative next experiment than more contour-loss
weight sweeps: sample the released normal predictions at calibrated visible
scan projections, transform them into the registered-scan frame, and test a
normal-alignment auxiliary term against the matched dense-pointmap control.
First verify the normal coordinate transform on known camera/scan renders and
check crop consistency. Keep the 11-subject RealDenseFace validation cohort as
development evidence only; a frozen result needs a separate scan cohort.
The bundled PIPNet cropper also lacks its `FaceBoxesV2.pth` and landmark-model
weights, so exact official preprocessing is not currently runnable from the
checked-in assets.

## RealDenseFace normal-prior diagnostic

The official normal checkpoint was run on the exact existing 512×512 RGB
crops for the 232 training and 11 validation identities used by the two-view
mesh corrector (1,160 train and 55 validation views). The predictor received
an all-ones mask; no scan mask or normal label was supplied at inference.
Predictions were area-downsampled to 128×128 and renormalized. All outputs were
finite and unit length to numerical precision. The compressed cache is
`research-data/pixel3dmm-realdenseface-normals-128.npz`; the contact sheet is
`research-data/pixel3dmm-realdenseface-normal-pilot-contact.png`.

For a scan-normal diagnostic, the primary target normals were rotated into the
Face Studio mesh frame using a per-subject global alignment from four
scan-defined eye anchors. A single orthogonal channel-frame map was fit on 16
deterministic training identities and scored on the 11 validation identities.
Subject-macro mean angular error was 39.27° (95% subject-bootstrap CI
34.59°–44.59°; 55 views across 11 subjects). This is a normal-map score, not
a mesh or facial-measurement score; the channel-map fit uses scan labels from
training identities and is not part of Pixel3DMM. An earlier 54-view run gave
37.87°; it omitted one scan-valid view and is superseded by the 55-view result.

As a sensitivity check, converting target normals with per-view PnP rotations
gave 35.29° (CI 31.88°–39.26°), while omitting pose gave 44.87°. However, the
PnP rotations differed from rotations implied by scan-anchor alignment and the
calibrated cameras by 18.76° on average (54 validation views; median 19.29°).
Thus the PnP score is not a reliable substitute for the primary alignment.
This pose-frame uncertainty means the score is not yet a clean verdict on
Pixel3DMM's normal quality. It does show that direct channel comparison is
invalid and that the frame/pose mapping must be resolved before a mesh
ablation. Compare against local scan-trained normal predictors only after the
same input, frame conversion, valid pixels, and resolution are used.

Reproduce cache generation and evaluation with:

```powershell
research-data/dense-cuda-build-venv/Scripts/python.exe research/cache_pixel3dmm_realdenseface_normals.py --split all --batch-size 2
research-data/dense-cuda-build-venv/Scripts/python.exe research/evaluate_pixel3dmm_normals_realdenseface.py
```

The exact per-subject and per-view diagnostic is in
`research-data/pixel3dmm-realdenseface-normal-eval.json`.

## Matched generic-DINO normal comparison

Both predictors were scored at 128x128 on the same 11 development identities
and 55 scan-valid views, with the same four-eye-anchor target frame and
valid-pixel mask. The generic-DINO decoder was trained on the 232-person
RealDenseFace training split. Pixel3DMM's global channel-frame rotation was
fit using 16 of those training identities. This is not an equal-training
comparison: the generic decoder has direct scan-normal supervision, while the
released Pixel3DMM predictor was trained for its FLAME-coordinate prior and
receives only a small fitted frame map here.

| Predictor | Subject-macro angular error | 95% subject-bootstrap CI |
|---|---:|---:|
| Pixel3DMM released normals | 39.27° | 34.65°–44.56° |
| Generic DINO plus scan-trained decoder | **11.75°** | 10.28°–13.82° |

The paired Pixel3DMM-minus-generic difference is +27.52° (95% CI +22.72° to
+33.04°); Pixel3DMM was worse on all 11 identities. This argues against
directly using the released normal map in this coordinate-conversion setup.
It does not establish mesh accuracy: the values measure normal alignment only,
and the validation subjects were reused in prior development. The result
supports prioritizing the scan-trained cross-view normal decoder for the next
frozen mesh-refinement comparison, with separate scans required before
claiming generalization. The comparison is intentionally an in-domain
development reference, not a fair public-baseline ranking: the DINO decoder
was trained directly on RealDenseFace scan normals, while Pixel3DMM predicts
FLAME-space priors and receives only a fitted frame map. The loss may reflect
domain and coordinate conversion, not simply model capacity.

Reproduce with
`research-data/dense-cuda-build-venv/Scripts/python.exe research/compare_pixel3dmm_normals_to_generic_dinov2.py`.
The full per-subject result is
`research-data/pixel3dmm-vs-generic-dinov2-normal-128.json`.

## Mesh-level follow-up and decision

The local generic-DINO normal decoder was also used in a scan-backed mesh
optimizer with RGB-derived masks, displacement and smoothness penalties, and
final triangle-orientation projection. On the reused 11-subject validation
cohort, whole-scan error was effectively unchanged (+0.010 mm; 95% CI
[-0.248,+0.263]), while face-region error improved by 1.966 mm (CI
[-2.214,-1.720]). The mesh-derived nose-width/inner-eye ratio MAPE worsened
from 15.087% to 22.151%; UVFaceFusion was 7.823% and VGGTFace was 12.932%.
Alar-width, nose-length and nasal-height errors also increased. This rejects
unconstrained normal-guided optimization as a joint mesh-and-nose-measurement
improvement, despite its better face-region surface score. Full results and
configuration are in `docs/RESEARCH_COMPLETION_AUDIT.md` and
`research-data/skullptor-normal-estimator/normal-guided-mesh-validation-generic-dinov2-area-guard.json`.

The next candidate is a training-fold-selected low-dimensional nasal residual
that uses the normal-refined mesh as a proposal but is supervised jointly by
scan-derived nose surface distance, alar width, nose length, nasal height,
tip projection, mesh-derived ratio, and whole-face/topology guards. The
currently reused RealDenseFace validation identities and 3dMDLab pilot can
support development only; a new scan cohort is required for a confirmatory
win. Do not select a method from normal angular error or one ratio alone.

## Upstream references

- [Pixel3DMM paper and project](https://simongiebenhain.github.io/pixel3dmm/)
- [Official repository](https://github.com/SimonGiebenhain/pixel3dmm)
- [Released normals checkpoint and license metadata](https://huggingface.co/alexnasa/pixel3dmm/blob/main/normals.ckpt)

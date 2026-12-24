# Mesh and ratio research update — 2026-12-23

## What the system outputs

Face Studio already emits a 468-vertex triangular face mesh and computes its
facial measurements from those same 3D positions. The application path is
`src/reconstruct/reconstruct.ts` → `fuseShape` and `src/analysis/metrics.ts`.
This means the reported mesh and its ratios are coupled: a proposed mesh
correction can be scored both as geometry and as measurements. A standalone
ratio calibration is not a mesh improvement.

Research runners also save full vertex arrays and triangle connectivity, and
their score artifacts include geometric error and ratio measurements. The
RealDenseFace shape-correction predictions are in
`research-data/realdenseface-shape-correction-predictions.json`; the paired
mesh and ratio evaluation is reproduced by
`research/score_realdenseface_shape_correction_surface.py`.

## Current scan-ground-truth evidence

The strongest directly matched external baseline in the staged
RealDenseFace-Ava256 five-view experiment remains UVFaceFusion. On the 11
complete Face Studio validation subjects, its nose-width / inner-eye-distance
ratio MAPE is 7.823%, versus 8.21% for the AST-trained ratio-selected shape
correction and 15.09% for uncorrected Face Studio. The correction improves
Face Studio but does not beat UVFaceFusion; its difference from UVFaceFusion
has a wide interval crossing zero. UVFaceFusion is not better on every metric
or every dataset, so this is a cohort-specific ranking, not a universal one.

The best same-domain supervised Face Studio correction reached 11.752% ratio
MAPE and 43.027 mm symmetric fixed-anchor surface error. Two subsequent
training-only hypotheses failed to establish gains on the 11 held-out scans:

| Experiment | Fixed-anchor surface | Ratio MAPE | Outcome |
|---|---:|---:|---|
| Coordinate-only correction | 43.027 mm | 11.752% | Control |
| Per-vertex spatial shrinkage | 42.959 mm | 11.992% | Surface delta CI crosses zero; ratio worsens |
| Five-view omission uncertainty | 43.017 mm | 11.600% | Both deltas versus control have CIs crossing zero |
| UVFaceFusion | 43.543 mm | 7.823% | Better ratio point estimate; surface comparison uncertain |

These numbers come from an 11-subject validation set and automatic
scan-to-atlas endpoint transfer. They are useful hypothesis tests, not a
publication-grade broad superiority claim. In particular, the ratio reference
is not manually marked clinical ground truth, and a single ratio cannot stand
in for nose length or whole-face fidelity.

## Literature check and implications

- TEMPEH predicts dense-correspondence heads from calibrated multi-view
  images. Its central transferable idea is camera-aware, surface-visibility-
  aware feature fusion followed by local geometric refinement. Its paper
  reports results on a controlled calibrated capture rig, so the numbers do
  not transfer to Face Studio's casual photos. The official project is at
  [TEMPEH](https://github.com/TimoBolkart/TEMPEH).
- MOCHI is a recent registration-free dense multi-view capture method with an
  additional test-time optimization pass. The official implementation says it
  needs the license-restricted FLAME head model and FaMoS preparation. That
  makes it a relevant method to reproduce if authorized assets and suitable
  camera inputs are available, but not a ready fair baseline for the current
  photos. See the [CVPR 2026 paper](https://arxiv.org/abs/2605.01450) and
  [official implementation](https://github.com/filby89/mochi).
- Pixel3DMM predicts per-pixel geometric cues and fits a 3DMM from a single
  image. It supports testing dense screen-space evidence, but its published
  benchmark does not directly measure our scan-defined nasal lengths, widths,
  or phone-photo ratios. See the [ICLR 2026 paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/527dad0b9159805289906d5740a0bdd3-Abstract-Conference.html).

The most defensible next hypothesis is therefore a visibility-aware
multi-view geometric fit that uses dense image-to-surface evidence to update
the mesh, then derives all distances and ratios from that final mesh. This is
more promising than adding more fused-shape-only predictors, because the two
latest shape-only correction cues did not generalize to the held-out scans.
It must first be tested in a setting with known or estimable cameras; the
scanner images provide that controlled test, while casual-phone transfer must
be a separate evaluation.

## Next experiment and falsification

1. Freeze the 232 complete official RealDenseFace training subjects and keep
   the 11 complete validation subjects out of method and hyperparameter
   selection.
2. Build per-view dense correspondence observations with visibility masks and
   reprojection residuals. Compare (a) current fused mesh, (b) fused mesh plus
   dense evidence without visibility, and (c) the same fit with visibility-
   and confidence-weighted evidence. Keep model capacity and camera
   assumptions matched.
3. Fit a single mesh per subject across views. Derive alar width, inner-eye
   distance, nose length (nasion to pronasale), nasal height (nasion to
   subnasale), and any ratios from that mesh.
4. Report fixed-anchor symmetric surface error, nose-region surface error,
   per-measurement MAE, ratio MAPE, per-subject paired differences and
   bootstrap intervals. Also export PLY (positions plus faces) and JSON
   measurements from each frozen candidate.
5. Reject the idea if it fails to improve held-out geometry without materially
   damaging nose-width or nose-length accuracy, or if the gain depends on
   alignment that absorbs the corrected error.

The immediate competitive gap is still explicit: no current experiment
establishes better joint mesh and ratio accuracy than the strongest matched
baseline. The goal remains open.

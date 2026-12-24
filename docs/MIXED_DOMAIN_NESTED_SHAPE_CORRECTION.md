# Nested mixed-domain shape correction

## Goal

The RealDenseFace-trained image-conditioned corrector failed on AST-Face,
which the image-domain audit identified as out of distribution. This
experiment tests whether a small scan-supervised identity-shape correction,
trained on both available paired cohorts, can learn a correction that
generalizes to unseen subjects in both domains.

## Method and split

For AST-Face, the input is the exact five-view Face Studio fusion reconstructed
from the saved five-view landmark replay; the target is that identity's
registered mesh. Image hashes were checked against the frozen UVFaceFusion
input manifest. For RealDenseFace, the input and corresponding scan-derived
shape targets come from the existing 232-identity training split. The model is
the research PCA identity-shape correction in
`src/research/singleImageCorrection.ts`; it maps a fused five-view shape to a
registered target shape.

The experiment uses five outer folds, stratified independently within each
dataset. An identity is held out in exactly one outer fold. Rank (10, 20, 30,
50) and ridge penalty (0.1, 1, 10) are selected inside each outer training
partition using four subject-held-out inner folds and an equal-weight mean of
the AST and RealDenseFace whole-vertex errors. Each outer test fold is scored
only after selection. Rank 50 and penalty 1 were selected in all five outer
folds. The 11-identity official RealDenseFace validation split was excluded
from fitting and selection, then evaluated using the final model trained on
all 328 training identities.

## Results

| Evaluation cohort | Subjects | Baseline whole-vertex MAE | Corrected MAE | Paired change (95% CI) | Improved subjects |
|---|---:|---:|---:|---:|---:|
| AST-Face nested outer folds | 96 | 6.304 mm | 2.490 mm | -3.814 mm [-3.893, -3.733] | 96/96 |
| RealDenseFace nested outer folds | 232 | 7.852 mm | 3.580 mm | -4.272 mm [-4.424, -4.116] | 231/232 |
| RealDenseFace official validation | 11 | 8.167 mm | 3.588 mm | -4.579 mm [-5.314, -3.826] | 11/11 |

For the 12-point nose region, nested AST error fell from 6.930 to 1.858 mm
(change -5.072 mm, 95% CI [-5.213, -4.930], all 96 improved). Nested
RealDenseFace error fell from 4.279 to 1.980 mm (change -2.299 mm, CI
[-2.418, -2.177], 228/232 improved). On the 11-identity RealDenseFace
validation split, nose error fell from 4.618 to 2.086 mm (change -2.532 mm,
CI [-2.819, -2.230], all 11 improved).

## Mesh-validity guard and scan-surface check

The full correction is not safe to export directly: a topology audit on the
11 validation meshes found 179 orientation reversals and 37 triangles with
area below 5% of their input area. I added a scan-free guard that, for each
mesh, searches 201 blend values from correction to raw input and chooses the
largest correction that preserves every triangle orientation and keeps every
triangle area ratio in [0.1, 10]. The scan is used only in the later score.

The mean selected blend was 0.636 (range 0.32 to 0.88). The guard left zero
reversals and no area ratios outside [0.1, 10] on all 11 validation meshes.
After the same four-anchor alignment and symmetric 20k-sample Chamfer
protocol, whole-surface error was 43.38 mm versus 44.39 mm for raw
Face Studio (paired change -1.01 mm, 95% CI [-1.20, -0.83], all 11 better).
Face-region error was 14.71 versus 16.93 mm (change -2.22 mm, CI [-2.51,
-1.90], all 11 better). Ratio MAPE was 11.82% versus 14.95% (change -3.13
percentage points, CI [-4.36, -1.80], 10/11 better). Direct whole-vertex
error also remained lower by 3.67 mm (CI [-4.24, -3.08], all 11 better).

The topology guard uses only the input and proposed mesh. Its per-case blend
was not selected using scan accuracy. These results support the guarded
version on this reused 11-person validation set, but do not establish transfer
to phone captures; earlier unguarded mixed-model transfer to the four
two-view 3dMDLab subjects regressed. The guard audit is reproducible with:

```powershell
python research/audit_mixed_correction_topology_guard.py
```

It writes `research-data/realdenseface-shape-correction-mixed-topology-guard.json`.

### UVFaceFusion-ratio hybrid

As a measurement-specific extension, I applied the same-input UVFaceFusion
alar-width/IOD prediction to each topology-guarded mixed mesh using the frozen
local Gaussian alar warp. The geometry-only topology guard was reapplied after
the warp; it accepted the full warp (alpha 1.0) on all 11 validation meshes,
with no reversals and triangle area ratios from 0.1001 to 3.3445.

The hybrid reached **42.79 mm whole-surface error** and **14.24 mm
face-region error**, compared with 44.39 and 16.93 mm for raw Face Studio.
Paired changes were -1.60 mm whole-surface (95% CI [-2.01, -1.24], all 11
better) and -2.68 mm face-region (CI [-3.14, -2.24], all 11 better). It also
scored 0.75 mm lower whole-surface error than UVFaceFusion's 43.54 mm (CI
[-1.39, -0.13], 8/11 better) under the same four-anchor alignment and
symmetric sampled Chamfer protocol. Direct whole-vertex error remained 3.67
mm below raw Face Studio (CI [-4.25, -3.08], all 11 better).

Its ratio MAPE was 7.823%, equal to UVFaceFusion by construction because the
UVFaceFusion ratio is the warp target. This is a promising geometry-plus-
measurement Pareto candidate on the reused RealDenseFace validation set; it
does not show an independent ratio advantage or establish phone transfer. The
same ratio target may itself carry error. The audit script reports the hybrid
and topology checks in the same output JSON.

These are direct corresponding-vertex MAEs in each cohort's saved frame and
target protocol. They are not directly comparable with AST results elsewhere
in the project that apply seven-point rigid alignment, or with surface
Chamfer metrics. RealDenseFace targets are scan-derived anchor-corrected
closest-surface targets, not manually annotated anatomical truth.

## Interpretation and limits

This is a substantial held-out improvement for a low-capacity shape correction
on these two paired data domains. It addresses the domain shift seen in the
previous RealDenseFace-only transfer by including AST training identities
while keeping each evaluated identity out of its model fit. It does not show
accuracy on ordinary phone photos, does not compare against all frontier
models under a matched protocol, and does not establish state-of-the-art
performance. AST-Face and the RealDenseFace validation split have prior project
use, so both remain exploratory rather than pristine final tests. The method
is research-only and no production reconstruction path was changed.

## Reproduction

```powershell
node research/train_mixed_domain_shape_correction_nested.mjs
```

The script writes detailed subject-level predictions, outer folds, selected
hyperparameters, paired bootstrap intervals and the separate RealDenseFace
validation result to
`research-data/realdenseface-shape-correction-mixed-nested.json`.

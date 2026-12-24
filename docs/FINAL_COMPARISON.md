# Face Studio five-photo ratio benchmark: corrected comparison

This is the current auditable comparison after rerunning the official dense
models and correcting the local-blend method mismatch. All reported values are
from executed outputs; no published number is substituted for a local result.

## Same-input official benchmark

Both official models received the same frozen five-photo AST-Face manifest.
Each completed all 97 subjects with zero inference errors.

| Method | Source | Dataset | Subjects | MAPE | Difference vs same-frame Face Studio |
|---|---|---|---:|---:|---:|
| Face Studio replay | Original implementation | AST-Face | 96 complete replays | 14.2141% | reference |
| UVFaceFusion | Official model output | AST-Face | 97 | 6.5587% | −7.6487 pp on the 96 matched subjects |
| VGGTFace | Official model output | AST-Face | 97 | 27.1536% | +13.1287 pp on the 96 matched subjects |
| UVFaceFusion + fold calibration | Training-fold multiplier | AST-Face | 96 matched | 3.2115% | −11.0027 pp |
| VGGTFace + fold calibration | Training-fold multiplier | AST-Face | 96 matched | 10.4871% | −3.7271 pp |

The calibration rows are fitted variants, not raw official-model results.

On the 96-subject intersection with the exact-frame Face Studio replay,
paired bootstrap intervals for the MAPE difference were UVFaceFusion
**−7.65 percentage points [−9.13, −6.14]** and VGGTFace **+13.13 points
[+10.57, +16.03]** versus Face Studio. Fold-calibrated UVFaceFusion was
**−11.00 points [−12.03, −9.95]**. Fold-calibrated VGGTFace was **−3.73
points [−7.67, +1.34]**, so that apparent gain is not statistically confirmed.
The fixed-seed report is `research-data/dense-benchmark/statistical-report.json`.

The same-input runtime audit recorded approximately **2,339.8 seconds total
(24.37 s/subject)** for UVFaceFusion and **1,235.9 seconds total (12.87
s/subject)** for VGGTFace, including preprocessing and inference logs. Runtime
values are included in `research-data/final-comparison-table.csv`.

## Pan Shot transfer benchmark

The production baseline and every correction below use the same nine eligible
Pan Shot subjects and the same ratio reference intervals.

| Method | Source | MAPE | Difference vs original |
|---|---|---:|---:|
| Original Face Studio | Production replay | 16.3379% | reference |
| Photo settings | Production replay | 15.3511% | −0.9868 pp |
| Exact local-nose + spread-eye | Fair corrected comparison | 16.4796% | +0.1417 pp |
| Mixed-domain correction | AST + real-photo head | 20.0217% | +3.6838 pp |
| Yaw-ordered endpoint head | Learned 3-D endpoint correction | 14.7420% | −1.5959 pp nominally |
| Compact symmetry endpoint head | Low-dimensional ablation | 17.0384% | +0.7005 pp |
| Online endpoint bundle | Label-free reprojection refinement | 27.9974% | +11.6595 pp |
| Calibrated UVFaceFusion | AST-Face calibration | 22.7893% | +6.4514 pp |

### Phone correction strategy with whole capture cohorts held out

The phone correction strategy was rechecked with a stricter split: fit an
intercept offset on one Pan Shot capture cohort (with the fixed scan cohort)
and score the other entire cohort. The offset weight was selected using
source-cohort subject-held-out predictions only. Pooled over both directions,
the raw Face Studio ratio was **15.09% MAPE** across 15 held-out subjects;
the strategy reached **11.36%**. Final-to-fresh changed 13.64% to 10.94%
(n=6), and fresh-to-final changed 16.06% to 11.63% (n=9). Both
reference-interval paired confidence intervals still cross zero, so this is
promising transfer evidence rather than a statistically confirmed win. The
machine-readable per-subject output is
`research-data/phone-transfer-current.json`, produced by
`research/score_app_native_phone_transfer.py`.

This strategy-level result is not a blind evaluation of the frozen TypeScript
multiplier: that multiplier was fit using all 15 Pan Shot subjects. A new
independent phone cohort is still needed to validate the frozen runtime
candidate. The route leaves non-phone captures raw, and the result does not
establish that Face Studio beats UVFaceFusion on AST-Face or other capture
domains.

### Captured-photo crop correction against UVFaceFusion

The earlier AST crop model used pixels rendered from registered ground-truth
meshes, which are unavailable at inference. I replaced those features with
640 grayscale values sampled from 8x8 nose and eye patches in the five
original captured PNGs. A ridge model predicts a log-ratio correction, with
regularization selected inside each outer subject fold.

On 94 complete AST-Face replays, nested subject-held-out MAPE was **3.80%**
(alternate fold seed: **3.74%**). UVFaceFusion scored **6.56%** on those same
94 subjects. The paired crop-model improvement was **2.76 percentage points**
(95% subject-bootstrap interval **1.93 to 3.57 points**). The AST raw
Face Studio replay on this current 94-subject intersection was 12.96%.

The AST-trained correction alone does not transfer consistently. It changed
raw MAPE from **16.06% to 23.82%** on Pan Shot final (n=9), from **13.64% to
19.60%** on Pan Shot fresh (n=6), and from **2.79% to 7.99%** on Multiface
holdout (n=2). It improved Multiface fresh-v2, but worsened the other three
Multiface groups. A feature-support gate at standardized crop distance 2.0
accepted all 94 AST rows (outer-fold maximum 1.63) and abstained on all 15
Pan Shot rows (minimum 2.89) and all eight subjects in the four Multiface
groups (minimum 7.74). Further browser support checks abstained on 11
RealDenseFace, one Stirling, two CaFCA and one 4DMaja capture as well. In
total, the gate accepted 94 AST rows and abstained on all 38 out-of-domain
captures checked; the additional 15 have support-distance evidence only, not
accuracy scores. This preserves raw ratios in these pilots, but is not
evidence of phone-domain accuracy or of gate reliability across broader
devices and populations.

Browser candidate output and raw features are in the
`face-studio-production-crop-model.json` files under the corresponding
dataset folders. Aggregate and per-subject scoring is in
`research-data/capture-image-crop-correction.json`; the scorer is
`research/score_capture_image_crop_correction.py`. The fitted model and
correction run only in the research study path pending a larger independent
in-support cohort.

### Nested photo-crop plus UVFaceFusion blend (negative result)

On the same 94 AST-Face subjects, I added the raw UVFaceFusion-to-Face-Studio
log-ratio offset to the captured-photo crop features. The five outer subject
folds held out every test subject from ridge fitting; ridge strength was
selected in four inner subject folds, and UV scalar calibration was fit only
inside each outer training split.

| Method | MAPE |
|---|---:|
| Photo crop correction | **3.805%** |
| UVFaceFusion raw | 6.560% |
| UVFaceFusion fold calibration | **3.177%** |
| Photo + UV nested blend | 4.069% |

The blend was 0.264 pp worse than the crop model (paired 95% CI [-0.090,
0.646]) and 0.892 pp worse than calibrated UVFaceFusion ([+0.320, +1.480]).
The added UV ratio did not supply useful complementary signal to the crop
model under this protocol. The result concerns a scalar ratio only; it does
not indicate mesh surface accuracy. Reproduce with
`research/score_uv_crop_ratio_blend.py` and
`research-data/uv-crop-ratio-blend.json`.

### Multi-expert crop bank

I also fitted a studio expert jointly on the 94 AST-Face cases and 235
RealDenseFace train cases. Its selected ridge penalty was fixed from a
four-fold training-only CV. It scored **8.75%** on the 11 usable RealDenseFace
validation rows, down from **11.14%** raw. UVFaceFusion scored **8.04%** on
the same 11; the crop model's difference was **+0.71 pp** with a paired
bootstrap interval of **[-1.86, +3.20] pp**. The independent validation does
not show a confirmed win over UVFaceFusion.

The browser expert bank now chooses among the phone intercept, AST crop ridge,
and combined studio crop ridge, then falls back to raw outside feature
support. AST's expert has the 3.80% nested held-out estimate above. The studio
expert improved the three supported Multiface groups: holdout **2.79% to
1.96%**, expansion **5.13% to 1.77%**, and fresh-v2 **8.08% to 7.04%**. It
abstained on fresh-v1, where the 2-subject raw result was 23.30%.

The phone expert's frozen multiplier used all 15 Pan Shot subjects, so its
browser scores on those subjects are in-sample. The separate whole-capture
cohort strategy evaluation remains the valid phone transfer estimate:
**15.09% to 11.36%** across 15 held-out subjects, with confidence intervals
crossing zero. Model-bank outputs are in the per-dataset
`face-studio-production-expert-bank.json` files; the fitted studio bank
results are in `research-data/combined-capture-image-crop-correction.json`.
The browser route is research-only and needs a new independent phone cohort
before deployment claims.

I then compared the validation-appropriate expert predictions directly with
the official UVFaceFusion meshes. A verifier checked the input PNG hashes
before calculating each same-subject comparison. Candidate scores below use
AST subject-held-out predictions, the separate RealDenseFace validation set,
the external Multiface groups, and whole-cohort-held-out Pan Shot corrections.

| Cohort | Subjects | Expert-bank MAPE | UVFaceFusion MAPE | Expert minus UV (95% paired CI, pp) |
|---|---:|---:|---:|---:|
| AST-Face | 94 | **3.80%** | 6.56% | **−2.76** [−3.58, −1.93] |
| RealDenseFace validation | 11 | 8.75% | **8.04%** | +0.71 [−1.86, +3.21] |
| Multiface holdout | 2 | **1.96%** | 7.99% | −6.03 |
| Multiface expansion | 2 | **1.77%** | 8.66% | −6.90 |
| Multiface fresh-v1 | 2 | 23.30% | 30.35% | −7.05 |
| Multiface fresh-v2 | 2 | **7.04%** | 8.64% | −1.60 [−8.35, +5.14] |
| Pan Shot final | 9 | **11.63%** | 27.91% | **−16.29** [−19.60, −11.65] |
| Pan Shot fresh | 6 | **10.94%** | 24.45% | **−13.50** [−19.30, −3.79] |

The independent AST and Pan Shot comparisons support real accuracy gains over
UVFaceFusion under the tested protocols. RealDenseFace is close but does not
show a confirmed win. Multiface rows are only two subjects per group. The
machine-readable paired comparison is
`research-data/capture-expert-bank-vs-uvfacefusion.json`, generated by
`research/compare_capture_expert_bank_uvfacefusion.py`.

The yaw-ordered head's interval-sampled change versus original is **−0.37 pp**
with a 95% interval of **−5.19 to +4.56 pp**, so it is not a confirmed
improvement. Its transfer is mixed: 4DMaja 10.35%, Stirling 14.81%, and CaFCA
65.16%.

### Held-out real-scan endpoint audit

The endpoint head was also evaluated on nine independent Multiface real-scan
rows with leave-one-subject-out training. Against the raw UVFaceFusion ratio,
the fixed ridge grid's 0.01 setting reduced MAPE from **13.12% to 6.47%**
(-6.65 pp), with a paired bootstrap interval of **[-10.12, -3.53] pp** and a
sign-flip p-value of **0.0038**. This is evidence that scan-supervised endpoint
correction can repair the UV readout on its training domain. It does **not**
establish real-phone deployment accuracy: the same family still scored 18.97%
on Pan Shot and did not beat the 16.34% Face Studio baseline. The complete
leave-one-subject-out output is `research-data/endpoint-real-holdout.json` and
the runner is `research/score_endpoint_real_holdout.py`.

### Pairwise cross-view drift ablation

To test whether pooling residuals was hiding left/right drift, the new
pairwise head keeps yaw-ordered view residuals and adds mirrored-view sums and
differences. It reached **15.23%** nominal MAPE on Pan Shot, versus **16.34%**
for original Face Studio and **15.69%** for the earlier set-invariant head.
However, interval-sampled change versus Face Studio was **−0.22 pp** with a
95% interval of **[−4.98, +4.62] pp**. It is therefore a promising ablation,
not a confirmed improvement. Its output is
`research-data/endpoint-pairwise-head.json`.

As a stricter generalization check, I ran leave-one-cohort-out evaluation with
the ridge penalty fixed before seeing held-out labels. Across the nine rows,
the pairwise head changed raw UVFaceFusion MAPE from **13.12% to 9.96%**
(-3.16 pp; bootstrap 95% interval **[-5.55, -0.63] pp**). The pooled
set-invariant head was actually better on this cohort-held-out test: **9.48%**
(-3.64 pp; **[-6.20, -1.03] pp**). The pairwise head's two-subject Multiface
expansion holdout worsened by **+0.37 pp**, while the pooled head improved by
2.85 pp. Thus the extra mirrored-view structure helps Pan Shot nominally but
is not a generalization win on the current real-scan cohort. This is stronger
than subject-wise cross-validation, but still limited by the tiny cohort sizes.
The audit is `research-data/endpoint-pairwise-cohort-holdout.json`.

## Independent Pixel-Face scan sanity check

The public Pixel-Face example is reported separately because it contains one
subject and three synchronized views, not the frozen five-photo AST-Face
protocol. Against the released near-alar/inner-eye scan points:

| Method | MAPE | Difference vs raw UVFaceFusion |
|---|---:|---:|
| UVFaceFusion | 2.8575% | reference |
| VGGTFace | 3.8834% | +1.0258 pp |
| RTMPose paired width | 6.3002% | +3.4426 pp |
| SPIGA paired width | 13.0205% | +10.1630 pp |
| UVFaceFusion + matched curvature profiles | 5.8721% | +3.0146 pp |

The released scan's unnamed landmark indices and the manually marked lateral
ala points produce different ratios, so this one-subject result is a sanity
check rather than a generalization claim. Full details and the alternate
reference are in [`EXTERNAL_RATIO_VALIDATION.md`](EXTERNAL_RATIO_VALIDATION.md).

I also swept the frozen set-invariant head over all available external cohorts
without selecting a penalty from target labels. With the internally selected
lambda=100, transfer error was **14.78%** on 4DMaja (one case), **20.08%** on
Stirling (two cases), and **55.23%** on the CaFCA pseudo-reference sample
(four valid cases; one missing mesh). The missing CaFCA mesh was retried after
installing the upstream `pyfacer` dependency; its fifth, extreme-profile image
still produced no detectable face, so it is excluded rather than replaced with
a non-official mask. The lambda sweep changes these values
only modestly except on the one 4DMaja case. This confirms that the remaining
problem is domain/reference shift, not simply ridge tuning. Full output:
`research-data/endpoint-external-lambda-sweep.json`.

## RealDenseFace-Ava256 pilot (recomputed after UV-origin correction)

The initial UV transfer put the projected inner-eye endpoints below the alar
endpoints in all 65 views. Applying `v' = 1 - v` restores expected vertical
order and reduces mean distance to RTMPose endpoint proxies from 74.78 px to
23.83 px. The reference-preparation script now checks the projected order.

| Method | Corrected MAPE |
|---|---:|
| Face Studio (11 valid subjects) | 12.643% |
| UVFaceFusion (13 subjects) | 7.545% |
| VGGTFace (13 subjects) | 13.318% |
| AST-trained endpoint head (13 subjects) | 8.824% |
| Local patch endpoint refiner (13-subject LOSO) | 7.374% |

UVFaceFusion minus Face Studio on the 11-subject intersection is -4.820 pp
(95% interval [-11.892,+0.641]); VGGTFace minus Face Studio is +0.290 pp
([-7.893,+7.703]). The target-trained ridge head is 6.107% (change -1.438 pp
versus raw, interval [-3.614,+1.055]); few-shot adaptation with 1/2/4/8 labels
is 8.273/8.225/7.714/7.576%, versus 7.545% raw. The local-patch refiner is
7.374%, only 0.171 pp below UVFaceFusion (paired interval [-3.381,+3.831]).
On Pan Shot it reaches 25.889%, worse than Face Studio (16.338%). These are
diagnostic results and do not establish a phone-photo improvement. Corrected moment alignment reaches 6.975% with a paired interval crossing zero;
shrinkage and selective correction reach 7.794% and 9.202%; Huber and blend
candidates do not beat ridge. See `docs/REALDENSEFACE_ENDPOINT_MAPPING_AUDIT.md`.

## Corrected conclusion

The original Face Studio/photo-settings pipeline remains the best measured
deployment choice. The experiments do not support claiming that local-UV
blending, endpoint regression, symmetry compression, or reprojection-only
bundle refinement improves ratio accuracy across cohorts.

The credible research contribution is the evaluation protocol and the open
failure analysis: five-view landmark drift is identity- and domain-dependent,
and a valid improvement requires a larger real-photo/scan training cohort with
subject-held-out evaluation. The next method should be trained with explicit
scan supervision rather than another post-hoc scalar calibration.

The literature check is recorded in [`docs/LITERATURE_GAP.md`](LITERATURE_GAP.md).
Existing work covers multi-view-consistent landmark training (Zeng et al.,
CVPR 2023), semi-supervised 3D landmark lifting (FaceLift, CVPR 2024), and
cross-view reconstruction constraints, but we found no evaluated method that
learns scan-supervised bilateral endpoint correction for a fixed five-phone
ratio protocol. This is the narrow claim the next study can test.

The paper-ready method and evaluation protocol are in
[`docs/PAPER_METHOD.md`](PAPER_METHOD.md).

Primary machine-readable sources:

- `research-data/final-comparison-table.csv`
- `research-data/final-comparison-table.json`
- `research-data/dense-benchmark/all/results.json`
- `research-data/dense-benchmark/all/matched-frames.json`
- `research-data/fair-local-blend.json`
- `research-data/endpoint-yaw-ordered-external.json`
- `research-data/endpoint-symmetry-head.json`
- `research-data/joint-endpoint-bundle.json`
- `research-data/experiment-summary.json`

Visual summary: `research-data/final-comparison.png`.

Runtime visualization: `research-data/runtime-comparison.png`.

Reproducibility and hashes: `research-data/reproducibility-manifest.json`.

Repository integration verification on branch `research`: `npm run typecheck`,
`npm run build`, and `npm test -- --run` completed successfully (640 tests
passed, 1 skipped in the current worktree). The Vite dynamic-import notice is
non-fatal and does not change the benchmark outputs.

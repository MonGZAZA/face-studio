# UV Surface Projection and Blend Benchmark

## Research question

Can a dense UVFaceFusion reconstruction contribute useful surface geometry to Face Studio while returning the existing 468-point topology?

## Method

1. Align the Face Studio canonical template to UVFaceFusion's canonical FLAME template using its four documented alar and inner-eye anchors.
2. Project each of the 468 Face Studio template vertices onto the nearest triangle of the UVFaceFusion canonical surface and retain the triangle barycentric coordinates.
3. For each matched UVFaceFusion prediction, evaluate those same barycentric coordinates on the predicted mesh. Align the resulting 468-point surface to the Face Studio prediction using seven stable semantic points, then blend the two surfaces with weight alpha.
4. Select alpha from 0 to 1 using only training identities, minimizing corresponding-vertex error on AST-Face. Score outer subjects with the same seven-point rigid alignment used by the established mesh benchmark. Transfer the full-AST-selected weight unchanged to iBUG 3dMDLab scans.

This produces a mesh on Face Studio's 468-point topology. It is a research-time method: the benchmark consumes an already available UVFaceFusion mesh and has not been integrated into the application.

## AST-Face held-out result

On 96 subjects, all seven folds selected alpha=0.5. Compared with current five-view fusion, the blend reduced mean corresponding-vertex error from 4.569 to 3.764 mm (paired change -0.806 mm; subject-bootstrap 95% CI [-0.847, -0.764]); all 96 subjects improved. Eye-region error fell by 0.890 mm and lower-face error by 0.359 mm. Nose-region error rose by 0.065 mm (95% CI [-0.008, +0.138]); alar-width error rose by 0.202 mm (95% CI [-0.112, +0.511]). Ratio MAPE fell from 14.214% to 3.999%, but this remains above the AST fold-calibrated UVFaceFusion ratio result of about 3.2%.

The gain is therefore strongest for whole-mesh correspondence, eyes and lower face. It does not show better alar width or the best ratio estimate.

## Independent 3dMDLab scan transfer

The alpha=0.5 blend was transferred to four independent iBUG 3dMDLab subjects, eight expression-specific references, with no scan-based model selection. Meshes were aligned using the established seven non-nasal landmarks, and nose and central-face surface distances were measured with the existing scan-masked Chamfer protocol.

| Metric | Raw Face Studio | Projected UV surface blend | Candidate minus raw (95% subject bootstrap CI) |
|---|---:|---:|---:|
| Nose surface error (%IWD) | 8.146 | 7.602 | -0.545 [-0.827, -0.319] |
| Central-face surface error (%IWD) | 21.010 | 19.445 | -1.566 [-2.385, -0.724] |
| Scan-defined ratio MAPE | 6.824% | 6.974% | +0.150 pp [-2.387, +2.633] |

This is a promising external surface-fidelity signal, not a confirmed general improvement: only four people are available, both surface metrics use a custom scan-masked Chamfer protocol, and the candidate remains slightly worse than raw UVFaceFusion on the same scans (UVFaceFusion: 7.476 %IWD nose and 18.018 %IWD central face). The blend mainly brings the 468-point Face Studio surface closer to the scans while retaining its topology. Its ratio result is statistically uncertain and slightly worse by point estimate.

## Correspondence and limitations

The one-time canonical projection has mean nearest-surface distance 0.0289 UV template units, median 0.0231, p90 0.0625 and maximum 0.1430. The larger errors cluster around topology/template mismatch, so the transfer is not exact anatomical correspondence. Seven-anchor similarity alignment also removes global scale and pose error; external surface scores are normalized by scan inter-canthal distance, not metric-mm reconstruction error. AST-Face registered meshes are controlled correspondence references, not physical scans. UVFaceFusion has its own template prior and can contribute systematic shape bias.

Do not enable this blend in production. The follow-up confidence-gate search is reported below; it did not find a transferable local trust signal. More independent scan identities and nose-specific external scoring are still needed before a surface blend can be reconsidered.

## Projection-distance weighting and MultiFace transfer follow-up

Because canonical projection distance varies by vertex, I tested a local blend coefficient `alpha_i = alpha * exp(-0.5 * (d_i / tau)^2)`, where `d_i` is the nearest-surface distance in the canonical template. Both alpha and tau were selected using only AST-Face training identities in each fold. All seven folds chose alpha 0.6 and tau 0.1 canonical units. AST whole-mesh error was 3.753 mm (paired change -0.817 mm, 95% interval [-0.859, -0.773]); nose-region error was 2.860 mm (change +0.214 mm, interval [+0.139, +0.289]); eye and lower-face errors improved. The same frozen local blend reduced 3dMDLab nose and central-face surface error versus Face Studio, but not ratio MAPE.

I then transferred alpha=0.6, tau=0.1 unchanged to MultiFace. Eight identities were listed across the holdout, expansion and fresh-v1 manifests, but only six had complete five-view detector replays; subjects 1 and 6 had no replay landmarks and were excluded before scoring. Under the existing full-surface normalized-ICP diagnostic, the blend scored 35.649 mm mean Chamfer L1 versus 34.665 mm for Face Studio. Its paired change was +0.984 mm (95% interval [-0.064, +2.151]); two subjects improved and four worsened. UVFaceFusion itself scored 27.936 mm on the same six cases. Thus the small 3dMDLab surface gain did not replicate on MultiFace, and this projection/blend method is not a reliable cross-domain improvement. Do not ship it. The MultiFace per-subject scores are in `research-data/dense-benchmark/multiface-uv-surface-projection.json`; reproduce with `node research/run_multiface_uv_surface_projection.mjs` and `python research/score_multiface_uv_surface_projection.py`.

## Rejected scalar support gate

I checked whether mean per-vertex displacement caused by the frozen blend could identify unsupported captures. Its AST out-of-fold mean was 2.476 mm (p90 2.623, max 2.795); MultiFace was 2.499 mm (p90 2.622, max 2.678). These distributions substantially overlap even though MultiFace transfer is worse. A threshold trained on AST displacement magnitude would accept the MultiFace cases, so this scalar cannot act as a reliable domain-shift gate. 3dMDLab had higher displacement (mean 2.971, p90 3.182), despite the blend improving its custom surface scores. Therefore a single magnitude threshold would also reject some inputs where the surface candidate may help. The current data do not support a safe displacement-only gate.

## UVFaceFusion internal-confidence gate ablation

The local UVFaceFusion fusion network already computes per-scale feature
uncertainty, view coverage and attention entropy, but its published inference
path discards these values. I instrumented a local research checkout to save
those maps after the normal forward pass; no weights, prediction tensors or
production files were changed. On the two-subject instrumentation pilot, the
exported mesh differed from the stored output by at most 0.00012 coordinate
units (faces were identical). Full maps were then exported for 96 AST-Face
identities and the six MultiFace subjects used above.

The first AST diagnostic showed that feature uncertainty was a weak predictor
of UVFaceFusion's own pointwise surface error (level-1 mean within-subject
Spearman rho -0.020). Coverage was more informative: for level 3, vertices in
the highest coverage quartile had 3.95 mm lower mean UVFaceFusion error than
vertices in the lowest quartile, averaged across the 96 subjects. This
describes where the dense model is accurate; it does not show where replacing
Face Studio helps.

To test that question, I selected blend alpha and a monotone rank-based local
gate from all five levels of uncertainty, coverage and attention entropy,
plus the earlier canonical template-distance gate. Selection was repeated in
seven subject-disjoint AST folds using fixed seven-point alignment, with no
ICP or scale adjustment. **All 96 held-out subjects selected the same
template-distance gate** (alpha 0.6, scale 0.1); no internal-confidence field
was selected. AST whole-vertex error was 4.569 mm for Face Studio and 3.753 mm
for the selected blend, paired delta -0.817 mm (95% subject-bootstrap CI
[-0.859, -0.773]); all 96 improved. These are the existing AST blend results,
not a gain from model confidence.

The full-AST-selected rule was transferred unchanged to six MultiFace scan
surfaces. Normalized-ICP Chamfer L1 was 34.665 mm for Face Studio and 35.649
mm for the blend (paired delta +0.984 mm, 95% interval [-0.064, +2.151]); only
two of six improved. The confidence-aware search therefore adds no useful
transfer gate and does not repair the cross-domain failure. Do not use these
internal maps to enable the blend. Machine-readable outputs are in
`research-data/dense-benchmark/uvfacefusion-confidence-probe.json` and
`research-data/dense-benchmark/uvfacefusion-confidence-blend.json`; scoring
runners are `research/score_uvfacefusion_confidence_probe.py` and
`research/score_uvfacefusion_confidence_blend.py`.

## Reproduction

Run `python research/benchmark_uv_surface_projection.py` for AST and 3dMDLab, then the two MultiFace commands above. These runners read existing local Face Studio, UVFaceFusion and scan artifacts and write fold selections, metrics and subject rows under ignored `research-data/`.

## AST-learned per-vertex alpha follow-up

I also tested whether a canonical alpha value learned separately for each of
the 468 vertices could improve the AST result. Training-only aligned residuals
fit the field; graph smoothing, shrinkage and global alpha were selected inside
the subject-disjoint folds. The frozen field selected smoothing weight 0.25
for one step, with no shrinkage. It lowered AST held-out whole-vertex error to
3.474 mm from 4.569 mm for Face Studio and 3.753 mm for the prior
template-distance blend. All 96 AST subjects improved against both. AST alar
width MAE was 1.549 mm, while ratio MAPE was 3.914%, slightly worse than the
prior blend's 3.204%.

The learned field was then frozen and evaluated on the same four independent
iBUG 3dMDLab subjects (eight expression scans). Subject means use the existing
seven-landmark scan alignment and scan-masked surface protocol. Values below
are percent of scan intercanthal width; deltas are per-subject paired
bootstrap 95% intervals against Face Studio.

| Metric | Face Studio | Prior template blend | Learned vertex blend | Learned minus Face Studio (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| Scan-defined ratio error (%) | 6.824 | 7.271 | 5.955 | -0.869 [-4.283, +2.544] |
| Nose surface Chamfer | 8.146 | 7.661 | 7.967 | -0.179 [-0.808, +0.280] |
| Central-face surface Chamfer | 21.010 | 19.722 | 20.234 | -0.776 [-1.728, +0.176] |

The per-vertex candidate did not beat the prior blend on either scan surface
metric. It has a small favorable mean against Face Studio for all three
metrics, but the intervals include no improvement and only two of four
subjects improved for ratio and nose surface; three of four improved for
central-face surface. Together with the MultiFace regression above, this is
not evidence of a general cross-domain gain. Keep it as a research-only AST
result; do not enable it in production. Full subject and scan rows are in
`research-data/dense-benchmark/uv-surface-vertex-alpha.json`; reproduce with
`python research/score_uv_surface_vertex_alpha.py`.

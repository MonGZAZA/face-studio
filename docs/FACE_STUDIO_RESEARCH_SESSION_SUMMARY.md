# Face Studio Reconstruction Research Session Summary

**Status:** Research notes only. No production model change was made in this session. The research goal was paused at the user's request and subsequently cleared.

## Question being investigated

Face Studio's reconstructed nose shape is reported to look inaccurate. The work tested whether two-view mesh-derived corrections or scan-supervised residual correction could improve nose-related ratio measurements and 3D nasal surface agreement. These are separate outcomes: a better ratio does not guarantee a better 3D surface.

## Experiments and findings

### Two-view mesh-derived ratio correction

A calibrated head predicted a nose-width-to-intercanthal-distance ratio from the native Face Studio mesh. On the small RealDenseFace validation cohort, ratio absolute percentage error (APE) decreased from **14.950% to 8.947%**. Other measures did not all improve: whole-face error was nearly unchanged, nose-region error increased slightly, and absolute alar-width error increased. On four held-out 3dMDLab people, the ratio point estimate was **6.388% versus 6.824%** for Face Studio, but uncertainty was broad and the result did not beat the 3DWF comparator's **5.683%** result on that cohort.

A separate candidate-mesh ratio head reduced APE from **11.077% to 8.858%** on the 11-person cohort, while the confidence interval for the paired gain crossed zero.

### Joint alar-width and IOD endpoint correction

The training-set selection found no non-trivial setting that preserved both absolute alar-width and intercanthal-distance errors while meeting the geometry gates. A geometry-selected configuration reduced validation ratio APE from **14.950% to 8.926%**, with whole-face error nearly unchanged. However, alar-width MAE worsened by **0.744 mm** while IOD MAE improved by **1.910 mm**. On four held-out 3dMDLab people, ratio APE was **6.461% versus 6.824%**; the interval crossed zero and nasal surface error increased by **0.074 percentage points of IOD**. This is not evidence of a reliable joint improvement.

### Nested subject-held-out scan-residual pilot

A direct scan-supervised residual model trained on three people and evaluated on the fourth, repeating across all four people. The pipeline used two-view UV proposals/support and Face Studio geometry, with a topology guard. Scan correspondences were approximate nearest-vertex matches after non-nasal alignment.

| Metric | Face Studio | Candidate | Change | Held-out people improved |
|---|---:|---:|---:|---:|
| Nasal surface error after non-nasal alignment (% IOD) | 14.317% | 14.397% | +0.080 pp (worse) | 0/4 |
| Four-anchor surface sensitivity (% IOD) | 14.575% | 14.615% | +0.040 pp (worse) | 1/4 |
| Nose-width/IOD ratio APE | 6.824% | 6.559% | -0.266 pp (better) | 4/4 |

For ratio APE, the subject-bootstrap 95% interval for candidate-minus-baseline was **[-0.511, -0.063] percentage points**. With only four independent people, the exact two-sided sign-flip p-value is **0.125**. The primary 3D surface result regressed for every person. This is a small pilot and does not establish overall reconstruction improvement or superiority over another model.

## Interpretation

The clearest repeated signal is that some corrections can lower the chosen width/IOD ratio error on these small cohorts. They have not shown that the nose surface itself is more accurate; the scan-residual candidate reduced the ratio error while worsening the primary surface measure. Results are cohort-specific and should not be presented as a universal accuracy score or state-of-the-art gain.

## Artifacts

- [Two-view mesh-derived ratio calibration](TWO_VIEW_MESH_DERIVED_RATIO_CALIBRATION.md)
- [3dMDLab subject-held-out scan-residual pilot](3DMDLAB_SUBJECT_HELDOUT_SCAN_RESIDUAL_PILOT.md)
- [Research scorecard](RESEARCH_SCORECARD.md)
- `research/experiment_3dmdlab_subject_heldout_scan_residual.py`
- `research-data/3dmdlab-subject-heldout-scan-residual.json`
- `research-data/3dmdlab-subject-heldout-scan-residual-meshes/`

The scorecard contains additional experiments and the detailed cohort definitions. Check those source reports before reusing a number outside its stated cohort.

# Area-guard5 projected corrector: 3dMDLab transfer rerun

## Why this rerun

The current strongest five-view corrector was trained using RealDenseFace scan
surfaces. This rerun loads the frozen
`surface-aware-projected-corrector-area-guard5-best.pt` checkpoint through the
generic projected-corrector transfer runner and applies it to the same two
photos per subject used in the existing four-person 3dMDLab pilot. No 3dMDLab
scan values enter preprocessing, feature extraction, or correction; the scans
are used only for the fixed evaluation alignment and scores.

## Result

| Metric | Face Studio | Frozen corrector | Candidate minus baseline, subject bootstrap 95% CI |
|---|---:|---:|---:|
| Alar-width / inner-eye-width ratio MAPE | 6.824% | 8.223% | +1.399 pp [-10.494, +11.019] |
| Nose surface error (%IWD) | 8.146 | 11.756 | +3.610 [+3.120, +4.099] |
| Face surface error (%IWD) | 21.010 | 22.971 | +1.961 [+1.645, +2.280] |

Nose error rose for all four people; face error also rose for all four.
Ratio MAPE worsened
for three of four, but its interval is very wide. This is a negative external
transfer result for the exact area-guard5 checkpoint.

This run is an alternate-pipeline rerun, not an independent test. The model
was trained with five views and receives two here; the generic runner's
parser-mask coverage was very sparse for one view of subject 1. The dedicated
transfer/scoring pipeline already reports the same direction (nose 11.745,
face 22.957, ratio 8.223); small surface differences reflect runner/crop
details. The two-view-trained model has a separate transfer result in
`docs/SKULLPTOR_REALDENSEFACE_RESEARCH.md`; matching view count also did not
remove domain shift.

The result does not establish the corrector is worse on every capture domain.
It shows its 11-subject source-domain validation gain did not transfer to this
four-person, previously examined real-scan pilot. No broad superiority claim
is supported.

## Reproduction

```powershell
.\research-data\dense-cuda-build-venv\Scripts\python.exe research\transfer_projected_vertex_corrector_to_3dmdlab.py --checkpoint research-data/skullptor-normal-estimator/surface-aware-projected-corrector-area-guard5-best.pt --output research-data/3dmdlab-surface-aware-area-guard5-transfer.json --mesh-dir research-data/3dmdlab-surface-aware-area-guard5-transfer-meshes
```

Machine-readable results and per-subject meshes are under
`research-data/3dmdlab-surface-aware-area-guard5-transfer*`.

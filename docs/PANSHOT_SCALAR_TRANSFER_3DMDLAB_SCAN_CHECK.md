# Pan Shot scalar adaptation: 3dMDLab scan check

## Purpose

The interval-aware Pan Shot adaptation produced lower midpoint ratio errors in
one cross-capture direction, but its corrected meshes had no scan ground truth
in Pan Shot. I applied both Pan Shot-derived scalars to the same frozen
UV-input 3DWF candidate on 3dMDLab inputs and scored them against the
registered LSFM scans. No 3dMDLab scan labels were used to select either
scalar.

## Protocol

The candidate first maps each native UVFaceFusion mesh to the Face Studio
468-point template, applies the 3DWF input-mesh predictor, and uses the
RealDenseFace-training log-affine calibration and blend weight. Then I apply
the scalar fitted from Pan Shot final or fresh and realize the ratio on the
native UVFaceFusion mesh. Each method uses the same seven non-nasal scan
landmarks for surface alignment. Scan-derived ratios and surface distances
are used only for scoring.

## Results

| Method | Ratio MAPE | Nose surface (% IWD) | Central-face surface (% IWD) |
|---|---:|---:|---:|
| Face Studio | 6.824% | 8.146 | 21.010 |
| Raw UVFaceFusion | 9.202% | 7.476 | 18.018 |
| Frozen UV-input 3DWF candidate, before Pan Shot scalar | 8.363% | 7.472 | 18.014 |
| Pan Shot final-derived scalar | 45.587% | 7.488 | 18.011 |
| Pan Shot fresh-derived scalar | 38.818% | 7.493 | 18.019 |

Both Pan Shot scalars strongly worsened the scan-defined ratio relative to the
unscaled candidate: +37.22 and +30.46 percentage points respectively, and all
four subjects regressed for each scalar. The correction left the sampled
surface scores almost unchanged from the unscaled candidate. All candidate
meshes passed the recorded topology checks.

## Decision

This is a clear transfer failure for the Pan Shot-derived scalar on the
independent 3dMDLab ratio references. The midpoint gains within Pan Shot do
not generalize to this scanner cohort. The small sample and capture mismatch
limit how broadly the failure applies, but it rules out treating that scalar
as a universal correction. Keep this adaptation research-only.

## Reproduction

```powershell
python research/score_panshot_scalar_adaptation_on_3dmdlab.py
```

Per-scan output and candidate meshes are in
`research-data/panshot-interval-scalar-3dwf-3dmdlab-scan-test.json` and
`research-data/panshot-interval-scalar-3dwf-3dmdlab-meshes/`.

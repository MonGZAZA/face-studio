# Subject-held-out 3dMDLab scan-residual pilot

## Question

Can scan-supervised residual adaptation improve the two-view Face Studio mesh
on a person whose scans and photos were completely excluded from training?

## Protocol

This pilot uses the accessible iBUG 3dMDLab cohort: four independent people,
two baseline photos per person, and two registered scan captures per person.
The exact two-view Face Studio mesh and two-view UV geometry are used as
inputs. Each outer fold holds out one person, both photos and both scans.
The other three people provide six scan-surface residual examples. Within
those training people, leave-one-person-out selection chooses ridge strength.

For a training scan, the Face Studio mesh is aligned to the registered scan
with seven non-nasal anchors. Each mesh vertex is assigned its nearest scan
vertex; this approximate residual is transformed back into the input-mesh
frame and used to train a per-vertex correction conditioned on the two-view
UV proposals and normalized Face Studio coordinates. At held-out inference,
the scan is absent; a topology line search uses only the predicted mesh.

The primary geometry diagnostic aligns with the same seven non-nasal anchors
and scores the nose-centered region within two IOD. A four-anchor sensitivity
is also reported for continuity with earlier project runs. Both are custom
nearest-vertex diagnostics, not the official ITWMM ARMSE.

## Leave-one-person-out results

| Metric | Face Studio baseline | Scan-residual candidate | Candidate minus baseline |
| --- | ---: | ---: | ---: |
| Nonnasal-aligned nasal surface error (% IOD) | 14.317 | 14.397 | +0.080 (95% subject-bootstrap CI [+0.024,+0.137], 0/4 improved) |
| Four-anchor nasal surface error (% IOD) | 14.575 | 14.615 | +0.040 (CI [-0.024,+0.103], 1/4 improved) |
| Width/IOD ratio APE | 6.824% | 6.559% | -0.266 pp (CI [-0.511,-0.063], 4/4 improved) |

The correction improves the ratio point estimate on all four held-out people,
but worsens the primary scan-surface diagnostic on all four. The ratio result
has only four independent subjects; an exact two-sided sign-flip test with
four same-direction differences cannot reach p < 0.05. It therefore remains
a pilot signal, not a confirmed gain. This is another example where ratio
error and 3D geometry do not improve together.

## Limits and next direction

The cohort is too small to support a paper-level generalization claim. The
nearest scan vertex is an approximate correspondence target, and the custom
surface score samples prediction and scan vertices rather than exact
point-to-triangle distance. The result suggests that a few scan-supervised
residual examples can calibrate the ratio while shifting the surface in a
consistent harmful direction. Future geometry work should use more
independent scan subjects and visibility-aware dense correspondence or
surface losses, and should preserve an untouched subject-level test cohort.

Reproduce with
`python research/experiment_3dmdlab_subject_heldout_scan_residual.py`. The
per-fold scores and mesh exports are
`research-data/3dmdlab-subject-heldout-scan-residual.json` and
`research-data/3dmdlab-subject-heldout-scan-residual-meshes/`.

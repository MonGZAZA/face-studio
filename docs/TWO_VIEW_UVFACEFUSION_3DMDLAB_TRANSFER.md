# Two-view UVFaceFusion and Face Studio transfer check

## Question

Does the frozen two-view Face Studio corrector improve a matched two-view
UVFaceFusion reconstruction on the accessible iBUG 3dMDLab scan cohort?

## Protocol

All four people have two registered 3dMD scans and two source photos. The
official UVFaceFusion fusion and mesh export stages ran on the cached
two-photo inputs (source views 0/1). Face Studio's frozen corrector also
received those two photos. Its weights were trained on RealDenseFace source
views 0/4, so the number of views matches but camera geometry does not. No
3dMDLab scan is used for inference.

The exported UVFaceFusion mesh is barycentrically mapped to the shared 468
point template. The scan diagnostic aligns each prediction to the scan using
four scan-defined anchors and measures symmetric nearest-vertex distances
within a two-IOD region, normalized by IOD. It is a custom diagnostic, not the
official ITWMM ARMSE or point-to-triangle distance. Two scans are averaged per
person; subjects, not scans, are the independent units.

## Results

| Method | Surface error (% IOD) | Alar width / IOD ratio APE |
| --- | ---: | ---: |
| Face Studio two-view input | 14.575 | 6.824% |
| UVFaceFusion, matched two-view input | 18.252 | 8.004% |
| Frozen Face Studio corrector | 19.143 | 5.378% |
| Ratio-only warp on Face Studio geometry | 14.605 | 5.482% |

The frozen corrector is worse than Face Studio by 4.568 percentage points of
IOD surface error; all four subjects favor Face Studio. Against matched
UVFaceFusion, its surface error is 0.891 pp higher (2/4 subjects favor the
corrector; subject-bootstrap 95% CI [-0.201, 1.983]). Its ratio error is 2.626
pp lower (3/4 favor the corrector; CI [-6.039, 0.787]). Both intervals are
wide and cross zero. The ratio-only warp nearly preserves Face Studio's
surface score (+0.030 pp) and lowers ratio APE by 1.342 pp; with four people,
this also remains uncertain.

## Interpretation and next experiment

This transfer does not show a 3D geometry win. It suggests the existing
ratio adjustment can improve the targeted width/IOD measurement without a
visible average surface penalty in this small cohort, while the learned
vertex correction has not transferred reliably. The main mismatch to resolve
is the training versus evaluation camera pair (0/4 versus 0/1), in addition
to the tiny four-person sample and scan-anchor-conditioned alignment.

The matched scan-supervised follow-up is now complete: on the reused 11-person
RealDenseFace validation set, Face Studio beats the adapted UVFaceFusion
baseline by 2.837 mm whole-mesh MAE and 2.873 mm nose-12 MAE, while its ratio
advantage remains inconclusive. Details are in
[`TWO_VIEW_MATCHED_UVFACEFUSION_CORRECTOR.md`](TWO_VIEW_MATCHED_UVFACEFUSION_CORRECTOR.md).
Keep the 3dMDLab result as an external diagnostic, not as a tuning set. A
separate pristine external scan cohort is still needed for a paper-level
generalization claim.

A later two-view-only ratio head predicts width/IOD from dimensions of the
native Face Studio mesh and applies a local mesh warp. On the 11-person
RealDenseFace validation set it lowered ratio APE from 14.950% to 8.947%, with
whole-mesh error essentially unchanged; nose-12 error rose by 0.065 mm and
absolute alar-width MAE rose by 2.069 mm. Frozen transfer to 3dMDLab yielded
6.388% ratio APE versus Face Studio's 6.824%, but the paired interval crosses
zero and one of four subjects regressed substantially. See
[`TWO_VIEW_MESH_DERIVED_RATIO_CALIBRATION.md`](TWO_VIEW_MESH_DERIVED_RATIO_CALIBRATION.md).

Reproduce the UVFaceFusion exports with
`python research/fuse_uvfacefusion_cached_view_inputs.py --subjects 1 2 3 4
--cache research-data/uvfacefusion-sparse-inputs/external-views-0-1
--output research-data/dense-benchmark/uvfacefusion/3dmdlab-two-view-fusion-matched`.
The frozen transfer scoring script is
`research/evaluate_uvfacefusion_vertex_corrector_3dmdlab.py`; its report is
`research-data/dense-benchmark/uvfacefusion-two-view-corrector-3dmdlab-transfer.json`.

# Two-view 3DWF correction and 3dMDLab transfer

## Question

Does training the 3DWF mesh corrector on two-view Face Studio inputs reduce
the view-count mismatch when the frozen correction is applied to the
two-image 3dMDLab captures?

## Protocol

I rebuilt the Face Studio mesh from camera pairs 1+2 and 1+3 for the same 90
3DWF Marker1 identities. The existing production `fuseShape` implementation
was used, and the registered scans and low-resolution sensor clouds were not
used at inference. For each pair, the same nested five-fold subject protocol
selected the correction settings from 3DWF training folds only. Pair 1+3 had
the lower prespecified nested objective (relative symmetric surface error
plus twice relative nose-tip error) and lower opposite-mouth error than pair
1+2. I froze pair 1+3 before opening the 3dMDLab scores.

For the external transfer, all four 3dMDLab identities and eight registered
expression scans were scored with the existing seven-point non-nasal
alignment. The 3dMDLab scans were not used for fitting, pair selection,
hyperparameter selection, or prediction. The 3DWF training references remain
low-resolution Kinect point clouds, so the nested 3DWF results are sensor
geometry evidence, not high-resolution scan performance.

## Nested 3DWF results

The pair 1+3 candidate reduced symmetric sensor-cloud error from 9.782% to
9.473% IOD (paired subject-bootstrap 95% CI for change [-0.373, -0.248],
79/90 identities improved). Nose-tip error changed from 11.851% to 11.807%
IOD; its interval crossed zero [-0.458, +0.367], with 47/90 improved.
Opposite-mouth error fell from 12.364% to 11.921% IOD (CI [-0.578, -0.305],
73/90 improved). These gains are small and measured against the coarse 3DWF
sensor references.

## Frozen 3dMDLab transfer

The full mesh corrector produced a width/IOD ratio MAPE of 5.683%, compared
with 6.824% for Face Studio. Its sampled nose-surface error was 8.255% IWD
versus 8.146% for Face Studio; central-face error was 21.390% versus 21.010%.
Thus the full correction lowered the ratio point estimate while slightly
worsening both surface metrics. With four independent people, the ratio
candidate-minus-Face-Studio interval crossed zero ([-1.979, +0.440] pp; 3/4
subjects improved; exact sign-flip p=0.25). The surface changes also do not
support a joint improvement.

The two-view candidate was compared with the earlier three-view 3DWF model
under identical 3dMDLab scans. Two-view minus three-view differences were
-0.043 pp ratio MAPE (95% subject-bootstrap CI [-0.173, +0.087]), +0.144 pp
nose-surface error ([+0.019, +0.231]), and +0.240 pp central-face error
([+0.183, +0.297]). Matching the training view count did not improve transfer
geometry and did not produce a resolved ratio gain.

## Native UVFaceFusion ratio-only realization

I also used the frozen two-view model's ratio prediction as the target for the
same local UVFaceFusion-topology alar warp previously calibrated on
RealDenseFace training data (sigma 0.04 IWD). This keeps the 3DWF-predicted
ratio while retaining UVFaceFusion's native mesh as the starting geometry.
On 3dMDLab, ratio MAPE was 5.683% versus 9.202% for raw UVFaceFusion. The
candidate-minus-UV ratio difference was -3.519 pp (95% subject-bootstrap CI
[-6.526, -1.469], 4/4 subjects lower; exact sign-flip p=0.125). Nose-surface
error was 7.480% IWD versus 7.476%, and central-face error was 18.014% versus
18.018%; these geometry differences are negligible. Against Face Studio, the
ratio difference was -1.141 pp (CI [-1.979, +0.440], p=0.25), while the
candidate inherited UVFaceFusion's better point estimates for nose and
central-face surface error. This is a promising ratio-preserving hybrid on a
four-person pilot, but it is not a confirmed broad accuracy gain and is
nearly identical to the earlier three-view ratio-only hybrid.

All four full-mesh outputs and all four native UVFaceFusion warp outputs had
zero flipped or degenerate triangles in the recorded topology audit.

## Decision

Training on two-view 3DWF meshes did not remove the external geometry tradeoff.
The strongest version of this follow-up uses the two-view model only to
propose a ratio and applies that ratio locally to native UVFaceFusion geometry.
That preserves the dense mesh surface scores and lowers the scan-defined ratio
point estimate in this small cohort, but does not materially outperform the
previous three-view ratio-only hybrid. Keep the candidate research-only; do
not replace the production reconstruction path on this evidence.

## Reproduction

```powershell
node research/run_3dwf_two_view_pair_meshes.mjs 0
node research/run_3dwf_two_view_pair_meshes.mjs 1
python research/evaluate_3dwf_input_mesh_only_shape_conditioned_correction.py `
  --mesh-file research-data/3dwf-two-view-1-2-fusion-meshes.json `
  --output research-data/3dwf-two-view-1-2-input-mesh-model.json
python research/evaluate_3dwf_input_mesh_only_shape_conditioned_correction.py `
  --mesh-file research-data/3dwf-two-view-1-3-fusion-meshes.json `
  --output research-data/3dwf-two-view-1-3-input-mesh-model.json
python research/transfer_3dwf_input_mesh_only_to_3dmdlab.py `
  --mesh-file research-data/3dwf-two-view-1-3-fusion-meshes.json `
  --config research-data/3dwf-two-view-1-3-input-mesh-model.json `
  --output research-data/3dwf-two-view-1-3-3dmdlab-transfer.json `
  --mesh-dir research-data/3dwf-two-view-1-3-3dmdlab-meshes
python research/transfer_3dwf_ratio_to_native_uvfacefusion_3dmdlab.py `
  --transfer research-data/3dwf-two-view-1-3-3dmdlab-transfer.json `
  --output research-data/3dwf-two-view-1-3-native-uv-3dmdlab-transfer.json `
  --mesh-dir research-data/3dwf-two-view-1-3-native-uv-3dmdlab-meshes
```

The nested model outputs and external score JSON files are under the ignored
`research-data/` directory. No production code path was changed.

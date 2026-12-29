# Literature and dataset scout before W145 (2026-12-29)

Scope: input-only weighting for five uncalibrated RGB views, independent face-surface evaluation, and feasible public data. No data or model payloads were downloaded.

## Papers

- **Conformalized confidence calibration for multi-view 3D reconstruction** (Dong and Li, *Pattern Recognition* 180, 2026, DOI [10.1016/j.patcog.2026.114249](https://doi.org/10.1016/j.patcog.2026.114249)). It calibrates per-point error radii using held-out calibration data. This motivates calibrating uncertainty before using it as a view weight, but the work is general-scene reconstruction and its exchangeability assumptions do not directly establish validity for five correlated face views.
- **Active Neural 3D Reconstruction with Colorized Surface Voxel-based View Selection** ([arXiv:2405.02568](https://arxiv.org/abs/2405.02568)). It selects views by combining appearance and surface uncertainty. Its experiments are scene/object reconstruction (DTU/Blender); it does not validate the W143 cross-view residual as a face-surface reliability score.
- **Peering into the Unknown: Active View Selection with Neural Uncertainty Maps for 3D Reconstruction** ([arXiv:2506.14856](https://arxiv.org/abs/2506.14856), ICLR 2026). Its learned uncertainty maps support view selection in object/scene novel-view reconstruction. This is a future capture-policy lead, not evidence that a fixed residual-derived weight transfers to Face Studio's dense topology.

## Dataset/access scan

- **NoW** has 2,054 iPhone X images from 100 subjects and a separate active-stereo head scan per subject. Only the 20-subject validation scans are openly provided; test scans are withheld and evaluated through a challenge. Its protocol targets single-image neutral-face reconstruction with rigid alignment and scan-to-mesh distance. It is not a direct five-view, 5,023-vertex registered-mesh evaluation. [Official dataset page](https://now.is.tue.mpg.de/dataset.html), [challenge rules](https://now.is.tue.mpg.de/).
- **FaceScape** offers 847 subjects × 20 expressions and multiview images/models under an application-gated, noncommercial research license. The license prohibits redistribution and restricts publication of portraits/models to an authorized subset. Its controlled capture and expression-specific geometry may support a separately licensed domain study, but are not a drop-in unrestricted external cohort. No application or download was made. [Official project page](https://nju-3dv.github.io/projects/FaceScape/), [license](https://nju-3dv.github.io/projects/FaceScape/static/license/LicenseAgreement_FaceScape.pdf).
- No newly discovered public dataset met all current requirements of independent physical surface truth, clean access, and protocol-compatible five-view evaluation. Keep HSRD locked beyond its already opened pilot until a candidate is frozen.

## W145 consequence

W144's single permuted-weight control gave an inconclusive scan contrast. W145 therefore keeps W143's exact `exp(+r / median(r))`, mean-one normalization and one `[0.5, 2.0]` clip unchanged, but compares against ten distinct, deterministic within-subject weight permutations. This improves null stability without selecting a seed or changing the candidate. RDF-11 and external cohorts remain closed.

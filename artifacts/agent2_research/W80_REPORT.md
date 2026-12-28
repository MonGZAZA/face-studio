# W80 — Flip-equivariant landmark TTA

## Decision

Rejected for promotion. Horizontal-flip TTA had no statistically established exact-surface gain over raw and was significantly worse than the count-matched nonlocal control. It retained zero triangle flips.

## Protocol and execution

- Colab Pro NVIDIA L4, 22.03 GiB VRAM; job `20261228_173801_agent2_w80_flip_equivariant_landmark_tta`, exit code 0, 517.17 s experiment runtime.
- RDF-232 subject-disjoint development cohort, 232 identities; synthetic 30-slot fixed-photo resampling with pose/blur/eye-line stress, not a real phone-video capture study.
- Exactly five uncalibrated RGB views entered each fusion. One horizontally flipped detector pass per selected view was unreflected and remapped before averaging with the original output.
- Flip detections succeeded on 1,147/1,160 selected frames (98.88%).
- A 10,000-resample paired subject bootstrap was used. The B0-relative local Jacobian topology guard checked 2,320 meshes and retained zero flips.

## Mirror-map audit

The initial index map was found by reflecting the mean RDF-232 468-point template and solving a one-to-one assignment, then checking bijection, involution, and exact 898-triangle preservation. A second L4 job (`20261228_174909_agent2_w80_canonical_mirror_audit`, exit 0) parsed MediaPipe's canonical OBJ and verified the canonical permutation is exactly identical (zero differing indices). The canonical source SHA-256 is recorded in the audit JSON.

## Results

Differences below are candidate minus baseline; distances are millimeters and ratio differences are percentage points (pp).

| Endpoint | Flip TTA minus raw | 95% CI |
|---|---:|---:|
| Whole-face RMSE | −0.0340 | [−0.0953, +0.0256] |
| Nose RMSE | −0.0707 | [−0.1441, +0.0022] |
| Exact 5,023-surface RMS | −0.0549 | [−0.1508, +0.0394] |
| `refRatio` APE | +0.0842 pp | [−0.1794, +0.3330] |
| `baryRef` APE | −0.0788 pp | [−0.3220, +0.1547] |

The exact-surface interval crosses zero, so the apparent −0.055 mm mean difference is not evidence of a gain. Flip TTA was worse than the nonlocal control by +0.9269 mm scan RMS (95% CI [+0.7150,+1.1441]). It was also +0.0829 mm worse than the subject-deranged residual null (CI [−0.0486,+0.2223]); that interval crosses zero. Whole and nose noninferiority, ratio, coverage, and topology gates passed; the three scan-gain gates failed.

## Claim boundary and artifacts

No RDF-11 or external-cohort inference was performed. No production files or model weights changed. Full per-subject results and paired intervals are in [`agent2_w80_flip_equivariant_landmark_tta_result.json`](../agent2_colab_explorer/agent2_w80_flip_equivariant_landmark_tta_result.json); the exact canonical mapping audit is in [`agent2_w80_canonical_mirror_audit_result.json`](../agent2_colab_explorer/agent2_w80_canonical_mirror_audit_result.json).

# W154 — Geometry-linked frozen selector evaluation

## Execution and scope

- Main Colab job `20261229_060520_agent2_w154_geometry_linked_selector_evaluation` completed with exit code 0 on NVIDIA L4 (22.03 GiB VRAM); runner time 427.344 seconds, bridge elapsed 445.57 seconds.
- A fresh-session smoke test passed first: CUDA available, required geometric/RGB/5,023-scan caches present.
- The existing RDF-232 synthetic 30-slot fixed-photo trajectories and scan cache were reused from the Colab workspace. No dataset or model payload was downloaded.
- All 232 development subjects were evaluated with five FusionShape arms each: W70 uniform time quantiles, W70 local and nonlocal controls, frozen W153 quality-weighted facility selection, and a within-subject shuffled-quality null.
- The scan cache has 5,023 target vertices and 9,976 triangles per subject. Scan RMS uses the existing closest-point-to-triangle-surface scorer. A B0-relative Jacobian guard checked all 1,160 meshes and retained zero triangle flips.
- Input support was 6,901/6,960 detected synthetic slots (99.15%). RDF-11 and all established external cohorts remained closed.

## Paired results

Values are candidate minus comparator; negative favors the candidate. Each interval is a 10,000-resample paired subject bootstrap over 232 subjects.

| Endpoint | Facility − uniform mean | 95% CI | Facility − shuffled-quality mean | 95% CI |
|---|---:|---:|---:|---:|
| Whole-face RMSE (mm) | −0.0596 | [−0.1931, +0.0735] | −0.0139 | [−0.0819, +0.0534] |
| Nose RMSE (mm) | +0.1474 | [−0.0078, +0.2993] | +0.0151 | [−0.0734, +0.1014] |
| Exact scan-surface RMS (mm) | −0.1539 | [−0.3615, +0.0500] | −0.0428 | [−0.1578, +0.0669] |
| `refRatio` APE (percentage points) | +0.1829 | [−0.3462, +0.7137] | −0.0111 | [−0.2826, +0.2412] |
| `baryRef` APE (percentage points) | −0.1047 | [−0.5562, +0.3405] | +0.0089 | [−0.2399, +0.2371] |
| Predicted `tgtRatio` | +0.004683 | [−0.000902, +0.010330] | +0.000040 | [−0.002642, +0.002578] |

Absolute means (uniform / facility / shuffled-quality): whole-face 15.7036 / 15.6440 / 15.6579 mm; nose 8.1549 / 8.3023 / 8.2872 mm; scan RMS 21.2364 / 21.0824 / 21.1253 mm; `refRatio` APE 11.5934 / 11.7764 / 11.7875%; `baryRef` APE 6.0736 / 5.9688 / 5.9599%; predicted `tgtRatio` 1.13277 / 1.13745 / 1.13741.

## Source-diversity audit and interpretation

The 30-slot synthetic trajectories reuse original photos. A follow-up Colab audit joined the saved selected slot times to the existing trajectory manifest without opening images or scans:

- Uniform time quantiles used a mean 3.02 distinct original photos; **0/232** subjects had five distinct sources (227 had three, five had four).
- Facility selection used a mean 4.99 distinct sources; **230/232 (99.14%)** had five.
- Shuffled-quality selection used a mean 4.99 distinct sources; **229/232 (98.71%)** had five.

Therefore, facility-minus-uniform also changes source-photo diversity and is not an isolated quality-weighting comparison. Facility-minus-shuffled-quality is the cleaner test of whether the sharpness weights helped after holding the candidate yaw set and selection objective fixed; its scan CI crosses zero. No quality-weighted reconstruction benefit was demonstrated. This result is a negative development finding, not proof that the selector is harmful or that a real video selector cannot help.

## Gate decision

Research gate **failed**. The scan CI versus uniform crossed zero; the scan CI versus shuffled quality also crossed zero; whole-face and nose upper CIs exceeded the +0.05 mm noninferiority margin. Both ratio APE CIs crossed zero, input detection support exceeded 90%, and retained flips were zero. No selector was promoted.

The W153 policy logic and quality mapping were retained. For deterministic ties, W153 hashes the source image file bytes; W154 hashed the decoded synthetic RGB candidate bytes after trajectory transformations. The score and fixed kernel were unchanged, but this tie-break byte representation differs and is recorded as an implementation deviation.

## Evidence

- Preregistered protocol: [`W154_PROTOCOL.md`](W154_PROTOCOL.md)
- Main result: [`agent2_w154_geometry_linked_selector_evaluation_result.json`](../agent2_colab_explorer/agent2_w154_geometry_linked_selector_evaluation_result.json)
- Progress: [`agent2_w154_geometry_linked_selector_evaluation_progress.json`](../agent2_colab_explorer/agent2_w154_geometry_linked_selector_evaluation_progress.json)
- Source-diversity audit: [`agent2_w154_source_view_support_audit.json`](../agent2_colab_explorer/agent2_w154_source_view_support_audit.json)
- Bridge done record: `20261229_060520_agent2_w154_geometry_linked_selector_evaluation`, exit 0, NVIDIA L4.
- Source-diversity audit job: `20261229_061518_agent2_w154_source_view_support_audit`, exit 0.

## Claim boundary

This was a synthetic repeated-photo replay, not a handheld phone capture. Five selected temporal slots can represent fewer than five distinct source photos. It does not establish live capture quality, independent physical-surface accuracy, locked RDF-11 performance, external transfer, or production benefit. No production files changed.

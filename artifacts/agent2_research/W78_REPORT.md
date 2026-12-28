# W78 — Hold ratio-defining landmarks during local-burst fusion

## Outcome

Colab Pro NVIDIA L4 job `20261228_170708_agent2_w78_ratio_anchor_holdout`, exit 0, 500.34 seconds. The run reused the RDF-232 synthetic fixed-photo sweep: 232 subjects, 6,960 perturbed frames, five RGB-derived views per reconstruction, and 2,320 topology-guarded meshes across ten method arms.

The ratio-anchor candidate restored x/y coordinates at vertices 129, 358, 133 and 362 to each selected frame’s original detector coordinates, leaving all other W77 local-consensus landmarks unchanged.

### Anchor-preserving local minus raw

- Whole-face RMSE: −1.069 mm (95% paired subject-bootstrap CI [−1.286, −0.857]).
- Nose RMSE: −0.844 mm (CI [−1.058, −0.624]).
- Exact 5,023-triangle scan RMS: −1.427 mm (CI [−1.738, −1.107]).
- `refRatio` APE: +1.484 percentage points (CI [+0.811, +2.168]).
- `baryRef` APE: +1.031 pp (CI [+0.451, +1.623]).
- `tgtRatio`: +0.0174 (CI [+0.0101, +0.0248]).

The intervention made both ratio errors worse than W77 full local consensus: `refRatio` APE +0.791 pp (CI [+0.168, +1.437]) and `baryRef` APE +1.171 pp (CI [+0.630, +1.770]). It improved scan RMS over W77 by 0.074 mm (CI [−0.123, −0.031]), so the geometric benefit did not resolve the ratio tradeoff.

Support remained 1,077/1,160 (92.84%); zero triangle flips were retained. The subject-deranged residual null improved scan RMS over raw by 0.740 mm (CI [−1.135, −0.336]) while worsening both ratio APEs. This indicates that some surface improvement is shared across subjects and is not entirely identity-specific. The anchor-preserving candidate still beat the shuffled null in scan RMS by 0.687 mm (CI [−1.137, −0.222]).

All ratio gates failed; the intervention was rejected and not promoted. Results are synthetic fixed-photo replay only, not real phone-video evidence.

## Evidence

- Protocol: [`W78_PROTOCOL.md`](W78_PROTOCOL.md)
- Result: [`agent2_w78_ratio_anchor_holdout_result.json`](../agent2_colab_explorer/agent2_w78_ratio_anchor_holdout_result.json)
- Progress: [`agent2_w78_ratio_anchor_holdout_progress.json`](../agent2_colab_explorer/agent2_w78_ratio_anchor_holdout_progress.json)
- Script: [`agent2_w78_ratio_anchor_holdout.py`](../../scripts/agent2_research/agent2_w78_ratio_anchor_holdout.py)

# W167 report — view-ID overlap audit (partial)

## Attempts and current status

- The first audit job, `20261229_144414_agent2_w167_view_overlap_audit`, exited 1 before reading data because `/content/workspace/research-data/realdenseface-train-alternative-five.json` was absent.
- The bounded path probe, `20261229_144605_agent2_w167_manifest_path_probe`, exited 0. It found no alternative-five or counterfactual manifest in the inspected workspace/Drive directories.
- A staged fallback exists: `agent2_wave57_original_landmarks.npz` has 232 subjects, five view IDs per subject, and subject order aligned with the W100 geometric cache. Its associated Wave57 replay result is **PARITY_FAILED** (max absolute mesh difference 2.5542 cm), so these IDs are only a baseline-source proxy, not verified exact W100 IDs.
- The retry `20261229_144954_agent2_w167_view_overlap_audit_retry2` finished at 14:58:19 UTC on December 29, 2026. It exited 1 after 1.06 seconds on the L4 worker with no collected files. The runner tried to read `artifacts/agent2_colab_explorer/agent2_wave57_original_baseline_replay_result.json`, which was available locally but missing in the Colab workspace. It stopped before the remote overlap calculation.

## Preliminary local proxy overlap

The local calculation joined the W164 manifest and staged Wave57 view IDs for 232 subjects. It measured shared unique source IDs against each subject's five Wave57 IDs.

| Arm | Mean shared source IDs out of 5 | Subjects with all five matching | Subjects with no match |
|---|---:|---:|---:|
| Condition | 2.595 | 0 | 0 |
| Uniform W156 | 2.905 | 3 | 0 |
| Uniform trajectory | 1.509 | 0 | 16 |
| Random 1 | 2.388 | 0 | 1 |
| Random 2 | 2.310 | 0 | 0 |
| Random 3 | 2.332 | 1 | 0 |
| Shuffled quality | 2.267 | 2 | 1 |

## Finding so far

Every W164 policy shared fewer than three source IDs on average with Wave57. The original alternative-five manifest was unavailable, so the exact source IDs used by W100 remain unverified. The Wave57 mesh replay failed parity for all 232 subjects, with a maximum absolute coordinate difference of 2.5542 cm. The calculation establishes overlap with the staged Wave57 IDs only. It cannot attribute the reconstruction regression to photo choice. See the [Wave57 replay result](../agent2_colab_explorer/agent2_wave57_original_baseline_replay_result.json) and the [W167 path probe](agent2_w167_manifest_path_probe.json).

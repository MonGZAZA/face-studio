**Correction from Waves 58–59:** Original detector records contain 478 points, including iris; Wave 57 mistakenly truncated them to 468. Stored historical B0 equals the geometric cache exactly, and replay with all 478 points achieved exact parity. See `docs/AGENT2_WAVE58_59_BASELINE_RECOVERY.md`.

# Wave 56: RDF-232 common-view replay parity gate

Job `20261228_053026_agent2_wave56_common_view_replay` ran on Colab NVIDIA L4. Replayed the Wave24 five-view correction using the RDF-232 `raw_l4` landmark cache and checked perspective-off fusion against the geometric-cache B0 used by the Wave55 fold models. The predeclared maximum absolute difference tolerance was 0.0001 in native fusion coordinates.

**Parity failed:** all 232 subjects exceeded tolerance; maximum absolute coordinate difference 0.52929, mean absolute difference 0.04365. Therefore no correction-versus-OOF accuracy comparison was computed. The replay is not established to use the same B0, and no claim is made that the correction beats the fold models.

Source inspection shows `research/build_cgf_geometric_cache.py` derives baseline meshes from `counterfactual-8region-dataset.npz` and original views/landmarks from `realdenseface-train-alternative-five.json` and `realdenseface-train-alt-face-studio-landmarks.json`, not the later `raw_l4` redetections. This is a trace to investigate, not proof that input detection alone caused the mismatch. Original landmarks have 468 points; the iris-based correction also needs a verified source for the extra iris points. A valid next replay must preserve the original 468 detections and reproduce cached B0 before adding independently obtained iris information.

No labels were fit or tuned during this audit. Node/Vite replay timing on Colab is not mobile latency. Full result `artifacts/agent2_colab_explorer/agent2_wave56_common_view_replay_result.json`; script `research/agent2_wave56_common_view_replay_l4.py`.

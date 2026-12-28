**Correction from Waves 58–59:** Original detector records contain 478 points, including iris; Wave 57 mistakenly truncated them to 468. Stored historical B0 equals the geometric cache exactly, and replay with all 478 points achieved exact parity. See `docs/AGENT2_WAVE58_59_BASELINE_RECOVERY.md`.

# Wave 57: Original RDF landmark replay

Job `20261228_053315_agent2_wave57_original_baseline_replay` replayed original cached 468-point detector inputs for 232 subjects using baseline view order, first-view weight 1.5, perspective off, Thai profile prior and `THIN_PRIOR_DEPTH` on Colab L4. The original landmark subset was staged from local research data with a checked SHA-256.

The generated B0 did **not** reproduce the geometric cache: 232/232 subjects exceeded 0.0001 maximum-coordinate tolerance; global maximum absolute difference was 2.55419 and mean absolute difference 0.26596 in native fusion coordinates. The source script and settings match the documented generation path, but current source/runtime may differ from the historical artifact. This result does not identify the cause. The 468-point source lacks the extra iris points required by the correction; no correction or accuracy comparison was made.

Wave 58 will compare stored historical baseline predictions to geometric-cache B0 and current replay output, checking subject and view order to locate which stage diverges. Full result: `artifacts/agent2_colab_explorer/agent2_wave57_original_baseline_replay_result.json`; source: `research/agent2_wave57_original_baseline_replay_l4.py`.

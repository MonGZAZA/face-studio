# Wave 40: Zero-shot 3DWF transfer of the RDF reliability gate

**Result:** external transfer failed; reject the gate for this domain. **Job:** `20261228_031956_agent2_wave40_3dwf_gate_transfer` (exit 0). **Hardware:** Colab Pro NVIDIA L4, 22.03 GB VRAM. **Subjects:** 232 RDF-232 training subjects and 92 evaluation-only 3DWF subjects. **Paired bootstrap:** 10,000 resamples. **Retained topology flips:** 0.

## Protocol

Rebuilt the condition-policy scaler and Ridge gate using RDF-232 only, with inner subject-grouped alpha selection (frozen alpha 1.0). Applied it without adaptation to 92 five-view 3DWF identities. 3DWF targets were used only in the external scoring call. The auxiliary metric is symmetric Chamfer distance normalized by IOD, averaged over five registered point clouds per identity; it is not exact 5,023-vertex scan distance or clinical validation.

## Results

The gate selected the perspective-on correction for **0/92** 3DWF subjects (0%). Therefore gated mean error equaled B0 at 11.4991% IOD. Always-on correction scored 11.1441% IOD, a paired improvement of −0.3550 pp IOD vs B0 [−0.3947, −0.3152]. Gate minus always-on was **+0.3550 pp IOD [ +0.3149, +0.3947 ]**, favoring always-on. This external cohort falsifies the apparent RDF-232/11 gate benefit as a generally transferable policy. It identifies domain shift in the gate inputs or target mapping; it does not invalidate the separately measured always-on 3DWF correction.

The always-on mean matches Wave 24 (11.1441% IOD; −0.3550 pp vs B0), while this run recomputed B0 at 11.4991% using the same fixed sampling procedure as its paired contrast. The gate's 20 pre-guard candidate flips were reduced to zero retained flips; perspective-off had zero flips. No 3DWF fitting or gate threshold tuning occurred.

## Artifacts and caveats

- Script: `research/agent2_wave40_3dwf_reliability_gate_l4.py`
- Full result: `artifacts/agent2_colab_explorer/agent2_wave40_3dwf_reliability_gate_result.json`
- Wave 39 source gate report: `docs/AGENT2_WAVE39_OOF_RELIABILITY_GATE.md`

The run emitted non-fatal empty-cohort warnings while applying the shared topology guard to the RDF cohorts (the Wave 40 row set contains only 3DWF); the 3DWF-specific topology counts and all 92 subject scores were produced. Research-only; no production change.

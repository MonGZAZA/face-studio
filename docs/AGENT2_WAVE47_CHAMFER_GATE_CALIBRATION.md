# Wave 47: Chamfer-gate calibration audit

**Result:** the learned gate has almost no subject-level predictive skill for candidate benefit. **Job:** `20261228_034719_agent2_wave47_chamfer_gate_calibration` (exit 0), Colab L4. Ridge alpha was 100 in every RDF outer fold. The model was fit only on RDF-232 and then frozen.

## OOF calibration

On 232 subject-held-out RDF rows, predicted vs observed candidate-minus-off Chamfer/IOD deltas had Pearson r=0.041, sign agreement 54.3%, MAE 0.0834 pp, and RMSE 0.1360 pp. Mean prediction −0.03275 pp was close to observed −0.03197 pp (bias −0.00078 pp), but this aggregate calibration hides the near-zero subject ranking ability. A gate based on the predicted sign is therefore not a meaningful personalized selector in OOF.

## 3DWF transfer calibration

On 92 evaluation-only 3DWF identities, frozen predictions averaged +0.0405 pp IOD while the observed always-on-minus-B0 effect averaged −0.3550 pp. Bias was +0.3955 pp, MAE 0.3965 pp, RMSE 0.4427 pp, Pearson r=−0.0157 and sign agreement 14.1%. External outcomes were used only for this post-hoc audit, never for fit or calibration. Zero retained flips.

This confirms the failure is not solved by changing the threshold: the model does not rank RDF subjects well and reverses the external mean effect. The Wave 46 scoring approximation still differs from the five-marker 3DWF protocol.

## Next experiment

Wave 48 will break down the always-on perspective correction's 3DWF effect by marker and subject using the source-provided five scans, and report paired uncertainty plus per-subject win/loss counts. This will show whether the aggregate −0.355 pp gain is broad or driven by a subset, informing the next research signal.

Script: `research/agent2_wave47_chamfer_gate_calibration_l4.py`. Full result: `artifacts/agent2_colab_explorer/agent2_wave47_chamfer_gate_calibration_result.json`.

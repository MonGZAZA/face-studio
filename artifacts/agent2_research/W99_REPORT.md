# W99 report: mean-residual-only control

## Design and execution

W99 used the frozen W3 RDF-232 five-fold OOF predictions and exact topology. In each fold, the correction was estimated from outer-training subjects only, then applied to held-out subjects with W3's fixed gamma, beta, cap, smoothing and topology guard. No RGB/SH9 features, RDF-11, or external targets were used. The successful retry ran on Colab Pro NVIDIA L4 (22.03 GiB reported VRAM) and used 10,000 paired subject-bootstrap resamples.

The first retry failed after scoring because the summary helper lacked a ratio metric; the second failed at the same reporting stage. The corrected third attempt completed. These attempts did not produce scored results and are retained in the bridge logs.

## Results

Mean-only minus raw exact 5,023-triangle scan RMS was **−0.47212 mm** (95% CI [−0.50393, −0.44117]); matched W3 SH9 minus raw was **−0.34048 mm** (95% CI [−0.36790, −0.31264]). Matched minus mean-only was **+0.13164 mm** (95% CI [+0.10838, +0.15602]), so the matched correction had higher scan error than the train-fold mean-only correction.

Mean-only minus raw whole-face and nose RMSE were −0.22248 mm (CI [−0.26212, −0.18422]) and −0.24547 mm (CI [−0.29661, −0.19451]). Matched minus mean-only was +0.07824 mm (CI [+0.05508, +0.10174]) whole-face and +0.11694 mm (CI [+0.08042, +0.15365]) nose. `refRatio` APE improved by −1.14314 percentage points for mean-only (CI [−1.32258, −0.95991]); `baryRef` APE improved by −0.22946 pp (CI [−0.43607, −0.02004]). The matched-minus-mean-only `baryRef` interval crossed zero.

Both arms retained zero triangle flips. The mean-only arm passed its prespecified explanatory gate; matched SH9 did not beat mean-only on scan RMS.

## Interpretation and limits

W98 found that subject-deranged SH9 features reproduced W3's scan gain. W99 now shows a simpler no-photo, training-fold mean residual performs better than the matched W3 correction on RDF-232 OOF. Together these controls do not support attributing W3's gain to subject-specific photo features. The mean residual may reflect cohort-level systematic bias, and it still requires validation against the exact current v11.2 baseline. W3 uses a fold-retrained v9 baseline; this result is not a production comparison, external generalization claim, or promotion.

## Evidence

- [`W99_PROTOCOL.md`](W99_PROTOCOL.md)
- [`agent2_w99_mean_residual_photometric_control_result.json`](../agent2_colab_explorer/agent2_w99_mean_residual_photometric_control_result.json)
- Bridge job: `20261228_215109_agent2_w99_mean_residual_photometric_control_retry2` (exit 0, 35.0 s)

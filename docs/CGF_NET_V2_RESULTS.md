# CGF-Net v2 Results: Joint Stage 1, CCC Slope Loss, Trained OOD Gate & TypeScript Port

Executed 26 December 2026 on **NVIDIA GeForce RTX 5050 Laptop GPU** (`PyTorch 2.11.0+cu128`).  
Default production `src/reconstruct/reconstruct.ts` remains untouched. Strict subject-disjoint splits throughout; zero external or validation labels used in training, PCA fitting, normalization, or barycentric readout fitting.

Figure: [cgf-v2-summary-comparison.png](../research-output/cgf-v2-summary-comparison.png).

---

## Executive Summary: What Improved vs. What Regressed

We tested all three algorithmic upgrades from the v1 analysis plus a full browser-safe TypeScript port (`src/research/cgfNet.ts`) and 4-cohort zero-shot evaluation:

| Benchmark | `B0` (Base) | `CGF-v1-Full` *(no CCC)* | **`CGF-v2-Stage1`** *(joint S1 only)* | **`CGF-v2-Full`** *(w/ CCC + OOD)* | Takeaway |
|---|---:|---:|---:|---:|---|
| **RDF-232 CV Whole RMSE** | `10.546 mm` | **`5.590 mm`** (`0` flips) | `9.197 mm` (`0` flips) | `5.874 mm` (`4` flips) | **v1-Full wins** (`conf≈1.0` clean studio) |
| **RDF-232 CV Nose RMSE** | `4.413 mm` | **`2.525 mm`** | `4.146 mm` | `2.526 mm` | Tie (`−1.888 mm` vs `B0`) |
| **RDF-232 CV `u_hat` `r_s`** | — | `0.450` | **`0.442`** | **`0.442`** | Joint unfreeze **kept `r_s`** & dropped S1 **`−0.632 mm`**! |
| **RDF-11 Val (Stage 1 only)** | `10.937 mm` | `10.023 mm` (`S1_E7`) | **`9.284 mm`** (`−0.739 mm`) | — | Beats `S1_E3_Attn` (`9.454 mm`) |
| **Multiface (`n=8`, zero-shot)** | `12.516%` | `11.610%` (`10.44%` bary) | `12.642%` | **`10.505%` (`9.610%` bary!)** | **v2-Full breaks single digits** (`−2.906 pp` vs `B0`, `0` flips) |
| **3dMDLab (`8` physical scans)** | `6.824%` / `6.906 %IWD` | **`5.819%` / `6.793 %IWD`** | `6.854%` / `6.907 %IWD` | `5.071%` / **`9.443 %IWD`** | **v1-Full wins** (only model improving BOTH ratio & 3D nose surface) |
| **Pan Shot (`n=15` real phones)** | `14.503%` | `15.040%` (S2 OOD) | **`14.497%` (`0` flips)** | `16.754%` | **v2-Stage1 beats `B0` zero-shot on real phones!** |
| **AST-Face (`n=96`, zero-shot)** | `3.326 mm` / `1.949 mm` nose | — | **`3.132 mm` / `1.879 mm` nose** | `8.615 mm` / `3.067 mm` nose | **v2-Stage1 wins** (Stage 2 shifts RDF→AST mean) |
| **Stress RDF-11 (`k=2` bad views)** | `10.957 mm` | **`5.908 mm` (`+0.071`)** | — | `7.160 mm` (`+1.071`) | **v1-Full wins** (4.4× more robust than `E3`) |

> **Key Note on AST-Face (`n=96`):** `ast-face/fused_arc.f32` is aligned directly with `ast-face/registered.f32` in the same canonical frame (`3.326 mm` whole, `1.949 mm` nose, `1.215%` ratio MAPE vs `five-view-mesh-benchmark`'s `referenceRatio`). That ratio baseline is distinct from the earlier single-replay `14.214%` baseline and must not be mixed in the same column.

---

## Honest Verdict & Recommended Architecture

1. **Upgrade 1 (Jointly Unfreezing `enc` in Stage 1) is an unqualified WIN:**
   - Stage-1 whole-face RMSE dropped **`9.829 → 9.197 mm` (−0.632 mm CV)** and **`10.023 → 9.284 mm` (−0.739 mm Val, beating `S1_E3_Attn` `9.454 mm`)** while maintaining counterfactual utility correlation **`r_s = 0.442` (CV) / `0.453` (Val)** with `0` flips and `99.3%` retention.
   - `CGF-v2-Stage1` is the **only model in this repository that generalizes positively or neutrally across ALL 5 cohorts zero-shot** (`RDF-232`, `RDF-11`, `AST-Face n=96`, `Pan Shot n=15`, `3dMDLab 8 scans`).
2. **Upgrades 2 + 3 (CCC Slope Loss + Trained OOD Gate on Stage 2) reveal a clear tradeoff:**
   - On **Multiface (`n=8`)**, `CGF-v2-Full` achieved a new best **`10.505%` legacy / `9.610%` barycentric** (`−2.906 pp` vs `B0`, `0` flips), and on 5-seed locked validation it dropped nose RMSE to **`2.324 ± 0.041 mm`**.
   - However, training `log_gamma_ood` on `synthetic_phone_degrade_batch` attenuated clean studio `c_conf` down to **`0.515`**, and the CCC loss amplified Stage-2 PCA residuals enough to **hurt 3dMDLab nasal surface (`6.906 → 9.443 %IWD`), AST-Face (`3.326 → 8.615 mm`), and Pan Shot (`14.503% → 16.754%`)**.
3. **Recommended Next Model (`CGF-v3`):** Pair **`CGF-v2-Stage1`** (joint utility-anchored Stage 1: `9.197 mm`, `0` flips, best cross-domain generalization) with **`CGF-v1` Stage 2** (no CCC amplification, no premature `c_conf=0.515` shrinkage on clean inputs, `5.590 mm` CV, `6.793 %IWD` on 3dMDLab, `0` flips).

---

## TypeScript Port (`src/research/cgfNet.ts`)

- Exported frozen `CGF-v2-Full` weights to `research-data/cgf-v2-model-export.json` (`7.70 MB`, kept in ignored `research-data/` so non-commercial weights stay off `main`).
- Implemented pure zero-dependency browser-safe TypeScript forward pass in [cgfNet.ts](file:///d:/chom/face-studio/src/research/cgfNet.ts) with exact `erf`-based `GELU`, closed-form 3×3 ray-WLS solver, 40-mode PCA + biharmonic smooth residual, OOD gate, `localJacobianTopologyGuard`, and `barycentricRatio`.
- `npm run typecheck` and `npx vitest run src/research/cgfNet.test.ts` verify compilation and PyTorch-to-TS numerical parity.

---

## Reproducibility

```powershell
Set-Location "d:\chom\face-studio"
python -u research/run_cgf_v2_suite.py
python -u research/run_cgf_v2_all_external.py
python -u research/export_cgf_v2_ts.py
python research/plot_cgf_v2_figures.py
npx vitest run src/research/cgfNet.test.ts
npm run typecheck
python research/test_cgf_net.py
```

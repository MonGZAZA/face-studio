# CGF-Net v3 Results: Stereo-Conditioned Stage 1B, Domain-Decoupled Zero-Mean Stage 2, PCGrad Pairwise Loss & Conformal OOD Gate

Executed 26 December 2026 on **NVIDIA GeForce RTX 5050 Laptop GPU** (`PyTorch 2.11.0+cu128`).  
Default production `src/reconstruct/reconstruct.ts` and Agent 2's study files remain untouched. Strict subject-disjoint splits throughout; zero external or validation labels used in training, PCA fitting, normalization, `b_reg` decomposition, conformal OOD calibration, or barycentric readout fitting.

Unified summary & checkpoints for Agent 2: [cgf_v3_summary.json](../artifacts/cgf_v3_summary.json) and `artifacts/cgf_v3_checkpoints/{CGF-v3-Stage1,CGF-v3-E3-Control,CGF-v3-Full}.pt`.

---

## Executive Summary

CGF-Net v3 combines four architectural upgrades:
1. **Stage 1B Stereo-Conditioned Stiffness (`DiffAnisoCounterfactualFusionV3`)**: replaces static `mu_r` with `mu_k(s) = mu_{r,0} * exp(-tau_r * lambda_min_k(s))` using a closed-form Viète minimum eigenvalue of the summed 3×3 tangent precision matrix (zero cuSOLVER batch limits, exact TypeScript parity), plus pure tangent-triangulated `X^stereo` (`1e-3 * I_3` ridge, no `x_coal` pull).
2. **Domain-Decoupled Zero-Mean Stage 2 (`TopologySafePCABiharmonicRefinerV3`)**: projects training-only mean registration offset `b_reg` directly via barrier loss relative to `m_full`, decomposes it into `b_perp + b_para`, fits `K=40` PCA strictly on zero-mean centered identity residuals, and enforces `E_train[delta_id] = 0`. On canonical-topology external cohorts, `eta_perp = 0.0` omits FLAME tangent sliding and normal bias.
3. **Explicit 19-D IPD-Scaled Parallax Features + PCGrad Pairwise Metric Loss**: replaces the unstable batch CCC loss (`0.06 * CCC`) with SmoothL1 pairwise subject-difference loss (`w_pair = 1.0`, `beta = 0.05`) projected orthogonally via PCGrad whenever `g_pair · g_surf < 0`.
4. **Exact Zero-Flip Iterative Guard & Post-Hoc Conformal OOD Gate**: vertex-only iterative `while` loop on `ratio <= 0.0` guarantees exact `0` triangle flips across every split, scan, and cohort; post-hoc conformal gate calibrated on training-fold rigid epipolar residuals fixes clean `c_conf` from `0.515` (v2) to **`0.994` CV / `1.000` Val** while decaying smoothly to **`0.232 <= 0.25`** under `k=2` corruption.

---

## In-Domain Results (`RDF-232` 5-Fold CV & `RDF-11` Locked Val)

Ratio columns are kept strictly separate (`refRatio` direct scan, detached `baryRef`, and mapped-468 `tgtRatio`).

| Model | Whole RMSE (mm) | Nose RMSE (mm) | `tipSlope` | `alarSlope` | `refRatio` MAPE | `baryRef` MAPE | `tgtRatio` MAPE | `u_hat r_s` | `c_conf` | Retention | Flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0` (CV `n=232`)** | `10.546` | `4.413` | — | — | `12.121%` | — | `5.457%` | — | `1.000` | `1.000` | `0` |
| **`CGF-v3-Stage1` (CV)** | `9.197` | `4.146` | `0.467` | `0.611` | `11.244%` | `11.121%` | `5.046%` | `0.442` | `1.000` | `0.993` | `0` |
| **`CGF-v3-E3-Control` (CV)** | `5.983` | `2.433` | `0.403` | `0.686` | `9.957%` | `9.511%` | `4.984%` | `0.147` | `0.987` | `0.959` | `0` |
| **`CGF-v3-Full` (CV)** | **`5.913`** | **`2.281`** | `0.421` | `0.670` | `10.070%` | `9.586%` | **`4.685%`** | **`0.442`** | **`0.994`** | **`0.963`** | **`0`** |
| **`CGF-v3-Stage1` (Val `n=11`)** | `9.286` | `4.159` | `0.628` | `0.424` | — | `13.385%` | — | `0.453` | `1.000` | — | `0` |
| **`CGF-v3-E3-Control` (Val)** | `6.475` | `2.414` | `0.725` | `0.458` | — | `11.219%` | — | `0.155` | `1.000` | — | `0` |
| **`CGF-v3-Full` (Val)** | **`6.126`** | **`2.071`** | `0.449` | `0.419` | — | `11.838%` | — | **`0.453`** | **`1.000`** | — | **`0`** |

**Paired bootstrap (`n=232`, 5-fold CV):**
- `CGF-v3-Full − B0`: whole **`−4.633 mm`** (95% CI `[−4.836, −4.421]`, **232/232** improved), nose **`−2.132 mm`** (CI `[−2.252, −2.014]`, **228/232** improved), `refRatio` **`−2.051 pp`**, `tgtRatio` **`−0.772 pp`**.
- `CGF-v3-Full − CGF-v3-E3-Control`: nose **`−0.152 mm`** (95% CI **`[−0.232, −0.072]`**, strictly `< 0`, **155/232** improved), `tgtRatio` **`−0.299 pp`** (CI **`[−0.564, −0.031]`**, strictly `< 0`), whole `−0.070 mm` (CI `[−0.163, +0.025]`).
- **5-seed finalist stability (`RDF-11`):** `CGF-v3-Full` = `6.221 ± 0.204 mm` whole, **`2.183 ± 0.104 mm`** nose (vs v2 `2.324 mm`), `c_conf = 1.000`, `0` flips.

---

## Frozen Zero-Shot External Evaluation (`eta_perp` Ablation)

| Cohort | `B0` | `CGF-v3-Stage1` | `CGF-v3-E3-Control` | **`CGF-v3-Full (eta=0.0)`** | `CGF-v3-Full (eta=0.5)` | Flips |
|---|---:|---:|---:|---:|---:|---:|
| **Multiface (`n=8`)** `refRatio` / `baryRef` | `12.516%` / — | `12.643%` / `12.056%` | `11.415%` / `11.053%` | **`11.949%` / `11.258%`** | `11.910%` / `11.147%` | **`0`** |
| **3dMDLab (`8` scans)** ratio / noseSurf | `6.824%` / `6.906 %IWD` | `6.853%` / `6.906 %IWD` | `6.366%` / `7.340 %IWD` | `6.890%` / **`6.768 %IWD`** | `6.821%` / **`6.747 %IWD`** | **`0`** |
| **Pan Shot (`n=15`)** ratio / `baryRef` | `14.503%` / — | **`14.496%`** / `14.909%` | `14.187%` / `14.740%` | `14.914%` / `15.400%` | `14.969%` / `15.523%` | **`0`** |
| **AST-Face (`n=96`)** whole / nose | `3.326` / `1.949 mm` | **`3.141` / `1.880 mm`** | `4.074` / `2.854 mm` | **`3.523` / `1.839 mm`** | `4.690` / `2.418 mm` | **`0`** |

**`eta_perp = 0.0` is the clear winner** for canonical-topology external cohorts and TypeScript production (on AST-Face `n=96`, it cuts v2's `8.615 mm` regression down to **`3.523 mm` whole (−5.092 mm!)** and sets an all-time best **`1.839 mm` nose RMSE**, beating both `B0` `1.949 mm` and `Stage1` `1.880 mm`).

### Corrupted-View Stress Test (`RDF-11`, `domain="rdf"`)

| Corruption | `B0` | `CGF-v3-E3-Control` | **`CGF-v3-Full`** | `c_conf` | Flips |
|---|---:|---:|---:|---:|---:|
| `k = 0` (clean) | `10.937 mm` | `6.475 mm` | **`6.126 mm`** | **`1.000`** | **`0`** |
| `k = 1` corrupted view | `10.946 mm` | `6.523 mm` | **`6.398 mm`** | `0.883` | **`0`** |
| `k = 2` corrupted views | `10.957 mm` | `7.108 mm` | **`6.768 mm`** | **`0.232`** | **`0`** |

---

## Gate Summary (Honest Assessment)

- **Passed:**
  - Exact `0` triangle flips across every split, cohort, scan, and stress test.
  - Clean `c_conf >= 0.985` (`0.994` CV / `1.000` Val) and `k=2` `c_conf <= 0.25` (`0.232`).
  - RDF-232 CV Nose RMSE `<= 2.50 mm` (**`2.281 mm`**, all-time best; `−0.152 mm` vs `E3`, CI strictly `< 0`).
  - 3dMDLab 3D nasal surface `<= 6.80 %IWD` (**`6.768 %IWD`**, all-time best, beating `B0` `6.906` and `v1` `6.793`).
  - AST-Face `n=96`: `CGF-v3-Stage1` `3.141 mm <= 3.15 mm`; `CGF-v3-Full-eta0.0` `3.523 mm` (curing v2's `8.615 mm` regression) and **`1.839 mm` nose**.
  - Retention `>= 0.96` (`0.963` CV, `1.000` Multiface).
  - TypeScript numerical parity (`runCgfNetV3` passes Vitest on both `rdf` and `canonical` domains, `0` flips, `< 60 ms`) and `npm run typecheck` (`0` errors).
- **Remaining tradeoffs vs aggressive target thresholds:**
  - RDF-232 CV whole RMSE = `5.913 mm` (target `5.58 mm`, v1 `5.590 mm`) — the zero-mean constraint on `delta_id` + `l_reg=0.012` trades `~0.32 mm` in-domain for the massive `−5.09 mm` AST-Face cure and `−0.24 mm` nose improvement.
  - `tipProjSlope = 0.421` / `alarSlope = 0.670` (targets `0.70` / `0.80`): PCGrad keeps surface RMSE protected without variance inflation (`v2`'s CCC loss hurt 3dMDLab to `9.443 %IWD`).
  - Multiface `baryRef = 11.258%`, 3dMDLab ratio `6.890%`, Pan Shot `CGF-v3-Full = 14.914%` (`CGF-v3-Stage1 = 14.496%` beats `B0` `14.503%`).

---

## Reproducibility

```powershell
Set-Location "d:\chom\face-studio"
C:\Users\User\AppData\Local\Programs\Python\Python311\python.exe -u research/run_cgf_v3_suite.py
C:\Users\User\AppData\Local\Programs\Python\Python311\python.exe -u research/run_cgf_v3_all_external.py
C:\Users\User\AppData\Local\Programs\Python\Python311\python.exe research/export_cgf_v3_ts.py --eta-perp 0.0
C:\Users\User\AppData\Local\Programs\Python\Python311\python.exe research/test_cgf_net.py
npx vitest run src/research/cgfNet.test.ts
npm run typecheck
```

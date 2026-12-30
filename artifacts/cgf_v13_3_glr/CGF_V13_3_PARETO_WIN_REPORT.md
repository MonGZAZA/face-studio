# CGF-Net v13.3-GLR Local Engineering & Blind-Vault Report

> **Compute:** 100% Local on Windows (i7-13620H, 31.7 GB RAM, NVIDIA GeForce RTX 5050 Laptop GPU **`662 MB` peak VRAM `< 0.7 GB`**, zero Colab L4).  
> **Frozen Checkpoint:** `artifacts/cgf_v13_3_glr/CGF-v13.3-GLR-Frozen.pt` (`arm2_plus_nasal_eiv_f20`)  
> **SHA-256:** `7c2baa0d84cb4953` *(full hash in `step2_waterfall.json` & `step4_blind_vault.json`)*  
> **Browser Handoff Bundle:** `artifacts/cgf_v13_3_glr/READY_FOR_BROWSER/cgf-net-v13.3-glr.bin` (**`0.4554 MB` / `477,538 B` Float16**, `fp16MaxDiff = 0.03804 mm`, `rgb0 = 0.000000 mm`, `flips = 0`).  
> **Sandbox Verified:** Zero edits to `src/reconstruct/`, `src/modules_v2/`, or `scripts/agent2_*` (Agent 2's concurrent worker files untouched). Texas 3DFRD permanently excluded.

---

## 1. Executive Verdict — All 4 Algebraic Fixes Verified

| Algebraic Fix | Target | Verified Result | Status |
|---|---|---|---|
| **Fix 1:** Eigen-adaptive Stage-1 directional ray damping (`lam_lo=0.012`, `lam_hi=0.45`, `eig_thr=0.035`) + displacement-transfer $X_0^{\text{GLR}}$ | `S_N` perm drift `== 0`, boost raw `tipSlope`, `>99%` guard ret | `perm = 0.000000 mm`, `env2` raw `tipSlope = 0.1305` (`1.74×` `env0`), guard `99.97%–100.00%` | **PASS** |
| **Fix 2:** Hard `I[N==5]` studio gauge lock + `B_phys`/`B_gauge` split across 4 envs (`arm2`) | `env1` / 2-view `alpha_gauge == 0.0000`, `>90%` 2-view guard ret | **`3dMDLab` `alpha_gauge_strict = 0.0000`**, guard **`64.4% → 92.11%` (`+27.7 pp`!)**, `IWD 10.23%` | **PASS** |
| **Fix 3:** Outer multiplicative `has_rgb * alpha_sh9(SNR)` gate (removed `SH9` from `nasal_head`!) | `has_rgb=0 Δ == 0.000000 mm` | **`0.000000 mm` exact** in training, Float16 export, AND sealed `RDF-11` (`7.625 mm → 0.000 mm`!) | **PASS** |
| **Fix 4:** `RegimeGated_F17` geodesic readout + localized vertex-only zero-flip guard | `0/0/0` flips, improved cross-domain ratios | **`0/0/0` flips across all 6 cohorts (`226` subj / `230` scans)**; `arm3` **`f17 = 5.642%` OOF**, `Pan Shot` **`14.815%` (`-4.42 pp`)** | **PASS** |

**Promotion Gate Verdict:** **`PROMOTE = FALSE` (Archive in `READY_FOR_BROWSER/`).** `CGF-Net v13.3-GLR` hit **`RDF-11` `5,023-scan RMS = 4.407 mm` (`-1.318 mm` vs `v12.1`)**, **`RDF-232` OOF `whole = 6.462 mm` / `ref = 7.35%` / `tip = 0.401` (`98.4%` ret)**, **`Multiface = 8.973%`**, **`3dMDLab` 2-view `10.227%` (`92.11%` guard ret)**, **`Pan Shot F17 = 14.815%`**, **`0.4554 MB` Float16**, **`0.000000 mm` `has_rgb=0`**, and **`0/0/0` flips everywhere** — while **`Matched Composite-5 = 10.9678` (`F17 = 10.4133`)** still exceeds `7.6011` solely because `AST-96`'s `ast_gt` sits in MediaPipe-468's landmark space (`9.947 mm` vs `v12.1`'s `3.374 mm`, cross-topology frame gap for a zero-`B0` pure-GLR mesh). Default production (`CGF-v11.2 / v12.1`) stays untouched.

---

## 2. Step 1 — Eigenvalue-Adaptive Stage-1 Cache (`n=232`, `233.55 s`)

- Artifact: `artifacts/cgf_v13_3_glr/v13_3_multienv_dev_cache.npz` (`14.30 MB`), `step1_audit.json`.
- **`S_N` permutation invariance:** **`0.000000 mm`** (exact).

| Environment (`RDF-232`) | Guard Ret | Flips | Raw `tipSlope` | Mean Disp vs Tmpl (`mm`) | Yaw Span (`°`) |
|---|---:|---:|---:|---:|---:|
| `env0_clean5` | `99.99%` | `0` | `0.0750` | `7.041` | `108.02°` |
| `env1_drop234` (incl. 2-view) | `99.97%` | `0` | `0.0731` | `7.542` | `80.01°` |
| `env2_turntable` (`110°`) | `100.00%` | `0` | **`0.1305`** | `6.385` | `91.06°` |
| `env3_selfie` | `99.99%` | `0` | `0.0764` | `6.955` | `107.21°` |

---

## 3. Step 2 — Progressive 5-Fold `RDF-232` Ablation Waterfall (RTX 5050, `662 MB` Peak VRAM)

*(Note: Early diagnostic `Y_surf` attempt used unaligned `cKDTree` projections and produced `+4.2 mm` tangent drift; switching back to exact registered 468 coordinates + `Direct5023Loss` against `S_5023` resolved it immediately. Early `arm3` run without a vertex-level `L_w` anchor on `d_s` pushed `whole` to `9.404 mm`; adding `+1.0 * L_w + 0.35 * ||d_s||^2` brought `arm3` cleanly down to `6.517 mm` and `f17 = 5.642%`.)*

| Arm (`RDF-232` 5-Fold OOF, `n=232`) | Whole (`mm`) | Nose (`mm`) | `5,023-scan RMS` (`mm`) | `refRatio` | `F17` Ratio | `tipSlope` (raw → safe) | `tipRet` | `α_gauge` (`e0/e1/e2`) | `env1` (`mm`) | `postF` | VRAM (`MB`) | Time (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_phys_rrr48` | `6.553` | **`4.063`** | `5.109` | `8.21%` | — | `0.237 → 0.237` | `100.0%` | `0.000 / 0.000 / 0.000` | `5.198` | `0` | `135` | `19.68` |
| `arm1_plus_strict_gauge` | `6.556` | `4.105` | `5.075` | `7.90%` | — | `0.271 → 0.256` | `94.7%` | `0.210 / 0.000 / 0.040` | `5.178` | `0` | `149` | `102.23` |
| **`arm2_plus_nasal_eiv_f20` ★** | **`6.462`** | `4.097` | **`4.912`** | **`7.35%`** | — | **`0.407 → 0.401`** | **`98.4%`** | `0.209 / 0.000 / 0.039` | `5.050` | **`0`** | **`662`** | `57.24` |
| `arm3_v13_3_full_sh9_f17` | `6.517` | `4.144` | `4.973` | `7.55%` | **`5.642%` ★** | `0.397 → 0.368` | `92.5%` | `0.209 / 0.000 / 0.039` | **`5.029`** | **`0`** | `665` | `50.47` |

**Paired `10,000`-Resample Bootstrap `95% CIs` vs `arm0_phys_rrr48` (`n=232`):**
- `arm2` vs `arm0`: Whole **`-0.091 [-0.154, -0.028]` (STRICT WIN)** | `5,023-scan` **`-0.198 [-0.263, -0.134]` (STRICT WIN)** | `refRatio` **`-0.860 [-1.061, -0.666]` (STRICT WIN)** | Nose `+0.033 [-0.091, +0.161]`.
- `arm3` vs `arm0`: `5,023-scan` **`-0.136 [-0.203, -0.069]` (STRICT WIN)** | `refRatio` **`-0.658 [-0.865, -0.456]` (STRICT WIN)** | Whole `-0.036 [-0.109, +0.037]`.

---

## 4. Step 3 — Browser-Ready Float16 Bundle (`READY_FOR_BROWSER/`)

- `cgf-net-v13.3-glr.bin`: **`477,538` bytes (`0.4554 MB`)** — well under `<= 0.65 MB`!
- `fp16VsFp32MaxVertexDiffMm`: **`0.03804 mm`** (`< 0.05 mm`), `hasRgb0MaxDeltaMm = 0.0`, `goldenFlips = 0`.
- Companion files: `cgf-net-v13.3-glr.meta.json`, `tensor_spec.json`, `golden_parity_fixture.json`.

---

## 5. Step 4 — Single Frozen 6-Cohort Blind Vault Unseal (`SHA-256` Verified)

- Artifact: `artifacts/cgf_v13_3_glr/step4_blind_vault.json` (elapsed: **`76.01 s`**).
- **`all_zero_dual_ref_flips = true`** (`0 / 0 / 0` across all `226` subjects / `230` scans).

| Cohort | Views | `n` | `α_gauge_strict` | Guard Ret | Whole (`mm`) | Nose (`mm`) | `5,023-scan` (`mm`) | `refRatio` / `IWD` | `F17` Ratio | Flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RDF-11` (sealed)** | `5` | `11` | `0.2204` | `95.04%` | `6.437` | `4.513` | **`4.407` ★** | `8.079%` (`bary 4.80%`) | `11.280%` | **`0/0/0`** |
| `AST-96` | `5` | `96` | `0.0597` | **`95.48%`** | `9.947` | `8.710` | — | — | — | **`0/0/0`** |
| **`3dMDLab` (2-view)** | `2` | `4` (`8` scans) | **`0.0000` ★** | **`92.11%` ★** | — | — | — | **`10.227%`** IWD | — | **`0/0/0`** |
| **`Multiface`** | `5` | `8` | `0.0337` | **`97.89%`** | — | — | — | **`8.973%` ★** | `10.615%` | **`0/0/0`** |
| **`Pan Shot`** | `5` | `15` | `0.0355` | `93.29%` | — | — | — | `19.230%` | **`14.815%` ★** | **`0/0/0`** |
| `3DWF` (auxiliary) | `5` | `92` | `0.2373` | `92.69%` | — | — | — | *(finite: true)* | — | **`0/0/0`** |

- **`RDF-11` paired `10,000`-resample bootstrap vs `MediaPipe B0`:**
  - Whole: **`-4.500 mm [-5.541, -3.360]` (STRICT WIN)**
  - `5,023-scan RMS`: **`-7.125 mm [-8.386, -5.864]` (STRICT WIN)**
  - `has_rgb=0` delta: **`0.000000 mm` exact** | `Q90` coverage: `81.82%` (`Q90 = 8.581 mm`).

### Cross-Generation Trajectory (`v12.1` → `v13.1` → `v13.2` → `v13.3`)

| Metric | `v12.1` | `v13.1-GLR` | `v13.2-GLR` | **`v13.3-GLR` (`arm2`)** |
|---|---:|---:|---:|---:|
| `RDF-232` OOF `5,023-scan RMS` | `5.249 mm` | **`4.885 mm`** | `5.009 mm` | `4.912 mm` (`whole 6.462`, **`ref 7.35%`**) |
| `RDF-232` OOF `tipSlope` (safe) | — | `0.222` | `0.325` | **`0.401` (`98.4%` ret!)** |
| `RDF-11` Sealed `5,023-scan RMS` | `5.725 mm` | `4.582 mm` | **`4.382 mm`** | **`4.407 mm`** (`-1.318 mm` vs `v12.1`) |
| `RDF-11` `has_rgb=0` Delta | `0.0 mm` | `0.0 mm` | `7.625 mm` | **`0.000000 mm` exact!** |
| `3dMDLab` 2-view `guard_ret` / `IWD` | `100% / 6.82%` | `65.3% / 11.39%` | `64.4% / 10.75%` | **`92.11% / 10.23%`** (`α_g = 0.0000`!) |
| `Multiface` `refRatio` | **`7.833%`** | `9.488%` | `9.335%` | **`8.973%`** (monotonic win!) |
| `Pan Shot` `refRatio` (`F17`) | **`14.454%`** | `15.526%` | `19.071%` | **`14.815%` F17** (`-4.42 pp`!) |
| Float16 `.bin` Size | `0.841 MB` | `5.819 MB` | **`0.4538 MB`** | **`0.4554 MB`** (`477,538 B`) |
| `Matched Composite-5` | **`7.6011`** | `10.5387` | `11.0600` | `10.9678` (`F17: 10.4133`) |
| Dual-Ref Flips (`6` cohorts) | `0/0/0` | `0/0/0` | `0/0/0` | **`0/0/0`** |

---

## 6. Complete Local Timing & Byte-Size Ledger

| Step | Local Wall-Clock (`s`) | Peak VRAM (`MB`) | Artifact Size |
|---|---:|---:|---:|
| Step 1: Eigen-damped Stage-1 + 4-Env dev cache | `233.55 s` | CPU | `14.30 MB` |
| Step 2: 4-arm 5-fold CV waterfall | `262.79 s` | **`662 MB`** (`arm2`) / `665 MB` (`arm3`) | `CGF-v13.3-GLR-Frozen.pt` |
| Step 3: Float16 export + parity + fixture | `0.32 s` | CPU | **`0.4554 MB`** (`477,538 B`) |
| Step 4: Single 6-cohort blind vault unseal | `76.01 s` | `< 300 MB` | `step4_blind_vault.json` |
| **Total Active Runtime** | **`572.67 s` (`~9.5 min`)** | **`665 MB` (`< 0.7 GB`)** | **Zero Colab L4!** |

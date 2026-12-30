# CGF-Net v13.2-GLR Local Engineering & Blind-Vault Report

> **Compute:** 100% Local on Windows (i7-13620H, 31.7 GB RAM, NVIDIA GeForce RTX 5050 Laptop GPU **`852 MB` peak VRAM `< 1.0 GB`**, zero Colab L4).  
> **Frozen Checkpoint:** `artifacts/cgf_v13_2_glr/CGF-v13.2-GLR-Frozen.pt` (`arm3_v13_2_full_sh9_f17`)  
> **SHA-256:** `9c2d15e2e58ad890` *(full hash in `step2_waterfall.json` & `step4_blind_vault.json`)*  
> **Browser Handoff Bundle:** `artifacts/cgf_v13_2_glr/READY_FOR_BROWSER/cgf-net-v13.2-glr.bin` (**`0.4538 MB` / `475,880 B` Float16**, **`-92.2%`** vs `v13.1-GLR`'s `5.819 MB`, **`-46.0%`** vs `v12.1`'s `0.841 MB`!)  
> **Sandbox Verified:** Zero edits to `src/*`, `scripts/agent2_*`, `artifacts/agent2_*`, or `src/modules_v2/`. Texas 3DFRD permanently excluded.

---

## 1. Executive Verdict

`CGF-Net v13.2-GLR` delivered **three new all-time project records** — **`RDF-11` `5,023-scan RMS = 4.382 mm`**, **`RDF-11` `refRatio MAPE = 7.118%`**, and **`0.4538 MB` Float16 browser payload** — plus **dead-center `RDF-11` `Q90` coverage (`90.91%`, `10/11`)**, **`0.000000 mm` `S_N` permutation invariance**, **`0/0/0` dual-reference triangle flips across all 6 cohorts (`226` subjects / `230` scans)**, and **`alpha_gauge` cleanly collapsing to `0.0027–0.0484`** on every external 5-view cohort!

**Promotion Gate Verdict:** **`PROMOTE = FALSE` (Archive in `READY_FOR_BROWSER/`).** While `v13.2-GLR` crushed `v12.1` on `RDF-11` (`-1.343 mm` scan RMS, `-1.382 pp` `refRatio`), improved `AST-96` (`9.726 → 9.636 mm`), `3dMDLab` 2-view (`11.388% → 10.749%`), and `Multiface` (`9.488% → 9.335%`), **`Matched Composite-5 = 11.0600`** still trails `7.6011` — revealing two concrete root causes:
1. **`SH9` zero-input shift (`has_rgb0_max_delta_mm = 7.625 mm`):** Passing `SH9` through `nasal_head` helped `RDF-11` hit `4.382 mm` / `7.118%` when `SH9` was present, but hurt `AST-96` nose (`6.097 → 8.514 mm`) and `Pan Shot` (`15.526% → 19.071%`) when `SH9` was zeroed!
2. **Coordinate-frame gauge gap on `AST-96`:** `RDF-11` `5,023-scan RMS` (`4.382 mm` vs `5.725 mm` `v12.1`) proves `GLR-v4 Small` captures true 3D surface geometry far better than MediaPipe-478, whereas `AST-96`'s `ast_gt` target sits in MediaPipe's canonical 468-landmark frame (~`6 mm` cross-topology offset for a zero-`B0` pure-GLR mesh).

---

## 2. Step 1 — Canonical Geometric Base $X_0^{\text{GLR}}$ & 4-Environment Dev Cache

- Artifacts: `W_geo_canonical_v13_2.npz` (`29.95 KB`, `nnz = 3,744`, static `k=8` Gaussian weights, **zero `RDF-232` target fitting**), `v13_2_multienv_dev_cache.npz` (`13.31 MB`, `n=232`), `step1_multienv_audit.json`.
- Derived canonical 663 indices: `tip=1`, `subnasale=148`, `bridge=48`, `ala_l=417`, `ala_r=71`, `icd_l=46`, `icd_r=393`, `ocd_l=36`, `ocd_r=383`.
- **`S_N` permutation invariance:** **`0.000000 mm`** (exact).
- Runtime: **`154.46 s`**.

| Environment (`RDF-232`, `n=232`) | Guard Retention | Post-Guard Flips | Mean Disp vs Tmpl (`mm`) | Mean Yaw Span (`°`) |
|---|---:|---:|---:|---:|
| `env0_clean5` | **`99.99%`** | **`0`** | `6.774` | `107.22°` |
| `env1_drop234` (incl. 2-view!) | **`99.99%`** | **`0`** | `6.982` | `78.88°` |
| `env2_turntable` (`110°`) | **`100.00%`** | **`0`** | `6.115` | `91.29°` |
| `env3_selfie` (`κ ∈ [0.008, 0.018]`) | **`99.99%`** | **`0`** | `6.697` | `106.42°` |

---

## 3. Step 2 — Progressive 5-Fold `RDF-232` Ablation Waterfall (`lam=700`, RTX 5050 `< 1 GB` VRAM)

| Arm (`RDF-232` 5-Fold OOF, `n=232`) | Whole (`mm`) | Nose (`mm`) | `5,023-scan RMS` (`mm`) | `refRatio` | `tipSlope` (raw → safe) | `tipRet` | `alaSlope` | `α_gauge` | `env1` (`mm`) | Pre-F | Post-F | VRAM (`MB`) | Time (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_canon_x0_rrr48` | `6.626` | `4.184` | `5.147` | `8.23%` | `0.207 → 0.207` | `100.0%` | `0.485` | `0.000` | `5.317` | `4,755` | `0` | `131` | `90.06` |
| `arm1_multienv_bgauge` | `6.611` | **`4.058`** | `5.152` | `8.21%` | `0.254 → 0.236` | `92.9%` | `0.532` | `0.022` | `5.250` | `5,397` | `0` | `146` | `47.21` |
| `arm2_nasal_eiv_f20` | `6.517` | `4.070` | **`5.002`** | `7.97%` | **`0.409 → 0.399`** | `97.6%` | `0.539` | `0.045` | `5.070` | **`2,616`** | `0` | `852` | `57.27` |
| **`arm3_v13_2_full_sh9_f17` ★** | **`6.510`** | `4.101` | `5.009` | **`7.88%`** | `0.339 → 0.325` | `95.9%` | **`0.548`** | `0.034` | **`5.015`** | `2,938` | **`0`** | `852` | `54.87` |

*Paired `10,000`-resample bootstrap `95% CIs` vs `arm0_canon_x0_rrr48` (`n=232`):*
- `arm2` vs `arm0`: Whole **`-0.110 [-0.203, -0.016]` (STRICT WIN)** | `5,023-scan` **`-0.145 [-0.228, -0.061]` (STRICT WIN)** | Nose `-0.114 [-0.285, +0.065]` | `refRatio` `-0.261 [-0.642, +0.107]`.
- `arm3` vs `arm0`: Whole **`-0.116 [-0.206, -0.029]` (STRICT WIN)** | `5,023-scan` **`-0.138 [-0.212, -0.064]` (STRICT WIN)** | Nose `-0.083 [-0.259, +0.100]` | `refRatio` `-0.344 [-0.777, +0.095]`.

*(Earlier `lam=350` ablation achieved `5.016 mm` / `tip 0.288` at `1,280 MB` VRAM; `lam=150` under-regularized to `5.078 mm` at `852 MB` VRAM; `lam=700` won overall on `whole`, `scan5023`, `env1`, and `tip` at `852 MB` peak VRAM.)*

---

## 4. Step 3 — Browser-Ready Float16 Bundle (`READY_FOR_BROWSER/`)

- `cgf-net-v13.2-glr.bin`: **`475,880` bytes (`0.4538 MB`)** — **92.2% smaller** than `v13.1-GLR` (`5.819 MB`)!
- `fp16VsFp32MaxVertexDiffMm`: **`0.01887 mm`** (`< 0.05 mm` target), `goldenFlips = 0`.
- Key tensor breakdown (`tensor_spec.json`):

| Tensor | Shape | Float16 Size (`KB`) |
|---|---|---:|
| `U_rrr` | `[2676, 48]` | `250.88 KB` |
| `V_rrr` | `[48, 1404]` | `131.62 KB` |
| `net.gauge_v` | `[16, 1404]` | `43.88 KB` |
| `net.res_phys.0.weight` | `[64, 100]` | `12.50 KB` |
| `net.res_phys.3.weight` | `[48, 64]` | `6.00 KB` |
| `x_mu` + `x_sd` | `2 × [1, 2676]` | `10.46 KB` |
| `b_rrr` + `nasal_w` + `gauge_u` + norms + gates + `nasal_head` | misc | `9.40 KB` |
| **Total** | | **`464.73 KB` (`0.4538 MB`)** |

Also exported: `cgf-net-v13.2-glr.meta.json`, `tensor_spec.json`, `golden_parity_fixture.json` (3 `RDF-232` OOF subjects for Agent 2 Vitest parity).

---

## 5. Step 4 — Single Frozen 6-Cohort Blind Vault Unseal (`SHA-256` Verified)

- Artifact: `artifacts/cgf_v13_2_glr/step4_blind_vault.json` (elapsed: **`69.66 s`**).
- **`all_zero_dual_ref_flips = true`** (`0 / 0 / 0` across all `226` subjects / `230` scans).

| Cohort | Views | `n` | `α_gauge` | Guard Ret | Whole (`mm`) | Nose (`mm`) | `5,023-scan RMS` (`mm`) | `refRatio` / `IWD` | `baryRef` | Flips (T/S1/B0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RDF-11` (sealed)** | `5` | `11` | `0.0337` | `95.11%` | **`6.406`** | `4.612` | **`4.382` ★** | **`7.118%` ★** | `5.132%` | **`0/0/0`** |
| `AST-96` | `5` | `96` | **`0.0027`** | `93.79%` | `9.636` | `8.514` | — | — | — | **`0/0/0`** |
| `3dMDLab` (native 2-view) | `2` | `4` (`8` scans) | `0.4077` | `64.44%` | — | — | — | **`10.749%`** IWD | — | **`0/0/0`** |
| `Multiface` | `5` | `8` | **`0.0073`** | `92.86%` | — | — | — | **`9.335%`** | — | **`0/0/0`** |
| `Pan Shot` | `5` | `15` | **`0.0185`** | `90.37%` | — | — | — | `19.071%` | — | **`0/0/0`** |
| `3DWF` (auxiliary) | `5` | `92` | **`0.0484`** | `94.32%` | — | — | — | *(finite: true)* | — | **`0/0/0`** |

- **`RDF-11` paired `10,000`-resample bootstrap vs `MediaPipe B0`:**
  - Whole: **`-4.531 mm [-5.570, -3.383]` (STRICT WIN)**
  - `5,023-scan RMS`: **`-7.149 mm [-8.449, -5.841]` (STRICT WIN)**
  - **`Q90` coverage:** **`90.91%` (`10/11`)** at `Q90 = 8.578 mm` (dead-center in `86%–94%`!).
- **Cross-Generation Comparison:**

| Metric | `CGF-v12.1-Commercial` | `CGF-v13.0-GLR` | `CGF-v13.1-GLR` | **`CGF-v13.2-GLR` (`arm3`)** |
|---|---:|---:|---:|---:|
| **`RDF-11` `5,023-scan RMS`** | `5.725 mm` | `5.947 mm` | `4.582 mm` | **`4.382 mm` (`-1.343 mm` vs `v12.1`!)** |
| **`RDF-11` `refRatio` MAPE** | `8.500%` | `7.735%` | `7.453%` | **`7.118%` (`-1.382 pp` vs `v12.1`!)** |
| `RDF-11` `Q90` Coverage | — | — | `81.82%` | **`90.91%` (`10/11`)** |
| `AST-96` Whole (`mm`) | **`3.374 mm`** | — | `9.726 mm` | `9.636 mm` (`-0.090` vs `v13.1`) |
| `3dMDLab` 2-view (`IWD`) | **`6.819%`** | — | `11.388%` | `10.749%` (`-0.639` vs `v13.1`) |
| `Multiface` `refRatio` | **`7.833%`** | — | `9.488%` | `9.335%` (`-0.153` vs `v13.1`) |
| `Pan Shot` `refRatio` | **`14.454%`** | — | `15.526%` | `19.071%` (`SH9=0` shift) |
| **Float16 `.bin` Size** | `0.841 MB` | `0.820 MB` | `5.819 MB` | **`0.4538 MB` (`-92.2%` vs `v13.1`!)** |
| **`Matched Composite-5`** | **`7.6011`** | — | `10.5387` | `11.0600` (`promote = false`) |
| **Dual-Ref Flips (`6` cohorts)** | `0/0/0` | `0/0/0` | `0/0/0` | **`0/0/0`** |

---

## 6. Complete Local Timing & Byte-Size Ledger

| Step | Local Wall-Clock (`s`) | Peak VRAM (`MB`) | Artifact Size |
|---|---:|---:|---:|
| Step 1: Canonical `W_geo` + 4-Env dev cache (`n=232`) | `154.46 s` | CPU | `29.95 KB` + `13.31 MB` |
| Step 2: 4-arm 5-fold CV waterfall (`lam=700`) | `290.97 s` | **`852 MB`** | `CGF-v13.2-GLR-Frozen.pt` |
| Step 3: Float16 export + parity + fixture | `0.25 s` | CPU | **`0.4538 MB`** (`475,880 B`) |
| Step 4: Single 6-cohort blind vault unseal | `69.66 s` | `< 300 MB` | `step4_blind_vault.json` |
| **Total Active Runtime** | **`515.34 s` (`~8.6 min`)** | **`852 MB` (`< 1 GB`)** | **Zero Colab L4!** |

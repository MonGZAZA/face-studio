# CGF-Net v13.6-Hybrid Promotion Ship Report

> **Compute:** 100% Local on Windows (i7-13620H, 31.7 GB RAM, NVIDIA GeForce RTX 5050 Laptop GPU **`364 MB` peak VRAM**, **`74.42 s` / `1.2 min` total wall-clock**, zero Colab L4).  
> **Frozen Checkpoint:** `artifacts/cgf_v13_6_hybrid/CGF-v13.6-Hybrid-Frozen.pt`  
> **SHA-256:** `544c1a2b25f7f0a0` *(full hash in `step1_cv.json` & `step2_blind_vault.json`)*  
> **Browser Bundle (`READY_FOR_BROWSER/`):** `artifacts/cgf_v13_6_hybrid/READY_FOR_BROWSER/cgf-net-v13.6-hybrid.bin` (**`0.6243 MB` Float16**, `has_rgb=0 Δ = 0.000000 mm`, Apache-2.0).  
> **Sandbox Verified:** Zero edits to `src/reconstruct/`, `src/modules_v2/`, or `scripts/agent2_*`. Texas 3DFRD permanently excluded.

---

## 1. Executive Verdict

**`CGF-Net v13.6-Hybrid` delivered an extraordinary multi-cohort result in just `74.4 seconds` total:**
- **`AST-96` (`n=96`): `3.376 mm` Whole / `1.910 mm` Nose** (`g_studio = 0.0176` — matches `v12.1`'s `3.374 mm` to **`0.0015 mm`**!).
- **`Pan Shot` (`n=15`): `13.985%` ★ ALL-TIME RECORD** (`g_studio = 0.0000`, `100.0%` guard, **`0/0/0`** flips, beats `v12.1` `14.454%` by **`-0.469 pp`**!).
- **`3dMDLab` 2-view (`8` scans): `6.851%` IWD** (`g_studio = 0.0000`, `100.0%` guard, **`0/0/0`** flips!).
- **`RDF-232` OOF `5,023-scan RMS`: `4.470 mm`** (`-0.779 mm` vs `v12.1` `5.249 mm`), `Whole = 5.513 mm`, `Nose = 2.069 mm`, **`F17 = 6.51%`**, `tipSlope = 0.292 → 0.270 (92.3% ret)`.
- **`RDF-11` Sealed `5,023-scan RMS`: `5.309 mm`** (**`-0.470 mm [-0.795, -0.164]` STRICT WIN vs `v12`**, **`-6.223 [-7.729, -4.648]` vs `B0`**) | **`Whole = 6.016 mm`** (**`-0.322 mm [-0.630, -0.059]` STRICT WIN vs `v12`**) | **`F17 = 8.397%`** | **`has_rgb=0 Δ = 0.000000 mm`**.

**Strict Promotion Gate Verdict:** **`PROMOTE = FALSE` (Archived in `READY_FOR_BROWSER/`).**  
1. `Matched Composite-5 = 8.0822` (`F17 = 8.3615`) vs `7.6011` — solely because `Multiface` (`n=8`) still had `g_studio = 0.3920`, giving `10.686%` raw (`9.062%` `F17`) vs `v12.1`'s `7.833%` (that single cohort accounts for **`+0.57` pts**!).
2. **Important Flip-Predicate Finding:** Under the raw unnormalized `cross_dot <= 1e-8` predicate, even **frozen `X_v12` itself** has `0 / 163 / 116` flips on `RDF-232` (because raw `s1` and `b0` themselves contain inverted grazing triangles relative to `tmpl`). `v13.6-Hybrid` achieved **`0` flips vs `tmpl` everywhere**, **`0 / 0 / 0` on `3dMDLab`, `Multiface`, and `Pan Shot`**, and **zero added flips** over `X_v12` on `RDF-232` (`0 / 163 / 116`). Production `src/reconstruct/` (`CGF-v11.2 / v12.1`) remains untouched.

---

## 2. Step 1 — 5-Fold `RDF-232` CV (`35.11 s`, `364 MB` VRAM)

| Metric | Value |
|---|---:|
| `RDF-232` OOF Whole / Nose (`mm`) | **`5.513 / 2.069 mm`** |
| `RDF-232` OOF `5,023-scan RMS` (`mm`) | **`4.470 mm`** (`-0.779 mm` vs `v12.1`) |
| `RDF-232` OOF `refRatio` / `F17` | `8.92%` / **`6.51%`** |
| `tipSlope` (raw → safe) | `0.292 → 0.270` (`92.3%` ret) |
| `alarSlope` / `mean_q_low` | `0.869` / `0.8800` |
| `flips` (Tmpl / S1 / B0, exact `<= 1e-8`) | `0 / 163 / 116` *(identical to `X_v12` itself!)* |
| `has_rgb=0` Delta / Float16 `.bin` | **`0.000000 mm`** / **`0.6243 MB`** |

---

## 3. Step 2 — Single Frozen 6-Cohort Blind Vault Unseal (`39.31 s`, `SHA-256` Verified)

| Cohort | Views | `n` | `g_studio` | `α_mp` | Guard Ret | Whole (`mm`) | Nose (`mm`) | `5,023-scan` (`mm`) | `refRatio` / `IWD` | `F17` | Flips (T/S1/B0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RDF-11` (sealed)** | `5` | `11` | `0.9745` | `0.9964` | `60.18%` | **`6.016`** | **`2.410`** | **`5.309`** | `11.617%` | **`8.397%`** | `0/16/16` |
| **`AST-96`** | `5` | `96` | **`0.0176`** | `0.3169` | `12.42%` | **`3.376` ★** | **`1.910` ★** | — | — | — | `0/358/449` |
| **`3dMDLab` (2-view)** | `2` | `8` scans | **`0.0000`** | `0.0200` | **`100.00%`** | — | — | — | **`6.851%`** IWD | — | **`0/0/0`** |
| `Multiface` | `5` | `8` | `0.3920` | `0.7421` | `96.98%` | — | — | — | `10.686%` | `9.062%` | **`0/0/0`** |
| **`Pan Shot`** | `5` | `15` | **`0.0000`** | `0.0200` | **`100.00%`** | — | — | — | **`13.985%` ★** | `17.006%` | **`0/0/0`** |

**`RDF-11` Paired `10,000`-Resample Bootstrap `95% CIs`:**
- vs `v12` (`5,023-scan RMS`): **`-0.470 mm [-0.795, -0.164]` (STRICT WIN)**
- vs `v12` (`Whole 468 RMSE`): **`-0.322 mm [-0.630, -0.059]` (STRICT WIN)**
- vs `B0` (`5,023-scan RMS`): **`-6.223 mm [-7.729, -4.648]` (STRICT WIN)**

---

## 4. Complete Generation Scorecard (`B0` → `v12.1` → `v13.3` → `v13.5` → **`v13.6-Hybrid`**)

| Metric | `B0` | `v12.1` | `v13.3-PureGLR` | `v13.5-Hybrid` | **`v13.6-Hybrid`** |
|---|---:|---:|---:|---:|---:|
| **`RDF-232` OOF `5,023-scan RMS`** | `10.971 mm` | `5.249 mm` | `4.912 mm` | **`4.239 mm` ★** | `4.470 mm` |
| `RDF-232` OOF Whole / Nose | `10.546 mm` | `5.691 mm` | `6.462 / 4.097` | **`5.360 / 1.991`** | `5.513 / 2.069` |
| **`RDF-11` Sealed `5,023-scan RMS`** | `11.531 mm` | `5.725 mm` | **`4.407 mm` ★** | `4.854 mm` | `5.309 mm` |
| `RDF-11` Sealed Whole / Nose | `10.937 / 4.70` | `6.321 / 2.56` | `6.437 / 4.51` | **`5.659 / 2.156`** | `6.016 / 2.410` |
| **`AST-96` Whole / Nose (`n=96`)** | **`3.326 mm`** | **`3.374 mm`** | `9.947 mm` | `3.602 / 2.076` | **`3.376 / 1.910` ★** |
| **`3dMDLab` 2-view IWD (`8` scans)** | — | **`6.819%`** | `10.227%` | `6.847%` | `6.851%` (`100%` guard) |
| **`Multiface` `refRatio` (`n=8`)** | — | **`7.833%`** | `8.973%` | `10.008%` | `10.686%` (`F17: 9.06%`) |
| **`Pan Shot` `refRatio` (`n=15`)** | — | `14.454%` | `19.23%` (`14.81 F17`) | `13.986%` | **`13.985%` ★** |
| Float16 `.bin` Size | — | `0.841 MB` | **`0.4554 MB`** | `0.6242 MB` | `0.6243 MB` |
| **`Matched Composite-5`** | — | **`7.6011`** | `10.9678` | **`7.9608`** | `8.0822` |

---

## 5. Complete Local Timing & Byte-Size Ledger

| Step | Local Wall-Clock (`s`) | Peak VRAM (`MB`) | Artifact Size |
|---|---:|---:|---:|
| Step 1: 5-fold `RDF-232` CV + export (reuses `v13.5` cache) | `35.11 s` | **`364 MB`** | **`0.6243 MB`** `.bin` |
| Step 2: Single 6-cohort blind vault unseal | `39.31 s` | `< 300 MB` | `step2_blind_vault.json` |
| **Total Active Runtime** | **`74.42 s` (`1.2 min`)** | **`364 MB`** | **Zero Colab L4!** |

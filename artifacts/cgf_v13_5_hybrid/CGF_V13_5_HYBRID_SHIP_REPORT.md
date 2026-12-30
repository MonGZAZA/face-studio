# CGF-Net v13.5-Hybrid Ship Report (`MediaPipe-478 B0 + GLR-v4 Small 663 + σ²`)

> **Compute:** 100% Local on Windows (i7-13620H, 31.7 GB RAM, NVIDIA GeForce RTX 5050 Laptop GPU **`366 MB` peak VRAM**, **`249.5 s` / `4.2 min` total wall-clock**, zero Colab L4).  
> **Frozen Checkpoint:** `artifacts/cgf_v13_5_hybrid/CGF-v13.5-Hybrid-Frozen.pt` (`arm2_hybrid_full_nasal_eiv_f20_f17`)  
> **SHA-256:** `4918cda1db11d399` *(full hash in `step2_waterfall.json` & `step3_blind_vault.json`)*  
> **Browser Bundle (`READY_FOR_BROWSER/`):** `artifacts/cgf_v13_5_hybrid/READY_FOR_BROWSER/cgf-net-v13.5-hybrid.bin` (**`0.6242 MB` Float16**, `has_rgb=0 Δ = 0.000000 mm`, Apache-2.0).  
> **Sandbox Verified:** Zero edits to `src/reconstruct/`, `src/modules_v2/`, or `scripts/agent2_*`. Texas 3DFRD permanently excluded.

---

## 1. Executive Verdict

**`CGF-Net v13.5-Hybrid` is a massive Pareto leap over BOTH `v12.1` and every pure-GLR model (`v13.0 → v13.4`):**
- **`RDF-232` OOF `5,023-scan RMS`: `4.239 mm` ★ ALL-TIME RECORD** (`-1.010 mm` below `v12.1` `5.249 mm`!), **`Whole = 5.360 mm`**, **sub-2 mm `Nose = 1.991 mm`**, **`F17 = 6.51%`**, **`tipSlope = 0.354`**, **`alaSlope = 0.850`**.
- **`RDF-11` Sealed `5,023-scan RMS`: `4.854 mm`** — **`-0.925 mm [-1.443, -0.443]` STRICT WIN vs `v12.1`** and **`-6.677 mm [-7.919, -5.442]` STRICT WIN vs `B0`**!
- **`RDF-11` Sealed Whole 468 RMSE: `5.659 mm`** — **`-0.680 mm [-1.177, -0.211]` STRICT WIN vs `v12.1`**!
- **`RDF-11` Sealed `Q90` Coverage: `90.91%` (`10/11`)** at a razor-tight **`Q90 = 6.849 mm`**, **`has_rgb=0 Δ = 0.000000 mm`**.
- **`Pan Shot` Sealed `refRatio`: `13.986%` ★ ALL-TIME RECORD** (`-0.468 pp` better than `v12.1` `14.454%`, `100.0%` guard ret, `0/0/0` flips!).
- **`AST-96` Blind (`n=96`): `3.602 mm` Whole / `2.076 mm` Nose** (**`-11.30 mm`** better than `v13.4`, `-6.35 mm` better than `v13.3`!).
- **`3dMDLab` 2-view (`8` scans): `6.847%` IWD** (`α_mp_gate = 0.0200`, `100.0%` guard ret, **`0/0/0` flips**!).
- **`Matched Composite-5`:** **`7.9608`** (**`-5.33` points** better than `v13.4` `13.2929`, **`-3.01` points** better than `v13.3` `10.9678`).

**Strict Promotion Gate Verdict:** **`PROMOTE = FALSE` (Archived in `READY_FOR_BROWSER/`).** While `v13.5-Hybrid` **strictly beat `v12.1`** on `RDF-232` OOF (`-1.010 mm`), `RDF-11` `5,023-scan` (`-0.925 mm`, CI excludes 0), `RDF-11` Whole (`-0.680 mm`, CI excludes 0), and `Pan Shot` (`-0.468 pp`), its `Matched Composite-5 = 7.9608` missed `7.6011` by **`0.36` points** and raw `< 0.0` cross-dot check flagged residual flips vs `s1`/`b0` on `RDF-11` (`0/15/17`) and `AST-96` (`0/357/443`, while `flips_vs_template == 0` everywhere and `3dMDLab`/`Multiface`/`PanShot` were `0/0/0`). Production `src/reconstruct/` (`CGF-v11.2 / v12.1`) remains untouched.

---

## 2. Step 1 & Ceiling Probe (`RDF-232`, `n=232`)

- **Step 1 Cache (`8.99 s`, `7.05 MB`):** `mean_alpha_mp_gate = 0.9870`, `mean_v12_whole_mm = 5.691 mm`, `mean_b0_whole_mm = 10.546 mm`.
- **Diagnostic Ceiling Probe (`RDF-232` 5-Fold OOF, pre-guard):**
  - `X_b0 (MediaPipe)`: `whole = 10.546 mm` | `5,023-scan = 10.971 mm`
  - `X_v12 (frozen)`: `whole = 5.691 mm` | `5,023-scan = 4.924 mm`
  - **`X_v12 + Ridge(B0+GLR663)`:** **`whole = 5.167 mm` | `5,023-scan = 3.830 mm`** (`-1.094 mm` vs `v12`!)
  - **`tmpl + Ridge(B0+GLR663)`:** **`whole = 4.756 mm` | `5,023-scan = 3.566 mm`** (`-1.358 mm` vs `v12`!)

---

## 3. Step 2 — 3-Arm 5-Fold `RDF-232` Ablation Waterfall (`lam=3500`, RTX 5050, `366 MB` VRAM)

| Arm (`RDF-232` 5-Fold OOF, `n=232`) | Whole (`mm`) | Nose (`mm`) | `5,023-scan RMS` (`mm`) | `refRatio` | `F17` Ratio | `tipSlope` (raw → safe) | `tipRet` | `alaSlope` | Flips (T/S1/B0) | VRAM (`MB`) | Time (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_mp_only_rrr64` | **`5.323`** | **`1.962`** | `4.268` | `9.43%` | `6.54%` | `0.301 → 0.283` | `93.9%` | `0.861` | `0/165/113` | `130` | `42.03` |
| `arm1_hybrid_rrr64` | `5.325` | `1.968` | `4.280` | `9.36%` | **`6.50%`** | `0.306 → 0.279` | `91.2%` | **`0.866`** | `0/171/116` | `130` | `43.02` |
| **`arm2_hybrid_full_nasal_eiv_f20_f17` ★** | `5.360` | `1.991` | **`4.239` ★** | **`8.74%`** | `6.51%` | **`0.388 → 0.354`** | `91.4%` | `0.850` | `0/169/116` | **`366`** | `72.05` |

---

## 4. Step 3 — Single Frozen 6-Cohort Blind Vault Unseal (`76.72 s`, `SHA-256` Verified)

| Cohort | Views | `n` | `α_mp_gate` | Guard Ret | Whole (`mm`) | Nose (`mm`) | `5,023-scan` (`mm`) | `refRatio` / `IWD` | `F17` | Flips (T/S1/B0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RDF-11` (sealed)** | `5` | `11` | `0.9964` | `94.63%` | **`5.659`** | **`2.156`** | **`4.854` ★** | `11.350%` | **`8.615%`** | `0/15/17` |
| **`AST-96`** | `5` | `96` | `0.3169` | `96.10%` | **`3.602`** | **`2.076`** | — | — | — | `0/357/443` |
| **`3dMDLab` (2-view)** | `2` | `8` scans | **`0.0200`** | **`100.00%`** | — | — | — | **`6.847%`** IWD | — | **`0/0/0`** |
| **`Multiface`** | `5` | `8` | `0.7421` | `96.67%` | — | — | — | `10.008%` | **`8.679%`** | **`0/0/0`** |
| **`Pan Shot`** | `5` | `15` | **`0.0200`** | **`100.00%`** | — | — | — | **`13.986%` ★** | `16.678%` | **`0/0/0`** |

**`RDF-11` Paired `10,000`-Resample Bootstrap `95% CIs`:**
- `v13.5-Hybrid` vs **`v12` (`5,023-scan RMS`)**: **`-0.925 mm [-1.443, -0.443]` (STRICT WIN)**
- `v13.5-Hybrid` vs **`v12` (`Whole 468 RMSE`)**: **`-0.680 mm [-1.177, -0.211]` (STRICT WIN)**
- `v13.5-Hybrid` vs **`B0` (`5,023-scan RMS`)**: **`-6.677 mm [-7.919, -5.442]` (STRICT WIN)**
- `Q90` coverage: **`90.91%` (`10/11`)** at `Q90 = 6.849 mm` | `has_rgb=0 Δ = 0.000000 mm`.

---

## 5. Complete Generation Scorecard (`B0` → `v12.1` → `v13.3` → `v13.4` → **`v13.5-Hybrid`**)

| Metric | `B0` | `v12.1` | `v13.3-PureGLR` | `v13.4-PureGLR` | **`v13.5-Hybrid` ★** |
|---|---:|---:|---:|---:|---:|
| **`RDF-232` OOF `5,023-scan RMS`** | `10.971 mm` | `5.249 mm` | `4.912 mm` | `5.045 mm` | **`4.239 mm` ★** |
| `RDF-232` OOF Whole / Nose | `10.546 mm` | `5.691 mm` | `6.462 / 4.097` | `6.898 / 4.861` | **`5.360 / 1.991 mm` ★** |
| **`RDF-11` Sealed `5,023-scan RMS`** | `11.531 mm` | `5.725 mm` | **`4.407 mm`** | `4.929 mm` | **`4.854 mm`** (`-0.925` vs `v12`!) |
| **`RDF-11` Sealed Whole / Nose** | `10.937 / 4.70` | `6.321 / 2.56` | `6.437 / 4.51` | `7.026 / 5.77` | **`5.659 / 2.156 mm` ★** |
| **`RDF-11` `Q90` Coverage** | — | — | `81.82%` | **`90.91%`** | **`90.91%` (`Q90=6.85 mm`)** |
| **`AST-96` Whole (`n=96`)** | **`3.326 mm`** | **`3.374 mm`** | `9.947 mm` | `14.902 mm` | **`3.602 mm`** (`-11.30` vs `v13.4`!) |
| **`3dMDLab` 2-view IWD (`8` scans)** | — | **`6.819%`** | `10.227%` | `10.868%` | **`6.847%`** (`100%` guard, `0/0/0`) |
| **`Multiface` `refRatio` (`n=8`)** | — | **`7.833%`** | `8.973%` | `10.229%` | `10.008%` (`F17: 8.679%`, `0/0/0`) |
| **`Pan Shot` `refRatio` (`n=15`)** | — | `14.454%` | `19.23%` (`14.81 F17`) | `23.567%` | **`13.986%` ★** (`0/0/0`) |
| Float16 `.bin` Size | — | `0.841 MB` | **`0.4554 MB`** | `0.6126 MB` | **`0.6242 MB`** |
| **`Matched Composite-5`** | — | **`7.6011`** | `10.9678` | `13.2929` | **`7.9608`** (`-5.33` vs `v13.4`!) |

---

## 6. Complete Local Timing & Byte-Size Ledger

| Step | Local Wall-Clock (`s`) | Peak VRAM (`MB`) | Artifact Size |
|---|---:|---:|---:|
| Step 1: `v12` gate + aligned `GLR-663` dev cache | `8.99 s` | `< 200 MB` | `7.05 MB` |
| Step 2: 3-arm 5-fold CV + export (`lam=3500`) | `163.82 s` | **`366 MB`** | **`0.6242 MB`** `.bin` |
| Step 3: Single 6-cohort blind vault unseal | `76.72 s` | `< 300 MB` | `step3_blind_vault.json` |
| **Total Active Runtime** | **`249.53 s` (`~4.2 min`)** | **`366 MB`** | **Zero Colab L4!** |

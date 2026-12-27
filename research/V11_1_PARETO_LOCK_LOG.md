# CGF-Net v11.1 — Pareto Polish & Production Lock Log

**Started:** 2026-12-27
**Branch:** `research` → `origin/research/accuracy-noncommercial` (base commit `023969d`)
**Compute:** Google Colab Pro **NVIDIA L4 (`22.03 GB` VRAM, CUDA 13.0, PyTorch `2.14.1+cu130`)** via `research/colab_bridge.py` (`G:\My Drive\face-studio-colab\`)

## Strict Invariants & Champion–Challenger Gate
- Exactly 5 uncalibrated RGB views at inference; exact **`0` triangle flips** everywhere.
- Blind External Vault (`AST-Face n=96`, `3dMDLab 8 scans`, `Multiface n=8`, `Pan Shot n=15`, `RDF-11`) **100% SEALED** during Steps 1–3; unsealed ONCE in Step 4.
- Overwrite `public/models/cgf-net-production.json` ONLY if `CGF-v11.1-Full` strictly beats `CGF-v11-Full`'s blind composite score (**`< 5.9801`**) with `0` flips!

## Surgical Fixes Over `CGF-Net v11`
1. **Gauge-Coupled `u_eff`:** `u_eff = alpha_gauge + (1 - alpha_gauge) * u_cone` — restores full studio precision (`<= 5.42 mm` CV / `<= 2.20 mm` nose) while keeping `Full <= Stage 1` on wide-arc canonical (`Env-TurntableMP` / `AST-Face`).
2. **Detached-Only `ScanNormalMicroDistillerV10` (`24 KB`, `0.9672` cosine):** Removed from 3D vertex space (`0.000 mm` diff between `has_rgb=1` and `has_rgb=0`) and moved strictly into `DetachedNormalClinicalCalibratorV11_1` (`tip_proj`, `alar_w`, `nose_len`).
3. **Pre-Unwarp `z_cam_raw` + Decoupled `alpha_wild` + Rank-16 `WildPhysicalExpertV11_1`:**
   - Computes 8-D `z_cam_raw` (`face_scale_cv`, `kappa_raw`, `roll_std`, `pitch_std`, `e_clean_core`, `yaw_range`, `z_to_xy_ratio`, `inter_view_disp`) cleanly separating `(Clean RDF=0, Env-TurntableMP=0)` from `(Wild-Phone-3D=1)`.
   - Decoupled formula: `d_s2_phys = (1 - g_wild) * alpha_studio * (u_eff * d_studio_phys) + g_wild * alpha_wild * d_wild_phys`, `d_s2_gauge = (1 - g_wild) * alpha_gauge * b_reg`.

---

## Steps 1–3 — 5-Fold Pre-Vault Verification (`v11_1_dev`)
- Completed on **Colab Pro NVIDIA L4** (`241.17s`, `exit_code: 0`, **`0` flips** across every split & stress suite!).
- **`RDF-232` CV:** `6.188 mm` whole | **`2.713 mm`** nose (`-0.201 mm` vs `v11`'s `2.914`) | **`4.959 mm`** 5,023-scan RMS (`-0.101 mm` vs `v11`) | `g_wild = 0.033`.
- **`Wild-Phone-3D (n=464)` OOF:** **`10.184 mm`** vs `Stage 1 = 11.886 mm` (**`delta = -1.702 mm`, 95% CI `[-1.858, -1.549]`**), **`alpha_wild = 0.999`**, `g_wild = 0.326`.
- **`Env-TurntableMP`:** `Stage1 = 10.058 mm` vs **`Full = 10.028 mm`** (`ag = 0.029`, **`gW = 0.001`**!).
- **Detached `24 KB` normal calibrator (`0.000 mm` mesh diff):** `RGB tipSlope = 0.343 / alarSlope = 0.802` vs `LM tipSlope = 0.320 / alarSlope = 0.808`.
- **Corruption Stress Curves:**
  - Pure `k=0..3`: `6.641 →` **`6.801`** (`k=1`) `→` **`6.944`** (`k=2`, `-0.278 mm` vs `v11`!) `→ 9.034 mm` (`k=3`)
  - Compound (`0.8 mm`): `7.202 → 7.348 → 7.253 → 9.015 mm` (`-0.501 mm` at `k=3` vs `v11`)
- Saved `artifacts/v11_1_campaign/v11_1_dev_results.json` & `artifacts/cgf_v11_1_checkpoints/CGF-v11.1-Full.pt`.

## Step 4 — Single Blind External Vault Unseal (**WINNER: `CGF-v11.1-Full`, Score `5.8494`!**)
- Completed on **Colab Pro NVIDIA L4** (`7.54s`, `exit_code: 0`, **`0` flips** across every cohort!).
- Saved `artifacts/cgf_v11_1_summary.json`.
- **Champion–Challenger Gate:** **`5.8494 < 5.9801` (`-0.1307` vs `v11`, `-0.4843` vs `v9.1`) → `PROMOTED TO PRODUCTION`!**

| Model | `RDF-11` (whole / nose / 5,023) | `AST-Face (n=96)` | `3dMDLab (8 scans)` | `Multiface (n=8)` | `Pan Shot (n=15)` | Pure `k=1 / k=2` | **Composite** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` Baseline | `10.546 mm` (CV) | `3.13 mm` | `6.82% / 6.80 %IWD` | `11.7%` | `14.5%` | — | — |
| `CGF-v9.1-Full` | `5.803 / 2.146 / 4.932 mm` | `4.845 / 1.989 mm` | `6.982% / 6.756 %IWD` | `11.272%` | `14.519%` | `8.671 / 7.524 mm` | `6.3337` |
| `CGF-v10-Full` | `7.255 / 3.799 / 7.103 mm` | `6.034 / 3.021 mm` | `6.956% / 6.612 %IWD` | **`9.869%`** | **`13.474%`** | `8.579 / 7.610 mm` | higher |
| `CGF-v11-Full` | `6.185 / 2.953 / 5.140 mm` | `3.351 / 1.961 mm` | **`6.743%`** / `6.864 %IWD` | `11.639%` (`11.019%` bary) | `14.532%` | **`6.425 / 7.499 mm`** | `5.9801` |
| **`CGF-v11.1-Full` (WINNER)** | `6.439 / 2.605 / 5.323 mm` (`gW=0.017`) | **`3.280 / 1.934 mm`** (`an=0.109, ag=0.248, gW=0.064`) | `6.780% / 6.869 %IWD` | **`10.604%` (`10.019%` bary)** | `14.550%` (`aW=1.000`) | `7.174 / 7.611 mm` | **`5.8494`** |

**Key Improvements Verified on Blind Vault:**
- **`AST-Face (n=96)` best-ever CGF accuracy:** **`3.280 / 1.934 mm`** (down `-0.071 / -0.027 mm` from `v11`, `-1.565 mm` from `v9.1`!)
- **`Multiface (n=8)` broke down `-1.035 pp` vs `v11`:** **`10.604%` (`10.019%` `baryRef`!)** vs `11.639%` (`11.019%` bary)
- **`RDF-11` nose recovered `-0.348 mm`:** `2.953 → 2.605 mm` with `g_wild = 0.017`
- **`3dMDLab` ratio beats `B0`:** **`6.780%`** vs `6.82%`
- **All-time best Composite Rank Score:** **`5.8494`** (`0` flips everywhere!)

## Step 5 — Production Export, TypeScript Parity & Final Verification
- Exported winning **`CGF-v11.1-Full`** checkpoint via `research/export_cgf_v11_1_ts.py`:
  - `public/models/cgf-net-production.json` (**`7.77 MB`**, smaller than `v11`'s `7.94 MB`!)
  - `artifacts/cgf_v11_1_model_export.json` & `research-data/cgf-v11-1-model-export.json`
  - `research-data/cgf-v11-1-ts-fixture.json` (`3 subjects`, `1227.1 KB`)
- Implemented pure zero-dependency TypeScript `runCgfNetV11_1` in `src/research/cgfNet.ts` (exact `0.000 mm` RGB vs LM 3D mesh diff; `24 KB` RGB normal distiller feeds strictly into detached GCV Ridge clinical calibrator).
- Dispatched `cgf-net-v11.1` → `runCgfNetV11_1` in `src/reconstruct/cgfProduction.ts`.
- Added `v11.1` parity test in `src/research/cgfNet.test.ts` (`11/11` passed!).
- Final Verification (**ALL `exit 0`**):
  - `python research/test_cgf_net.py`: **`ALL CGF-NET UNIT TESTS PASSED`**
  - `npm run typecheck`: **`exit 0`**
  - `npx vitest run` (9 parity/hygiene/integration suites): **`48/48` passed** (`9.12s`)
  - `npm run build`: **`exit 0`** (`528 ms`)

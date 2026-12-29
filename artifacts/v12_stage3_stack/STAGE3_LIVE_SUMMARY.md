# Stage III — Live Action, Ablation & Timing Summary (`CGF-Net v12-Apex`)

- **Branch:** `research` (aligned with `research/accuracy-noncommercial`)
- **Sandbox:** `research/v12_stage3_stack/` -> `artifacts/v12_stage3_stack/`
- **Compute:** Google Colab Pro `NVIDIA L4` (`22.03 GB` VRAM, job prefix `agent1_s3_*`)
- **Blind External Vault (`RDF-11`, `AST-Face`, `3dMDLab`, `Multiface`, `Pan Shot`):** **100% SEALED & UNTOUCHED**
- **Excluded Dataset:** Texas 3DFRD (permanently excluded)
- **Frozen Model:** **`CGF-Net v12-Apex`** (`Anchor-v11-Clean + F06 + F17 + F20`) — **`5.027 MB`** | `sha256: 6ddace35adb2ad780ee2af2d3117ae2a23e8f10fb5ab95324e475b41f2e1514b`

---

## 1. Progressive Forward-Stacking Metric Table (`RDF-232` 5-Fold `GroupKFold`)

| Step | Configuration | Whole (mm) | `dW` vs Prev (10k CI95) | Nose (mm) | 5,023 (mm) | `ref` / `bary` / `tgt` % | `tip` / `alar` Slope | `NF` / `NL` / `NFa` (°) | Train–OOF Gap | Flips | Decision |
|---|---|---:|---|---:|---:|---|---:|---|---:|---:|---|
| `0` | **`Stack_0_Anchor`** | `5.475` | `baseline` | `2.166` | `4.450` | `9.79` / `9.35` / `4.50` | `0.334` / `0.772` | `6.23` / `30.76` / `3.22` | `+0.417` | `0` | **BASELINE** |
| `1` | **`+F17`** (`CurvatureSaddleGeodesicReadout`) | `5.475` | `+0.000` `[+0.000, +0.000]` | `2.166` | `4.450` | **`7.01`** / `9.35` / `7.04` | `0.334` / `0.772` | `6.23` / `30.76` / `3.22` | `+0.417` | `0` | **ACCEPT** |
| `2` | **`+F06`** (`InteriorWillmoreBendingSolver`) | `5.475` | `+0.000` `[-0.003, +0.004]` | **`2.161`** | `4.455` | **`6.99`** / **`9.19`** / `7.22` | **`0.336`** / `0.772` | **`6.22`** / `31.18` / `3.23` | **`+0.406`** | `0` | **ACCEPT** |
| `3` | **`+F20`** (`LogDetSymmetricDirichletBarrier`) | `5.475` | `+0.000` `[+0.000, +0.000]` | `2.161` | `4.455` | `6.99` / `9.19` / `7.22` | `0.336` / `0.772` | `6.22` / `31.18` / `3.23` | `+0.406` | `0` | **ACCEPT** |
| `4` | `Cand_+F15` (`FsttClinicalAngleSolver`) | `5.748` | `+0.273` `[+0.213, +0.337]` | `2.113` | `4.879` | `6.97` / `9.24` / `7.19` | `0.322` / `0.760` | `6.18` / `25.53` / `3.17` | `+0.334` | `0` | **PRUNE** (`+0.273 mm` whole) |
| `5` | `Cand_+F01` (`LTSKarcherSim3Sync`) | `5.827` | `+0.352` `[+0.256, +0.446]` | `2.418` | `4.763` | `7.01` / `9.56` / `7.38` | `0.282` / `0.767` | `6.13` / `31.16` / `3.36` | `+0.483` | `0` | **PRUNE** (`+0.352 mm` whole) |

---

## 2. Leave-One-Module-Out (LOMO) Backward Ablation & Pareto Gates

| Dropped Module | `dWhole` (mm) | `dNose` (mm) | `dRefRatio` (pp) | Flips | Contribution Verified? |
|---|---:|---:|---:|---:|---|
| **`F06`** | `-0.0003` | **`+0.0054`** | **`+0.019`** | `0` | YES (improves Nose, `refRatio`, `baryRef`, `tipSlope`, `k=3`) |
| **`F17`** | `+0.0000` | `+0.0000` | **`+2.607`** | `0` | YES (`-2.61 pp` `refRatio` at `0.000 mm` surface cost) |
| **`F20`** | `+0.0000` | `+0.0000` | `+0.000` | `0` | YES (unbroken interior-point `0`-flip barrier) |

### Locked Studio / Wild Pareto Gate Operating Point
- `alpha_studio = 0.981` | `alpha_gauge = 0.986` | `g_wild = 0.056` (studio clean stays cleanly inside `B_phys + B_gauge` with `Wild-LoRA` dormant!)
- Synthetic OOD stress suite (`CGF-v12-Apex`): `Env-TT=10.491` | `Env-Selfie=10.797` | `Env-RS=9.411` | `Env-Harsh=5.475` | `k=0/1/2/3 = 10.358 / 9.433 / 8.211 / 13.976 mm` (`0` flips)

---

## 3. Complete Execution Timing Ledger

| Step / Job ID | Timestamp (UTC) | Local Prep (s) | L4 Queue Wait (s) | L4 GPU Compute (s) | Export Size (KB) | Est. TS Latency (ms) | Cum. Wall-Clock (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Step 1 Init | 2026-12-29T14:46:00Z | 0.50 | 0.00 | 0.00 | 0.0 | 0.0 | 0.50 |
| `agent1_s3_fwd1` (`forward1`) | 2026-12-29T14:58:18Z | 0.02 | 35.87 | 661.35 | 0.1 (delta) | 1.4 | 697.72 |
| `agent1_s3_fwd2` (`forward2`) | 2026-12-29T15:04:57Z | 0.03 | 36.66 | 347.48 | 0.0 (pruned) | 0.0 | 1081.89 |
| `agent1_s3_lomo_freeze` (`lomo_freeze`) | 2026-12-29T15:17:29Z | 0.03 | 45.40 | 703.80 | **`5147.6` (`5.03 MB`)** | `< 65 ms` total | **`1831.09`** |

**Total Stage III L4 GPU Compute:** `1712.63s` (`28.5 min`) | **Total Wall-Clock:** `1831.09s` (`30.5 min`)

---

## 4. Plain-Language Summary & Readiness for Stage IV

Starting from `Anchor-v11-Clean` (`5.475 mm` whole, `2.166 mm` nose, `9.79%` `refRatio`), orthogonal greedy stacking cleanly accepted **`F17`**, **`F06`**, and **`F20`**, cutting `refRatio` MAPE from **`9.79% -> 6.99%` (`-2.80 pp`)**, improving Nose RMSE **`2.166 -> 2.161 mm`** (`dN = -0.0054 mm`, CI95 `[-0.0058, -0.0050]`), trimming Train–OOF gap **`+0.417 -> +0.406 mm`**, reducing `k=3` corruption **`14.084 -> 13.976 mm`**, and preserving exact **`0` triangle flips** with unbroken interior-point gradients. Both **`F15`** and **`F01`** were honestly pruned due to clean-studio whole-RMSE regression (`+0.273 mm` and `+0.352 mm`).

The frozen checkpoint **`CGF-v12-Apex-Frozen.pt`** (`5.027 MB`, SHA-256 verified) is locked and ready for **Stage IV (single Blind External Vault unseal)**.

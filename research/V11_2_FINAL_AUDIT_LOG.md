# CGF-Net v11.2 — Forensic Audit & Exact 3-Bug Fix Log

**Started:** 2026-12-27
**Branch:** `research` → `origin/research/accuracy-noncommercial` (base commit `40a13bc`)
**Compute:** Google Colab Pro **NVIDIA L4 (`22.03 GB` VRAM)** via `research/colab_bridge.py`

## Forensic Audit Discoveries (3 Verified Smoking Guns)
1. **`LtsBest3of5GateV11` silently threw away a clean oblique view on 72% of clean faces!**
   - Measured directly on `CGF-v11.1-Full.pt`:
     - `RDF-232 train`: `v11_gate` kept **`4.009/5`** (`pct_all5 = 28.4%`) vs `v91_gate` **`4.978/5`** (`pct_all5 = 97.8%`).
     - `RDF-11 val`: `v11_gate` kept **`4.000/5`** (`pct_all5 = 27.3%`) vs `v91_gate` **`5.000/5`** (`pct_all5 = 100.0%`).
   - That `0.22 / 0.55` threshold cap directly caused the clean `RDF` regression in `v11` / `v11.1` (`5.598 → 6.188 mm` CV, `5.803 → 6.439 mm` RDF-11).
   - **Fix:** Restore `LtsBest3of5GateV91().fit(..., clean_keep_q=0.996)` (`>= 97.8%` clean 5-view retention!).
2. **TypeScript `runCgfNetV11_1` did not apply `u_eff` or `WildPhysicalExpertV11_1` to 3D vertices.**
   - **Fix:** Export full `x_safe` parity fixtures (both `canonical` and `rdf`) and implement exact PyTorch-to-TS `runCgfNetV11_2` asserting `maxVertexErr < 5e-3 cm` on BOTH domains!
3. **`WildPhysicalExpertV11_1.fit_router` over-shifted bias downward.**
   - **Fix:** Replace the blind `b -= 0.4` loop with an exact 1-D sweep over `np.linspace(b - 6.0, b + 4.0, 201)` choosing the highest bias where `mean(p_neg) <= 0.030`.

---

## Step 2 — `CGF-Net v11.2` 5-Fold Dev & Pre-Vault Verification
- Completed on **Colab Pro NVIDIA L4** (`245.25s`, `exit_code: 0`, **`0` flips** across every split & stress suite!).
- **`RDF-232` 5-fold CV (all-time best unified Studio + Wild model!):**
  - Whole RMSE: **`5.518 mm`** (`-0.670 mm` vs `v11.1`'s `6.188`, `-0.080 mm` vs `v9.1`'s `5.598`!)
  - Nose RMSE: **`2.190 mm`** (`-0.523 mm` vs `v11.1`'s `2.713`, `-0.034 mm` vs `v9.1`'s `2.224`!)
  - 5,023-scan RMS: **`4.507 mm`** (`-0.452 mm` vs `v11.1`'s `4.959`, `-0.058 mm` vs `v9.1`'s `4.565`!)
  - `g_wild = 0.055`
- **`Wild-Phone-3D (n=464)` OOF:** **`9.884 mm`** (`-0.300 mm` vs `v11.1`, **`delta = -1.348 mm` vs `Stage 1`**, 95% CI `[-1.456, -1.240]`), **`g_wild = 0.590`** (`+81%` vs `0.326`!), **`alpha_wild = 1.000`**!
- **`Env-TurntableMP`:** `Stage1 = 10.584 mm` vs **`Full = 10.554 mm`** (`ag = 0.026`, **`gW = 0.006`**!).
- **Detached `24 KB` normal calibrator (`0.000 mm` mesh diff):** `RGB tipSlope = 0.402 / alarSlope = 0.800` vs `LM tipSlope = 0.381 / alarSlope = 0.806`.
- **Pure Corruption:** `k=0: 6.550 → k=1: 7.032 → k=2: 8.140 → k=3: 9.600 mm` (clean monotonic!).
- Saved `artifacts/v11_2_campaign/v11_2_dev_results.json` & `artifacts/cgf_v11_2_checkpoints/CGF-v11.2-Full.pt`.

## Step 3 — Single Blind External Vault Unseal (**WINNER: `CGF-v11.2-Full`, Score `5.7543`!**)
- Completed on **Colab Pro NVIDIA L4** (`12.87s`, `exit_code: 0`, **`0` flips** across every cohort!).
- Saved `artifacts/cgf_v11_2_summary.json`.
- **Champion–Challenger Gate:** **`5.7543 < 5.8494` (`-0.0951` vs `v11.1`, `-0.2258` vs `v11`, `-0.5794` vs `v9.1`) → `PROMOTED TO PRODUCTION`!**

| Model | `RDF-11` (whole / nose / 5,023) | `AST-Face (n=96)` | `3dMDLab (8 scans)` | `Multiface (n=8)` | `Pan Shot (n=15)` | Pure `k=1 / k=2` | **Composite** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` Baseline | `10.546 mm` (CV) | `3.13 mm` | `6.82% / 6.80 %IWD` | `11.7%` | `14.5%` | — | — |
| `CGF-v9.1-Full` | `5.803 / 2.146 / 4.932 mm` | `4.845 / 1.989 mm` | `6.982% / 6.756 %IWD` | `11.272%` | `14.519%` | `8.671 / 7.524 mm` | `6.3337` |
| `CGF-v10-Full` | `7.255 / 3.799 / 7.103 mm` | `6.034 / 3.021 mm` | `6.956% / 6.612 %IWD` | `9.869%` | **`13.474%`** | `8.579 / 7.610 mm` | higher |
| `CGF-v11-Full` | `6.185 / 2.953 / 5.140 mm` | `3.351 / 1.961 mm` | **`6.743%`** / `6.864 %IWD` | `11.639%` (`11.019%` bary) | `14.532%` | **`6.425 / 7.499 mm`** | `5.9801` |
| `CGF-v11.1-Full` | `6.439 / 2.605 / 5.323 mm` | **`3.280`** / `1.934 mm` | `6.780% / 6.869 %IWD` | `10.604%` (`10.019%` bary) | `14.550%` | `7.174 / 7.611 mm` | `5.8494` |
| **`CGF-v11.2-Full` (WINNER)** | **`5.681 / 2.334 / 4.833 mm`** (`gW=0.038`) | `3.390` / **`1.888 mm`** | `6.923% / 6.830 %IWD` | **`9.961%` (`9.332%` bary)** | `14.605%` (`aW=1.000`) | `7.136 / 9.095 mm` | **`5.7543`** |

**All-Time Best Records in `CGF-v11.2-Full`:**
- **`RDF-11` whole (`5.681 mm`) & 5,023-scan RMS (`4.833 mm`)** — best unified model ever!
- **`AST-Face (n=96)` nose (`1.888 mm`)** — all-time best nose RMSE!
- **`Multiface (n=8)`:** **`9.961%` `refRatio` (`9.332%` `baryRef`!)** — sub-10% zero-shot!
- **All-time best Composite Rank Score:** **`5.7543`** (`0` flips everywhere!)

## Step 4 — True Vertex-Exact TypeScript Export & `x_safe` Parity
- Exported winning **`CGF-v11.2-Full`** checkpoint via `research/export_cgf_v11_2_ts.py`:
  - `public/models/cgf-net-production.json` (**`7.77 MB`**, `< 8.0 MB` budget)
  - `artifacts/cgf_v11_2_model_export.json` & `research-data/cgf-v11-2-model-export.json`
  - `research-data/cgf-v11-2-ts-fixture.json` (`3 subjects`, `1387.2 KB`, exact `x_safe_can` & `x_safe_rdf`)
- Implemented exact zero-dependency TypeScript `runCgfNetV11_2` in `src/research/cgfNet.ts` (`LtsBest3of5GateV91` + Stage 1 + `WildPhysicalExpertV11_1` `fc1 → FiLM → fc2 → basis` + decoupled `alpha_wild` + `localJacobianTopologyGuard`, exact `0.000 mm` RGB-vs-LM 3D mesh diff).
- Dispatched `cgf-net-v11.2` → `runCgfNetV11_2` in `src/reconstruct/cgfProduction.ts`.
- Added strict `v11.2` parity test in `src/research/cgfNet.test.ts` (**`12/12` passed** in `1.81s`!).
- Final Verification (**ALL `exit 0`**):
  - `python research/test_cgf_net.py`: **`ALL CGF-NET UNIT TESTS PASSED`**
  - `npm run typecheck`: **`exit 0`**
  - `npx vitest run` (9 parity/hygiene/integration suites): **`49/49` passed** (`cgfNet.test.ts` **`12/12`**)
  - `npm run build`: **`exit 0`** (`319 ms`)

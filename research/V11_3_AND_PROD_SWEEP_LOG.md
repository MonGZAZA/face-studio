# CGF-Net v11.3 Evaluation & Production Browser Sweep Log

## 1. Track 1 — `CGF-Net v11.3` on Google Colab Pro NVIDIA L4 (22.03 GB VRAM)

**Upgrades tested vs `CGF-v11.2-Full` (Champion, composite `5.7543`, `0` flips):**
1. **Two-tier `LtsBest3of5GateV11_3`:** Tier-1 `clean_keep_q=0.996` (preserves clean 5-view retention) + Tier-2 pair-outlier check on `min(non-core)` residuals (`pair_keep_q=0.995`) targeting `k=2` corruption.
2. **`pch`-augmented `DetachedNormalClinicalCalibratorV11_3`:** `26-D` LM (`[3 mesh, 23 pch]`) / `35-D` RGB (`[3 mesh, 23 pch, 9 distilled normals]`) with exact `0.000 mm` RGB-vs-LM 3D mesh diff.
3. **9-D post-unwarp-resilient `compute_zcam_raw_v11_3`:** appends `nonrigid_ratio` (lower-face/jaw/mouth inter-view RMS / rigid upper-face RMS) to `WildPhysicalExpertV11_1` (`cam_dim=9`).

### Pre-Vault 5-Fold `RDF-232` CV (`226.6s`, `0` flips)
- `RDF-232` CV: `whole = 5.572 mm` | `nose = 2.233 mm` | `5023-scan = 4.502 mm` | `keep5 = 97.8%` | `gW = 0.051`
- `Wild-Phone-3D (n=464)` OOF: `10.238 mm` (`Stage1 = 11.756 mm`, `delta = -1.518 mm`, 95% CI `[-1.634, -1.402]`) | `gW = 0.533` | `aW = 0.999`
- `Env-TurntableMP`: `Stage1 = 10.584 mm` | `Full = 10.538 mm` | `ag = 0.028` | `gW = 0.009`
- Detached Clinical Slopes (`0.000 mm` mesh diff): `RGB tip = 0.382 (MAE 1.910 mm)`, `alar = 0.818` | `LM tip = 0.360 (MAE 1.947 mm)`, `alar = 0.824`
- Pure Corruption: `k=0: 6.525 mm | k=1: 7.128 mm | k=2: 7.852 mm | k=3: 9.432 mm`
- Compound (`0.8 mm`): `k=0: 9.679 mm | k=1: 8.668 mm | k=2: 7.890 mm | k=3: 9.389 mm`

### Single Blind External Vault Unseal (`11.23s`, `0` flips everywhere)

| Metric | `CGF-v11.2-Full` (Champion) | `CGF-v11.3-Full` | Delta |
|---|---:|---:|---:|
| `RDF-11` whole / nose / 5023 (mm) | **5.681** / 2.334 / **4.833** | 5.842 / **2.030** / 5.090 | +0.161 / **-0.304** / +0.257 |
| `AST-Face (n=96)` whole / nose (mm) | **3.390** / 1.888 | 3.482 / **1.875** | +0.092 / **-0.013** |
| `3dMDLab (8 scans)` ratio / %IWD | 6.923% / **6.830%** | **6.701%** / 6.862% | **-0.222%** / +0.032% |
| `Multiface (n=8)` `refRatio` / `baryRef` | **9.961%** / **9.332%** | 10.601% / 10.105% | +0.640% / +0.773% |
| `Pan Shot (n=15)` ratio | 14.605% | **14.505%** | **-0.100%** |
| Pure `k=1` / `k=2` (mm) | 7.136 / 9.095 | **7.032 / 8.464** | **-0.104 / -0.631** |
| **Composite Rank Score (↓ better)** | **5.7543** | 5.8317 | +0.0774 |

**Champion–Challenger Decision:** `CGF-v11.3-Full` improved `k=2` corruption (`-0.631 mm` blind, `7.852 mm` CV), `RDF-11` nose (`2.030 mm`), `AST-Face` nose (`1.875 mm`), `3dMDLab` ratio (`6.701%`), and `Pan Shot` (`14.505%`), but regressed `Multiface` (`+0.64 pp`) and overall blind composite (`5.8317` vs `5.7543`). Per strict gatekeeping, **`CGF-v11.2-Full` remains the locked production champion**.

---

## 2. Track 2 — Production & Browser Engineering Sweep

1. **Strict Vertex-Level TS↔Python Parity (`src/research/cgfNetProd.ts`, `cgfNetProd.test.ts`):**
   - Fixed 4 exact parity discrepancies found against `research/cgf_net.py`:
     1. Landmark indices: `LM_NASION = 6, LM_TIP = 4` (were `168, 1`).
     2. `_tip_projection_batch`: face-normal tip projection from the 4-eye-corner plane (was `dist3(TIP, SUBNASALE)`).
     3. `compute_perspective_kappa_est_v8`: exact covariance slope `(z0 * r0).sum() / (z0 * z0).sum() * 10.0`.
     4. `local_jacobian_topology_guard`: exact `0.65` 1-ring damping + `<= 0.0` iterative zero fallback (no diffusion).
     5. Fixed `HSr` fiber-bundle split (couple tangent only, retain normal) + `baryReadout.tri_ids` indexing + single `alphaStudio` scaling with `u_eff` + `pn` feature slice.
   - Verified `< 5e-3 cm` (`< 0.05 mm`) max vertex error on BOTH `canonical` and `rdf`, `0.000 mm` exact RGB-vs-LM diff, `0` flips, and `< 150 ms` latency.

2. **Compact Versioned Float16 Binary Weights (`research/export_cgf_binary.py`):**
   - Exported `CGF-v11.2-Full`: `7.77 MB` ASCII JSON → **`2.09 MB` `.bin` + `105.4 KB` `.meta.json`** (**`71.7%` smaller**, 25 Float16 tensors).
   - Pure-TS IEEE-754 Float16 decoder (`parseCgfBinaryModel`) verified `< 5e-3 cm` parity against PyTorch fixtures with **zero** `f32` fallback overrides needed.
   - Removed stale unversioned `public/models/cgf-net-production.json`.

3. **Service Worker Fix (`public/sw.js`):**
   - Bumped `VERSION = 'v2'` to evict stale `v1` caches and switched production weights to immutable versioned filenames (`cgf-net-v11.2.meta.json`, `cgf-net-v11.2.bin`).

4. **Lean Bundle + Lazy Refiner + Zero Vite Warnings:**
   - Wired `src/reconstruct/cgfProduction.ts` to lean `src/research/cgfNetProd.ts` (replacing monolithic `193.3 KB` `src/research/cgfNet.ts`).
   - Lazy-imported `counterfactualGraphRefiner` + `counterfactualGraphRefinerModel.json` (`130.4 KB`) inside `if (opts.counterfactualGraphRefiner)` in `src/reconstruct/reconstruct.ts`.
   - Removed static `export { reconstruct }` from `src/reconstruct/index.ts` and updated callers to direct imports so Vite code-splits cleanly with **zero** `[INEFFECTIVE_DYNAMIC_IMPORT]` warnings.

---

## 3. Track 3 — Repo Hygiene
- Updated `.gitignore` to exclude `/.pytest_cache/`, `data/`, `artifacts/*_checkpoints/`, `artifacts/*_model_export.json`, `artifacts/external_benchmarks/`, and `artifacts/v*_campaign/`.

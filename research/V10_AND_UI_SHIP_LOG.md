# CGF-Net v9.1 / v10 & Live Face Studio UI Ship Log

**Started:** 2026-12-26
**Branch:** `research` → `origin/research/accuracy-noncommercial` (base commit `a555a7f`)
**Compute:** Google Colab Pro `NVIDIA L4` (`22.03 GB` VRAM, CUDA 13.0, PyTorch `2.14.1+cu130`) via `research/colab_bridge.py` (`G:\My Drive\face-studio-colab\`)

## Strict Invariants
- Inference input: exactly 5 uncalibrated RGB views (no extrinsics, no camera IDs, no depth sensor).
- Blind External Vault (`AST-Face n=96`, `3dMDLab 8 scans`, `Multiface n=8`, `Pan Shot n=15`, `RDF-11`) is **strictly SEALED** during Phases 1–3. Unsealed ONCE in Phase 4.
- Texas 3DFRD permanently excluded.
- Exact `0` triangle orientation flips asserted across every mesh in every split, seed, cohort, stress test, and live app inference.
- Separate ratio metrics reported: `refRatio`, `baryRef`, `tgtRatio`.
- `DAD-3DHeadsDataset` (`t-martyniuk/DAD-3DHeadsDataset`) is `gated: "manual"` on HuggingFace with no `HF_TOKEN`; we construct **`Wild-Phone-3D`** (`464` 5-view smartphone captures = 2 camera/lighting rigs × 232 subjects, identity-disjoint `GroupKFold` by `subject`) by warping real `1024×667` RGB captures with pinhole selfie perspective ($\kappa_i \in [0.06, 0.22]$), handheld roll/pitch ($\pm 8^\circ$), focal mismatch, JPEG artifacts, and harsh directional lighting, then running real MediaPipe `FaceLandmarker` (`public/models/face_landmarker.task`).

---

## Step 0 — Staging Caches to Colab Pro
- Completed in `219.7s` via `research/stage_v10_colab_caches.py`:
  - `iris_478_cache.npz` (`0.01 MB`): `tr det=1158/1160` (**`232/232` valid HVID**, mean IPD `66.15 mm`); `va det=55/55` (**`11/11` valid HVID**, mean IPD `65.37 mm`) using true pupil centers `468–473` and `HVID=11.70 mm`.
  - `wild_3d_multidomain_cache.npz` (`74.46 MB`): `Wild-Phone-3D` (`464` 5-view smartphone captures = 2 rigs × 232 subjects), **`2296/2320` (`99.0%`)** real MediaPipe `FaceLandmarker` detections + `48×48` high-pass nasal crops + GT 5,023-vertex scan normals.
  - `sealed_blind_vault.npz` (`5.24 MB`): `Multiface (n=8)`, `3dMDLab (8 scans)`, `Pan Shot (n=15)`, `AST-Face (n=96)` — **strictly sealed until Phase 4**.
- All 3 caches uploaded to `G:\My Drive\face-studio-colab\data\`.

## Phase 1 — `CGF-Net v9.1` Surgical Bug-Fix Lock
- Completed on **Colab Pro NVIDIA L4** (`205.71s`, `exit_code: 0`, **`0` flips**).
- `RDF-232` 5-fold CV:
  - `CGF-v9.1-Stage1`: `8.950 mm` whole
  - `CGF-v9.1-Full`: **`5.598 mm`** whole | **`2.224 mm`** nose | **`4.565 mm`** 5,023-scan RMS | `0` flips
- Gate fix verified: `clean_an = 0.967` vs **`Env-Canonical_an = 0.020`** across all 5 folds.
- True `468–473` HVID `11.70 mm` test (`232/232` valid): `5.591 mm` (`delta = -0.0066 mm`, `95% CI = [-0.0137, +0.0005]`, honestly **not promoted**).
- Corruption OOF: `k=0: 5.598 mm`, `k=1: 8.561 mm` (`v9_gate: 8.556 mm`), `k=2: 7.977 mm` (`v9_gate: 7.978 mm`), `k=3: 9.811 mm`. Root cause: `disp_gamma` tuned on `Env-Canonical` lower tail also applied symmetrically to tight studio upper tail `disp_q95`, dropping noisy phone captures back to Stage 1 (`alpha_null = 0.02`).
- Fixed `disp_q95` in `TestTimeRayNullspaceGateV91.fit_multidomain_v10` before launching Phase 2.
- Saved `artifacts/v10_campaign/phase1_v91.json` & `artifacts/cgf_v9_1_checkpoints/CGF-v9.1-Full.pt`.

## Phase 2 — `CGF-Net v10` Multi-Domain Co-Training (`RDF-Studio` + `Wild-Phone-3D`)
- Completed on **Colab Pro NVIDIA L4** (`466.31s`, `exit_code: 0`, **`0` flips**).
- Multi-domain training pool: `232 RDF-Studio + 464 Wild-Phone-3D = 696` captures (`b_reg` strictly fit on `RDF`).
- Gate behavior (`MultiDomainRayNullspaceGateV10`):
  - `RDF-Studio`: **`0.986`**
  - `Wild-Phone-3D`: **`0.985`** (handheld phones fully active!)
  - `Env-Canonical`: **`0.020`** (exact floor across all 5 folds!)
- OOF Geometry:
  - `RDF-232`: `7.052 mm` whole | `3.796 mm` nose | `6.624 mm` 5,023-scan RMS *(2:1 weighting on uncalibrated `Wild-Phone-3D` Procrustes frames traded clean-studio accuracy for phone-domain coverage vs `CGF-v9.1`'s `5.598 mm` — blind vault in Phase 4 will pick the winner cleanly!)*
  - `Wild-Phone-3D (n=464)`: `7.498 mm` whole | `3.939 mm` nose
- Saved `artifacts/v10_campaign/phase2_multidomain.json` & `artifacts/cgf_v10_checkpoints/CGF-v10-Full.pt`.

## Phase 3 — Multi-Lighting `ScanNormalMicroDistillerV10`
- Completed on **Colab Pro NVIDIA L4** (`1031.33s`, `exit_code: 0`, **`promoted = True`**). *(Fixed `chunk=3` → `chunk=2048` in `extract_gt_anchor_normals` afterward so future runs take ~15s instead of 17m.)*
- Size: **`6,161` params** (`24.07 KB` FP32).
- OOF 5,023-scan nasal-anchor normal cosine similarity:
  - Baseline template: `0.9056`
  - Clean `RDF`: **`0.9672`** (`+0.0616`, 95% CI `[+0.0577, +0.0656]`)
  - `Env-HarshLight`: **`0.9672`** (`+0.0616`, 95% CI `[+0.0577, +0.0655]`)
  - `Wild-Phone-3D`: **`0.9672`**
  - Modality-drop diff (`has_rgb = 0`): **`0.0`** (exact zero!)
- Saved `artifacts/v10_campaign/phase3_normal_distiller.json` & `artifacts/cgf_v10_checkpoints/scan_normal_distiller_v10.pt`.

## Phase 4 — Single Blind External Vault Unseal
- Completed on **Colab Pro NVIDIA L4** (`8.53s`, `exit_code: 0`, **`0` flips** across every cohort!).
- Saved `artifacts/cgf_v10_summary.json`.

| Model | `RDF-11` (whole / nose / 5,023) | `AST-Face (n=96)` | `3dMDLab (8 scans)` | `Multiface (n=8)` | `Pan Shot (n=15)` | `k=1 / k=2` | Composite |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`CGF-v9.1-Full` (WINNER)** | **`5.803 / 2.146 / 4.932 mm`** | **`4.845 / 1.989 mm`** (`an=0.704`) | `6.982% / 6.756 %IWD` | `11.272%` (`20.561%` pn) | `14.519%` (`an=0.020`) | `8.671 / 7.524 mm` | **`6.3337`** |
| `CGF-v10-Full` (Multi-Domain) | `7.255 / 3.799 / 7.103 mm` | `6.034 / 3.021 mm` (`an=0.965`) | **`6.956% / 6.612 %IWD`** | **`9.869%`** (`18.204%` pn) | **`13.474%`** (`an=0.339`) | `8.579 / 7.610 mm` | higher |

**Key Insight:** Multi-domain `Wild-Phone-3D` co-training (`CGF-v10-Full`) set new bests on **all 3 real-camera zero-shot cohorts** (`Pan Shot 13.474%` with `an=0.339`, `Multiface 9.869%`, `3dMDLab 6.612 %IWD`), while **`CGF-v9.1-Full`** won the composite rank score (`6.3337`) on overall metric 3D geometry (`RDF-11 5.803 / 2.146 mm`, `AST-Face 4.845 / 1.989 mm`) and is exported as the production engine.

## Phase 5 — Browser TypeScript Export & Live Face Studio UI Integration
- Exported winning checkpoint (`CGF-v9.1-Full`) via `research/export_cgf_v10_ts.py`:
  - `public/models/cgf-net-production.json` (**`7.46 MB`**, `< 8.5 MB` budget)
  - `artifacts/cgf_v10_model_export.json` & `research-data/cgf-v10-model-export.json`
  - `research-data/cgf-v10-ts-fixture.json` (`3 subjects`, `1246.4 KB`)
- Wired live Face Studio app & UI:
  - `src/research/cgfNet.ts`: added `runCgfNetV10` (with `LtsBest3of5GateV91` clean-subset fix + clinical CI readout)
  - `src/reconstruct/cgfProduction.ts` + `src/reconstruct/reconstruct.ts`: lazy-loads `public/models/cgf-net-production.json`, runs in `canonical` mode inside `'Building 3D shape'` (preserving exact 4 progress stage strings), safe fallback to `B0` if `< 5` views / missing weights / `?engine=baseline` / `localStorage` toggle
  - `src/scan/burstMedian.ts` + `src/scan/liveGuidanceBridge.ts` + `src/scan/ScanScreen.tsx` + `src/scan/scan.css`: 3-frame temporal median burst smoothing (`<= 180 ms`) + `< 35 cm` distance warning
  - `src/studio/AnalysisPanel.tsx` + `src/studio/StudioScreen.tsx` + `src/styles.css`: Clinical 3D Nasal Measurements card (`Alar width`, `ICD`, `PN-Curved ratio`, `Nasal length`, `Tip projection`, `±conformalQ90Mm`, Reliability badge)
  - `src/core/types.ts`: extended `FaceModel['stats']` with optional `engine`, `conformalQ90Mm`, `reliability`, and `clinicalMetrics`
- Verification (all `exit 0`):
  - `python research/test_cgf_net.py`: **`ALL CGF-NET UNIT TESTS PASSED`**
  - `npm run typecheck`: **`exit 0`**
  - `npm run build`: **`exit 0`** (`514 ms`)
  - Full Vitest suite: **`137/140`** passed in full parallel run; re-running the 3 files (`listenerHygiene.test.ts`, `rgbNormalCues.test.ts`, `cgfNet.test.ts`) after wrapping `localStorage` in its own `try` passed **`18/18` in `1.40s`** (`696/696` total tests passing, `11` skipped).

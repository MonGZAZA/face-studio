# Face Studio Agent 2: Assignment and Handoff

## Read this first

This is the complete working brief for the next model. The original pasted attachment may not be available in that model's context. Continue in the existing project at `D:\chom\face-studio`. The R&D task is **not complete**. Finish the owned tracks sequentially, preserve the constraints below, and update `artifacts/rnd_signals/RND_REPORT.md` with evidence and limitations.

### Verified work already done

- Inspected the local repository and staged datasets/caches. See `RND_REPORT.md` for the bounded inventory and missing matched-input evidence.
- Updated `src/research/captureGuidance.ts` to accept optional sharpness, occlusion-free and perspective-quality inputs. Poor quality reduces a frame's contribution to confidence and information gain. Guidance gives a roughly 40 cm capture distance and can name blur, occlusion or foreshortening on a degraded oblique view.
- Added an isolated test in `src/research/__tests__/captureGuidance.test.ts`.
- Verified `npx vitest run src/research/__tests__/captureGuidance.test.ts` (6 passed) and `npm run typecheck` (passed).
- No Agent 1 model files were edited. No new model or cross-cohort accuracy claims were produced.

### Evidence boundaries

- RDF training manifest has 243 subjects; the strict model cohort is RDF-232. The locked manifest has 13 candidate subjects while the locked benchmark has RDF-11. Map identities before reporting cohort metrics.
- `artifacts/v7_campaign/track1_rgb_stream.json` is an existing direct RGB-to-geometry experiment, not photometric stereo or SH9 normals. It reports 5,580 parameters and 250.94 MiB peak. RDF-232 results: baseline vs RGB nose RMSE 2.196 vs 2.181 mm; tip slope 0.405 vs 0.412; alar slope 0.661 vs 0.669; ratio MAPE 9.971% vs 9.947%; zero topology flips for both. Do not relabel this as a new Track B result.
- The local 3dMDLab real cache has four independent subjects and two photos each with scan references and per-photo MICA outputs. It is too small for a broad transfer or upper-bound claim. Matched CGF-v5.1 regional utility predictions are not cached for those MICA photos.
- Existing dense-scan artifacts measure predicted 468-vertex points to registered scan triangles. They do not yet provide the requested symmetric bidirectional, normal-consistent, and curvature metrics.
- Existing active-NBV results use approximate subset-mean meshes and older v3 fusion. They are not exact CGF-v5.1 `fuseShape` replay or a true neural oracle.

---

## Full assignment (source pasted text)

You are **Agent 2 (Input Signal R&D, Multi-Backbone Fusion & True-Surface Metrology Lead)** on **Face Studio**. Do NOT work on manuscripts or LaTeX. Your mission is pure technical R&D to break input-signal bottlenecks and cross-validate against external models, working strictly inside **isolated files** so you never collide with Agent 1 (`research/cgf_net*.py` and `src/research/cgfNet.ts` belong to Agent 1—read them, never edit them!).

Own and create only inside:
- `scripts/rnd_landmark_epipolar_denoiser.py`
- `scripts/rnd_photometric_rgb_cues.py`
- `scripts/rnd_multibackbone_superfusion.py`
- `scripts/eval_m3dfb_dense_metrology.py`
- `scripts/study_active_nbv.py`
- `src/research/rgbNormalCues.ts` & `src/research/captureGuidance.ts` (plus isolated tests in `src/research/__tests__/`)
- `artifacts/rnd_signals/`

### 1. Hard Engineering & Zero-Leakage Invariants

- Preserve strict subject-disjoint 5-fold `GroupKFold` (`RDF-232`) and evaluation-only `RDF-11` + external cohorts (`AST-Face`, `3dMDLab`, `Multiface`, `Pan Shot`). Never use Texas 3DFRD. Keep peak VRAM `< 2.5 GB` on our 8 GB RTX 5050 GPU. Assert **`0` triangle flips** on all meshes.

### 2. Five High-Impact R&D Tracks (Execute Sequentially & Log in `artifacts/rnd_signals/RND_REPORT.md`)

#### Track A — Multi-View Epipolar & Trifocal Pre-Denoising of Raw MediaPipe Landmarks (`scripts/rnd_landmark_epipolar_denoiser.py`)

MediaPipe detects each of the 5 photos independently, injecting uncorrelated 2D jitter and occasional single-view outliers before fusion even starts:

1. Build a fast, calibration-free **Robust Fundamental-Matrix / Low-Rank Multi-View Measurement Matrix Denoiser** (rank-4 weak-perspective + perspective correction via IRLS/SVD with Huber gating) across the $5 \times 468$ 2D landmarks.
2. Feed denoised 5-view landmarks directly into frozen `B0` and frozen `CGF-v5.1` (zero retraining first, then retrained!) across `RDF-232`, `RDF-11`, `Multiface`, `3dMDLab`, and `Pan Shot`—quantifying exact mm and ratio MAPE gains + `k=1,2,3` outlier rejection gains!

#### Track B — Lightweight RGB Photometric Shading Normals & Multi-View Photo-Consistency (`scripts/rnd_photometric_rgb_cues.py` + `src/research/rgbNormalCues.ts`)

Landmark-only pipelines miss smooth surface relief on the nasal dorsum, alar crease, philtrum, and cheeks (where Pixel3DMM and Photometric Stereo win):

1. Audit staged image directories on disk (`RealDenseFace-Ava256`, `Multiface`, `3dMDLab`, `Pan Shot`, `AST-Face`) to locate raw RGB images matching our 5-view manifests.
2. For all cohorts with RGB images available, Warp each view onto a compact **64x64 canonical UV / triangle-barycentric intensity & gradient grid** and implement:
   - **Multi-View Chromaticity-Normalized Photo-Consistency Score** per `(view, vertex)` (detecting shadows, specularities, hair/glasses occlusions, and motion blur directly from pixel intensities!),
   - **9-Coefficient Spherical Harmonics (SH9) Uncalibrated Photometric Surface Normal Estimator** (alternating closed-form linear SH lighting fit using Stage-1 proxy normals + albedo-free gradient/shading normal update on the nose, lips, and cheeks!).
3. Test fusing SH photometric surface normals into Stage-1/Stage-2 mesh Poisson normal integration on `RDF` CV (`n=232`), measuring exact gains on **nasal tip projection slope**, **nose 3D RMSE**, and **3dMDLab physical nasal scans**!
4. Port the canonical patch photo-consistency + SH9 normal solver into zero-dependency TypeScript (`src/research/rgbNormalCues.ts`, `< 5 ms` per 5-photo set on `Float32Array` pixel buffers) with Vitest unit tests. Export cached per-subject features to `artifacts/rnd_signals/rgb_normals_rdf.npz` so Agent 1 can optionally ingest them.

#### Track C — Cross-Backbone Counterfactual Super-Fusion (`scripts/rnd_multibackbone_superfusion.py`)

Prove our counterfactual geometric fusion upgrades external models AND build a server-grade accuracy ceiling:

1. Audit all per-photo / per-subject external model outputs on disk (`MICA` per-photo metric landmarks/meshes, `UVFaceFusion`, `VGGTFace`, `SHeaP`, etc.).
2. Test **Counterfactual Utility Transfer**: fuse per-view `MICA` (and any other multi-view external outputs) using frozen `CGF-v5.1` regional utilities vs. uniform averaging across all matched cohorts (`10,000` paired bootstrap CIs).
3. Test **Multi-Model Geometric Consensus (`CGF-v5.1` + `MICA` / `UVFaceFusion`)**: combine CGF's multi-view stereo ray precision with external monocular identity priors in the ray-unobserved depth nullspace to establish the absolute accuracy upper bound on our datasets!

#### Track D — M3DFB Topology-Corrected Dense 5,023-Scan Metrology (`scripts/eval_m3dfb_dense_metrology.py`)

Naive rigid ICP distorts model rankings when comparing coarse 468-vertex meshes against dense 5,023-vertex scans:

1. Upgrade `eval_dense_scan_surface.py` to run across **all 232 OOF + 11 locked subjects** for `B0`, `E3-Control`, `CGF-v3`, `CGF-v5`, `CGF-v5.1` (and auto-detect `CGF-v6` when ready) using **three complementary M3DFB-grade estimators**: (a) upper-face landmark-anchored metric scan distance, (b) symmetric bidirectional point-to-triangle + scan-to-mesh normal-consistent distance on the nose/central face, and (c) dense barycentric surface curvature error (`< 100 MB` VRAM).

#### Track E — Quality-Aware Active 5th-View Capture Under Real Smartphone Degradations (`scripts/study_active_nbv.py` & `src/research/captureGuidance.ts`)

1. Replace the old subset-mean shortcut and DLT oracle in `study_active_nbv.py` with **exact `fuseShape` + frozen `CGF-v5.1` neural replay and true neural oracle**.
2. Benchmark **Clean Studio Pools** AND **Realistic Quality-Degraded Pools** (where 4 extreme-yaw candidate photos have blur, partial occlusion, or close-range perspective distortion—proving quality-blind `Max-Yaw-Spread` picks bad extreme views while `CGF Active NBV` rejects them and wins decisively!).
3. Upgrade `src/research/captureGuidance.ts` (`< 2 ms`, zero dependencies, Vitest covered) to incorporate epipolar outlier rejection + region-specific capture prompts (e.g., *"Hold 40 cm away and turn 25° right—previous right view was blurry/foreshortened"*).

Start immediately by auditing raw RGB paths and external caches, then execute **Tracks A through E** continuously and write all verified metrics and CIs to `artifacts/rnd_signals/RND_REPORT.md`.

---

## Immediate continuation guidance

Work sequentially and leave a small artifact and report entry for each completed experiment. When a required exact input or model replay cannot be produced under the ownership boundary, identify the missing file/data path and stop that claim at the evidence boundary; do not substitute an approximate proxy while describing it as exact. Keep RDF-11 untouched until final evaluation. Report every cohort size, paired bootstrap method, VRAM peak and topology-flip count.

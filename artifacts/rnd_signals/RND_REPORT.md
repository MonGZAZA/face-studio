# Face Studio Agent 2 R&D status

**Workspace:** `D:\chom\face-studio`
**Assignment:** Input Signal R&D, Multi-Backbone Fusion & True-Surface Metrology Lead
**Status:** Initial audit complete; Track E guidance change implemented; Tracks A–D and exact Track E replay are not complete.

## Guardrails followed

- No Agent 1 files (`research/cgf_net*.py`, `src/research/cgfNet.ts`) were edited in this pass.
- No Texas 3DFRD data was used.
- No new model training or claims of cross-cohort generalization were made.
- Existing data and caches were inspected locally. Image counts below are broad directory counts and can include examples or nested duplicates; they are not matched-manifest cohort counts.

## Local data and artifact audit

| Track | Evidence found | What it supports | Still missing for the requested result |
|---|---|---|---|
| A: raw landmarks | `research-data/realdenseface-av256-train/input-manifest.json` has 243 five-view subjects; `realdenseface-av256-validation-24/input-manifest.json` has 13 subjects and 24 views each. The existing strict model cache covers RDF-232 OOF and RDF-11 locked subjects, but does not contain raw 2D per-view landmarks. The staged MediaPipe model is `public/models/face_landmarker.task`. | Raw photos can be re-detected with the staged detector; a fold-safe cohort mapping can be audited against the model cache. | No denoised-vs-original frozen B0/CGF-v5.1 replay or external-cohort gains are established. RDF train manifest size must not be confused with the 232-subject benchmark cohort. |
| B: RGB cues | Broad staged-image counts include RealDenseFace 8,630 (overlapping trees included), Multiface 241, Pan Shot 505, 3dMDLab 16 and SHeaP 11. AST-Face has no local raster images in its named directory. `artifacts/v7_campaign/track1_rgb_stream.json` is an existing direct RGB-to-geometry study (5,580 parameters; 250.94 MiB reported peak), not an SH9 photometric-normal experiment. Its RDF-232 baseline vs RGB results: nose RMSE 2.196 vs 2.181 mm, tip slope 0.405 vs 0.412, alar slope 0.661 vs 0.669, ratio MAPE 9.971% vs 9.947%, and zero topology flips for both. | RGB exists for multiple cohorts, and prior RGB modeling offers a reference point. | Cohort-matched 64x64 UV/triangle patches, photo-consistency features, SH9 normals, and the specified photometric fusion evaluation are not present. Existing counts are not proof of five-view subject matching. |
| C: external backbones | `research-data/3dmdlab-real/input-manifest.json` documents four independent subjects and two photos per subject with scan references. Per-photo MICA prediction JSON files exist. Cached MICA demo images and model examples also exist. | A small two-view MICA/3dMDLab cohort is available for a narrowly scoped exploratory analysis. | No matched CGF-v5.1 per-photo utility predictions are cached for the four scan subjects; there is no five-view MICA transfer or matched UVFaceFusion/VGGT/SHeaP counterfactual-utility experiment yet. Four subjects cannot support a broad accuracy-ceiling claim. |
| D: dense scan metrology | Strict OOF continuous-surface point-to-triangle evaluations exist for B0, CGF-v3 Full, CGF-v5 Stage1/E3/Full and CGF-v5.1 Stage1/E3/Full. Each output has 468 vertices scored against registered scan triangles; the evaluator reports 5,023-vertex scan topology and peak CUDA allocation near 30.1 MiB. | Existing one-way predicted-vertex-to-scan-surface metrics provide a reproducible baseline. | Symmetric scan-to-mesh distance, normal-consistent central-face distance, dense barycentric curvature error, and an M3DFB-style all-model/locked-set report are not implemented in this pass. |
| E: active capture | `src/research/captureGuidance.ts` already uses regional visibility and tangent-plane ray precision, with optional regional utility. Existing active NBV artifacts use an approximate subset-mean mesh and an older v3 neural checkpoint. | A lightweight runtime capture policy exists and is suitable for extending quality inputs. | Exact production `fuseShape` with frozen CGF-v5.1, a true neural oracle, matched clean/degraded candidate pools, and validated real-camera prompts remain outstanding. |

## Change made in this pass

`src/research/captureGuidance.ts` now accepts optional per-frame sharpness, occlusion-free and perspective-quality scores. These quality values reduce the frame's contribution to regional confidence and candidate information gain. Guidance includes a roughly 40 cm capture distance and, when a degraded oblique view is identified, names the observed defect (blur, occlusion or foreshortening). Existing callers that omit quality retain their prior weighting behavior.

An isolated test covers quality downweighting and the repair prompt in `src/research/__tests__/captureGuidance.test.ts`.

## Verification

- `npm run typecheck`: passed.
- `npx vitest run src/research/__tests__/captureGuidance.test.ts`: passed, 6 tests.
- No benchmark tests or model evaluations were run for Tracks A–D in this pass.

## Next actions for the continuing agent

1. Rerun the capture guidance Vitest and typecheck after any correction.
2. Implement the raw-landmark rank-4 robust denoiser as a standalone script, export its diagnostics, and keep the result explicitly unsupervised until frozen-model replays are available.
3. Implement and test zero-dependency `rgbNormalCues.ts`; cache only cohort-matched RGB features and report split identity audits.
4. For external fusion, first establish exact shared photo identities and per-photo CGF-v5.1 utility inputs. If they cannot be generated without touching Agent 1 files, record the limitation and avoid claiming a transfer result.
5. Add a standalone M3DFB metrology evaluator with bidirectional surface distance, normal consistency and curvature metrics; audit scan correspondence and topology before comparing models.
6. Replace Track E approximations only when exact `fuseShape` inputs and frozen v5.1 replay are available. Keep all RDF-11 choices evaluation-only and report paired subject-bootstrap intervals.

## File ownership

Continue work only in the assignment-owned files and `artifacts/rnd_signals/`. Do not edit `research/cgf_net*.py`, `src/research/cgfNet.ts`, manuscripts, or LaTeX.

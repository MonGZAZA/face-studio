# Mission P4 — `src/modules_v2/` Clean-Room Studio UI Integration Summary

- **Date:** 2026-12-29
- **Branch:** `research`
- **Scope Boundary Preserved:** Zero edits to `src/research/cgfNet.ts`, `src/research/cgfNetProd.ts`, `src/reconstruct/*`, or `src/modules_v2/*`. All integrations route through a typed adapter layer (`src/app/modulesV2Bridge.ts`).
- **Design System Preserved:** Gallery Portrait (`#F6F3EC` paper stone, `#FFFEFB` elevated surface, `#171614` obsidian ink, `#1C4D3E` mineral green, `#B45814` warm amber, `1px solid #DFDAD0` hairline; `Instrument Serif` + `Plus Jakarta Sans` + `JetBrains Mono`; face-only 3D default; zero emojis; zero raw ML jargon outside `<>` Raw Data drawer).

---

## 1. Modules Wired From `src/modules_v2/` Into `src/app/`

| Module (`src/modules_v2/`) | Adapter Export (`src/app/modulesV2Bridge.ts`) | UI Integration Point |
|---|---|---|
| `autoCapture/reconstructWorker.ts` | `reconstructViaV2Worker(scan, onProgress, engine)` | `src/app/useStudioEngine.ts` — routes 5-photo reconstruction off the main thread using async `transferableScanCopy(scan)` with automatic fallback to `reconstruct()` in headless/Node environments. |
| `autoCapture/index.ts` (`AutoCaptureGate`, `sampleCaptureFrame`) | Direct import in `useStudioEngine.ts` | `src/app/CaptureView.tsx` & `src/App.tsx` — adds tactile `Auto-Snap` / `ถ่ายอัตโนมัติ` pill toggle (`bar-chip`, `aria-pressed`) alongside manual shutter capture. |
| `textureBaker/workerClient.ts` (`TextureBakeWorker`) | `bakeSeamlessSkinTexture(model)` | `src/app/StudioWorkspace.tsx` (`View` popover → `True Skin` / `ผิวจริง`) — runs z-buffered Spherical-Harmonics UV bake in a dedicated Web Worker (`textureBakeWorker-BUX8cxbI.js`) with clean fallback to `model.texture`. |
| `exporters/` (`exportGlb`, `exportObj`) | `exportWatertightGlbBytes`, `downloadWatertightGlb`, `exportWatertightObjText`, `downloadWatertightObj` | `src/app/StudioWorkspace.tsx` (`Export` tab) — adds one-tap `Download 3D (.GLB)` and `Download 3D (.OBJ)` rows generating watertight binary glTF 2.0 and ASCII Wavefront meshes. |
| `scanCompare/` (`upperCraniumStableMask`, `registerStableCranium`, `surfaceChange`) | `compareScansUpperCranium(prev, curr, triangles)` | `src/app/useStudioEngine.ts` (`previousModel` tracking) & `src/app/StudioWorkspace.tsx` (`Export` tab) — adds `Save baseline scan` / `Compare previous scan` (`ICP`) reporting RMS, Bridge Δ, Tip Δ, Alar Δ, and Mean Abs Δ in millimeters. |

---

## 2. Type Fixes & Bugs Caught During Verification

1. **Adapter type & async fixes (`src/app/modulesV2Bridge.ts`):**
   - Imported `RGBAImage` from `../core/image` (not re-exported by `../core/types`).
   - Awaited `transferableScanCopy(scan)` via `.then(...)` with worker-lifetime guard and error fallback.
   - Passed `textureSize: size` and removed extraneous `id` field on `TextureView` in `TextureBakeWorker.bake(...)`.
2. **Active pill hover contrast defect caught via Playwright visual QA (`src/app/studio.css:113`):**
   - On `desktop_studio_trueskin_1440x900.png`, clicking `True Skin` left the pointer hovering over the active pill. `.gp-pill:hover:not(:disabled)` (specificity `(0, 3, 0)`) overrode `.gp-pill.is-on` (`(0, 2, 0)`), rendering dark ink on an obsidian background.
   - Fixed line 113 to `.gp-pill:hover:not(:disabled):not(.is-on)` so active pills remain crisp paper-white on obsidian even while hovered. Verified visually on re-capture.

---

## 3. Verification & Playwright Visual QA Notes

All 6 screenshots were captured against `vite preview` (`http://127.0.0.1:4173`) via `scripts/qa_p4_screenshots.mjs` using pre-installed `chromium_headless_shell-1259` with SwiftShader WebGL and inspected directly via `read_file`:

- `desktop_welcome_1440x900.png`: Clean Gallery Portrait editorial landing, 5-angle arc diagram, `Start Camera`, `Try Sample Portrait`, device photo picker, zero clutter.
- `desktop_studio_plaster_1440x900.png`: Face-only plaster 3D default, crisp proportion metrics (`1.16×`, `38.9 mm`, `33.6 mm`, `39.3 mm`, `19.1 mm`), clean right panel with zero jargon.
- `desktop_studio_trueskin_1440x900.png`: `View` popover open; after CSS fix, **`True Skin`** and **`Face only`** active pills both render crisp white-on-obsidian contrast over the textured 3D face.
- `desktop_studio_export_1440x900.png`: `Export` tab cleanly displays `Download 3D (.GLB)`, `Download 3D (.OBJ)`, and `Save baseline scan` (`ICP`) alongside existing PNG/PLY/JSON exports.
- `mobile_welcome_390x844.png`: Balanced vertical stack, generous touch targets, crisp serif/sans hierarchy.
- `mobile_studio_plaster_390x844.png`: Clean responsive sheet layout, readable bottom controls and `Explore` tab metrics, zero clipping or horizontal overflow.

**Console errors:** `0` desktop / `0` mobile. **Page errors:** `0` desktop / `0` mobile.

---

## 4. Complete Timing & Performance Table

| Gate / Measurement | Result | Timing |
|---|---:|---:|
| `npm run typecheck` (`tsc --noEmit`) | `0` errors | included in build check |
| Hygiene suite (`indexHtml`, `cssHygiene`, `sourceHygiene`, `listenerHygiene`) | **15/15 passed** | `1.04 s` |
| `src/modules_v2/` + `src/app/modulesV2Bridge.test.ts` + `src/reconstruct/` | **15/15 files, 142/142 passed** | `14.01 s` |
| `src/app/modulesV2Bridge.test.ts` (`GLB` / `OBJ` export, ICP, `AutoCaptureGate`) | **4/4 passed** (`< 50 ms` each export) | `75 ms` |
| `npm run build` (`vite build`, emits `textureBakeWorker` + `reconstructWorker`) | **PASS** (177 modules) | `420 ms` |
| Playwright QA capture (`desktop 1440×900` + `mobile 390×844`, 6 PNGs) | **0 console / 0 page errors** | `15.84 s` |
| Mobile Studio `rAF` max frame gap (SwiftShader WebGL) | `57` frames | `33.4 ms` |
| Desktop Studio `rAF` max frame gap — Plaster (SwiftShader WebGL) | `19` frames | `100.0 ms` (`66.7 ms` run 2) |
| Desktop Studio `rAF` max frame gap — True Skin (SwiftShader WebGL) | `19` frames | `83.3 ms` (`50.1 ms` run 2) |
| **Worker chunks emitted** | `textureBakeWorker-BUX8cxbI.js` (`10.34 kB`), `reconstructWorker-BJOeaTMD.js` (`232.27 kB`) | — |

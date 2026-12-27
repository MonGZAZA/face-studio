# Face Studio — Architectural Atelier & Precision Instrument (Total UI/3D Rebuild)

## 1. Design Direction & Material System (`src/styles/atelier.css`)
- **Typography (100% self-hosted via `@fontsource`, zero third-party requests):**
  - Display headings: `Instrument Serif` (fallback `Georgia, 'Noto Sans Thai', serif`)
  - UI & body copy: `Plus Jakarta Sans` (`400/500/600`)
  - Precision millimeter & ratio readouts: `JetBrains Mono` (`tabular-nums`)
- **Material Palette:**
  - Canvas / Stage: warm architectural limestone `#F3F0E8`
  - Elevated Sheet: warm paper `#FAF8F3` with `1px solid #DFDBD0` hairlines
  - Ink hierarchy: deep carbon `#141413`, warm graphite `#5E5B53`, sandstone `#8F8B80`
  - Primary tactile controls: matte obsidian `#181816` pills with ivory `#FAF8F3` text
  - Single botanical/mineral accent: `#1D4E3E` (verified states & active 3D CAD caliper callouts)
  - Warm ochre `#B85D19` for camera posture nudges
- **Zero AI slop:** zero purple/blue/cyan gradients, zero glowing neon borders, zero emojis, zero nested card-in-card box soup.

## 2. Three Distinct Full-Viewport Stages
1. **Stage 01 — Editorial Arrival (`src/screens/WelcomeScreen.tsx`):**
   - Minimal shared `.atelier-bar` (`CHOM Face Studio` · `01 Capture — 02 3D Studio` · `EN/ไทย`).
   - Asymmetric magazine split: `Instrument Serif` headline, 3-step architectural diagram (`01`/`02`/`03`), privacy lock line; warm paper tactile start panel with obsidian **Open Guided Camera** pill and drag-and-drop **Select 5 Existing Photos** tray featuring 5 hand-crafted `1.25px` SVG head-angle silhouettes (*Front · Left · Right · Up · Down*).
2. **Stage 02 — Optical Instrument Camera (`src/scan/ScanScreen.tsx`, `src/scan/scan.css`):**
   - Centered rounded optical viewport (`max-width: 680px`, `border-radius: 20px`) resting on warm `#F3F0E8` limestone canvas.
   - 5-segment angle checklist (*Center · Left · Right · Up · Down*), calm single live instruction, and bottom 5-slot filmstrip with 1-tap retake (`CaptureController.clearSide`).
3. **Stage 03 — Full-Bleed 3D Sculpture Stage + Floating Editorial Dossier (`src/studio/StudioScreen.tsx`, `src/studio/FaceViewer.ts`, `src/studio/AnalysisPanel.tsx`):**
   - **3D Scene Overhaul:** Warm limestone radial vignette (`#F7F5EE → #EAE5D9`), museum-plaster 3-point lighting, matte alabaster **Sculpted Plaster** (`0xEAE4D8`, roughness `0.74`), **Fine Wireframe** overlay (`#1D4E3E`), and **Points** cloud (`#181816`).
   - **Interactive 3D CAD Caliper (`FaceViewer.setCaliperSpan`):** Projects active landmark pairs into viewport space every frame with crisp `#1D4E3E` caliper line, perpendicular end ticks, ringed endpoints, and `JetBrains Mono` pill label.
   - **Auto-Camera Choreography:** Clicking **Nose Base Width** / **Inner Eye Spacing** smoothly rotates to `Front`; clicking **Nose Bridge Length** / **Nasal Tip Projection** rotates to `Profile`.
   - **Floating Tactile Viewport Dock:** `Front · Left ¾ · Right ¾ · Profile · Basal` + `Photo · Sculpted Plaster · Wireframe · Points · Change Map · Measure`.
   - **Editorial Dossier:** Open `1px` hairline layout with **Scan Clarity Strip**, **Hero Nose-to-Eye Balance** horizontal visual scale bar, numbered `01–04` millimeter anatomy list, and collapsed-by-default **`<details>` Technical & model diagnostics** drawer (with Legacy Baseline comparison toggle).

## 3. Hard Invariants Preserved
- Zero edits to `src/research/cgfNet.ts`, `src/research/cgfNetProd.ts`, `src/reconstruct/reconstruct.ts`, `src/reconstruct/cgfProduction.ts`, `src/scan/burstMedian.ts`, or `src/research/captureGuidance.ts`.
- All fonts bundled locally (`indexHtml.test.ts` green).
- `?engine=baseline` and 100% local in-browser processing preserved.

## Stage 03 Right Toolbar & Dossier Total Rebuild

- **Defaults fixed (`src/studio/StudioScreen.tsx`):** Stage 03 now opens directly in **`3D`** mode (instead of legacy photo view) and on **`01 Proportions`** (instead of legacy `Looks`).
- **2-Mode Architectural Dossier Header:** Replaced the legacy 9-icon `FeatureTabs` bar with a calm two-mode segmented bar (`01 Proportions` | `02 Refine & Plan`) and a quiet single-row text-only sub-navigation strip (`Face · Eyes · Brows · Nose · Lips · Jaw · Skin · Presets`) with mineral-green underline and zero icons.
- **Persistent Horizontal Export Footer:** Replaced the 4 stacked gray `.btn-report` buttons inside `Looks` with a quiet pinned bottom strip (`EXPORT  Summary · 3D Report · .PLY · .JSON`), enabling `.PLY` and `.JSON` immediately on pristine scans.
- **Zero Box Soup (`src/studio/panels.tsx`, `src/studio/PlannerSection.tsx`, `src/styles/atelier.css`):** Converted `LooksPanel` to a numbered single-column hairline editorial list (`00 Natural you`, `01 ...`), collapsed `PlannerSection` into an accordion by default, restyled `SkinPanel`, `AnalysisPanel`, `SavedLooksSection`, `ProceduresSection`, and `FeatureProcedures` as open warm-paper (`#FAF8F3`) hairline rows (`1px solid #DFDBD0`), redesigned `.slider` into precision `2px` instrument tracks with mineral-green fills and `JetBrains Mono` readouts, and removed remaining `✨` emojis.
- **Decluttered 3D Stage:** `NaturalnessMeter` now appears only when edits are active (`!pristine || meterOpen`), keeping fresh scans visually unobstructed.

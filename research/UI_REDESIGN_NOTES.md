# Face Studio — Calm Clinical Studio UX/UI Redesign Notes

## 1. Visual & Typographic Direction
- **Replaced dark glowing aesthetic** (`#0F1218` charcoal + rose/gold gradients + stacked `backdrop-blur` glassmorphism + sweeping laser animation) with a **warm daylight clinical studio system**:
  - Canvas: `#F7F6F2` (warm stone paper)
  - Surface: `#FFFFFF` (crisp pure panels & controls)
  - Hairline borders: `1px solid #E6E4DD`
  - Primary ink: `#161615` (`> 14:1` contrast)
  - Secondary / tertiary ink: `#57554F` / `#63615B` (WCAG AA `>= 5.7:1`)
  - Single architectural accent: `#1F4E46` (deep mineral green) + `#E9F1EF` soft tint
  - Calm status colors: `#15803D` (emerald ready/high clarity), `#B45309` (amber gentle adjustment), `#B91C1C` (crimson error)
  - `font-variant-numeric: tabular-nums` on all millimeter, ratio, and percentage readouts
  - Zero emojis, zero glowing shadows, zero nested box soup

## 2. Before / After Information Hierarchy

| Area | Before | After (Calm Clinical Studio) |
|---|---|---|
| **Welcome (`WelcomeScreen.tsx`)** | Dark hero, glowing orb, laser sweep, 3 floating pills, single-photo upload | Clean daylight 2-column layout, 1 headline (*"Create your 3D face model in 5 photos"*), 1 privacy line, **Use Camera** + **Upload 5 Photos** (`multiple` up to 5) |
| **Capture (`ScanScreen.tsx`)** | Percentage counter, `< 35 cm` distance warning, no per-angle retake | **5-segment angle checklist** (*Center · Left · Right · Up · Down*), friendly arm's-length wording, **5-slot thumbnail filmstrip with 1-tap retake** (`CaptureController.clearSide`) |
| **3D Studio (`StudioScreen.tsx`, `FaceViewer.ts`)** | Dark charcoal/rose radial backdrop, cluttered display bar | Soft daylight stone backdrop (`#F2F0EA → #E6E3DA`), clean `63% / 37%` desktop split, **Front · Left 45° · Right 45° · Profile · Base** & **Photo · Smooth Clay · Change Map** |
| **Measurements (`AnalysisPanel.tsx`)** | Raw ML jargon (`CGF-Net v11.2`, `baryRef`, `PN-Curved`, `LTS`, `alpha_null`, `conformal`) in primary view | **Plain-English Scan Clarity Banner** + 1-click **Retake photos**, 5 plain-language rows (**Nose-to-Eye Balance**, **Nose Base Width**, **Eye Inner Spacing**, **Nose Bridge Length**, **Tip Projection**), **interactive 3D mesh highlight + minimal SVG face diagram**, and collapsed-by-default **`<details>` Technical & model details** drawer (with legacy Baseline switcher) |

## 3. Hard Invariants Preserved
- Zero edits to `src/research/cgfNet.ts`, `src/research/cgfNetProd.ts`, `src/reconstruct/reconstruct.ts`, `src/reconstruct/cgfProduction.ts`, `src/scan/burstMedian.ts`, or `src/research/captureGuidance.ts`.
- `?engine=baseline` and `localStorage` engine switching preserved.
- 100% local browser processing; zero image uploads.

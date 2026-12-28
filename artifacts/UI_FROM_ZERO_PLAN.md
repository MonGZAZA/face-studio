# Face Studio — Zero-Anchoring Consumer UI Blueprint (`src/app/`)

## 1. Research Synthesis & Design Pillars

Synthesized from live research across consumer 3D, biometric face capture, and calm industrial products:

1. **Apple Face ID Setup (Guided Head Turn):**
   - One reactive circular/arc progress ring anchored around the live face. Zero telemetry readouts, zero stacked warning cards, zero walls of text.
   - Tesler's Law: the system absorbs angle tracking, sharpness checks, and distance math, surfacing **one short human phrase at a time** (*"Look straight ahead"*, *"Turn slowly left"*, *"A little further back"*) plus automatic burst capture when aligned (or one tactile shutter fallback).
   - Graceful recovery: if the user drops out of alignment, the ring calmly pauses and waits rather than flashing jarring red error boxes.

2. **Polycam Web / Luma AI / Spline (Canvas-First 3D Viewer):**
   - **Edge-to-edge full-viewport 3D stage** — NO right-hand spreadsheet sidebar, NO harsh dark WebGL rectangle.
   - Flattering soft warm-gallery studio lighting (`HemisphereLight` + soft key + warm fill + subtle rim) on a luminous bone-plaster gradient canvas (`#F5F2EB -> #E8E3D7`).
   - **Floating bottom-center pill** for view/material/action controls and **transient subtle gesture hint** (*"Drag to orbit · Tap a pin to measure"*) that disappears after first interaction.
   - **Progressive disclosure:** Technical/developer numbers live strictly inside a tiny unobtrusive corner button (`<>` / `Raw Data`) opening a clean drawer—100% invisible during normal consumer use.

3. **Oura / Teenage Engineering / Nothing / Aesop (Material & Typographic Craft):**
   - Warm monochrome bone/alabaster canvas (`#F6F3EC`), crisp pure paper floating sheets (`#FFFEFB`), carbon ink (`#171614`), stone graphite (`#625E56`), single mineral accent (`#1C4D3E`), warm amber nudge (`#B45814`), and sharp `1px solid #DFDAD0` hairlines.
   - **NO** purple/indigo/cyan gradients, **NO** neon glows, **NO** dark SaaS boxes, **NO** nested card-in-a-card containers, **NO** emojis anywhere.
   - Self-hosted editorial typography (zero external CDN requests, offline-safe, `indexHtml.test.ts` compliant):
     - Display: **`Instrument Serif`** (warm human authority)
     - UI & Body: **`Plus Jakarta Sans`** (clean, airy legibility)
     - Numbers / mm Readouts: **`JetBrains Mono`** (`tabular-nums`)

---

## 2. Fresh Spatial Concept: **"Gallery Portrait"**

Completely discards the old *"webcam box + right-side data table"* architecture in favor of a **single full-bleed spatial canvas** across all 3 moments:

```
┌─────────────────────────────────────────────────────────────────────┐
│  face studio                         [TH/EN]  [<>]  [New scan]     │  ← whisper-quiet floating bar
│                                                                     │
│                                                                     │
│                   FULL-BLEED GALLERY CANVAS                         │
│                                                                     │
│         Stage A: Calm Welcome (floating portrait card + CTA)        │
│         Stage B: Live Face-ID Ring (full-bleed camera + 5 dots)     │
│         Stage C: Interactive 3D Sculpted Face + on-model pins       │
│                                                                     │
│                                                                     │
│         ┌─────────────────────────────────────────────┐             │
│         │  Balance  ·  Nose Width  ·  Bridge & Tip    │             │  ← floating bottom dock
│         └─────────────────────────────────────────────┘             │
└─────────────────────────────────────────────────────────────────────┘
```

### Exact User Journey (3 Effortless States + Building Transition)

1. **Start (`welcome`):**
   - Clean, centered warm-gallery composition with massive breathing room (zero 3-card SaaS grids).
   - Minimal inline SVG **5-angle portrait arc diagram** showing visually how 5 gentle head angles build a 3D face.
   - Short editorial headline (*"Your face in 3D, from five gentle angles."*) + 1-line privacy note (*"Stays 100% on your device — never uploaded."*).
   - **One** primary matte-obsidian pill button: **`Start Camera`**, a quiet secondary action: **`Try Sample Portrait`**, and a subtle hairline drag-and-drop link: **`or choose 5 photos`**.

2. **Guided Capture (`capture`):**
   - Full-bleed mirrored live camera inside a warm-stone frame with a **single Face-ID-style reactive oval + 5-segment progress arc** (Center · Left · Right · Up · Down).
   - **One** short human phrase floating cleanly at the bottom above the shutter/progress row (*"Center your face"*, *"Slowly turn left"*, *"Step slightly back"*).
   - **5 tappable angle thumbnails** along the bottom edge—tapping any filled slot lets the user redo just that single angle without restarting.
   - Crisp manual shutter button (for accessibility / instant override) alongside automatic alignment capture.

3. **Building (`building`):**
   - Quiet full-canvas alabaster stage with an animated thin circular hairline ring, one plain status phrase (*"Shaping your 3D portrait…"*), and smooth progress bar.

4. **Interactive 3D Portrait (`result`):**
   - **The 3D face fills 100% of the viewport** (`SculptureStage.tsx`, built from scratch with Three.js — smooth gallery lighting, **Sculpted Plaster** default or **True Photo** / **Wire** surface switcher).
   - **Direct On-Model Measurement Pins:** Subtle numbered dots sit directly on the 3D nose & inner eyes (projected cleanly from vertex coordinates each frame). Clicking any pin smoothly glides the camera to the ideal angle (front for width/balance, side profile for bridge/tip), draws a crisp **3D caliper line** right across the anatomy, and opens **one compact floating bottom explanation card**.
   - **Floating 4-Tab Bottom Dock:**
     - `Balance` (Nose-to-eye ratio on a clean visual hairline scale)
     - `Nose Width` (Outer nostril width in mm + live front caliper)
     - `Bridge & Tip` (Length & forward tip projection in mm + automatic smooth glide to side profile)
     - `Quality` (Simple plain-English scan clarity score: e.g. *"5 of 5 angles sharp"*, with 1-tap `Retake` button)
   - **Corner `Raw Data` Drawer (`<>` icon):** Unobtrusive icon button in the top-right corner revealing `CGF-Net` / `Baseline (B0)` engine switcher, `baryRef`, `PN-Curved`, `LTS`, `alpha_null`, `PI90`, latency, and `.PLY` / `.JSON` mesh exports. Completely hidden during normal use.

---

## 3. Clean-Room Separation Architecture

- **Untouched math & engine layer:**
  - `src/research/cgfNet.ts`, `src/research/cgfNetProd.ts`, `src/research/captureGuidance.ts`
  - `src/reconstruct/*` (incl. `cgfProduction.ts`, `reconstruct.ts`, `reconstructWorker.ts`, `runReconstruct.ts`)
  - `src/scan/captureController.ts`, `src/scan/burstMedian.ts`, `src/scan/detector.ts`, `src/scan/photo.ts`, `src/scan/liveGuidanceBridge.ts`, etc.
  - `src/core/*`, `src/analysis/*`, `src/data/*`, `src/chom/consent.ts`
- **Quarantined legacy UI:** `src/_legacy_archive/` (not imported by the new app).
- **Brand-new clean-room app (`src/app/`):**
  - `src/app/useStudioEngine.ts` — thin headless React hook owning camera stream, 5 photo slots, live guidance phrase, burst capture, file upload, reconstruction lifecycle, 3D mesh buffers, and plain-language measurements.
  - `src/app/WelcomeView.tsx` — calm gallery arrival & 5-angle SVG arc illustration.
  - `src/app/CaptureView.tsx` — Face-ID-style reactive oval ring, 5 tappable retake thumbnails, single-phrase coach.
  - `src/app/SculptureStage.tsx` — built-from-scratch Three.js gallery-lit 3D stage with smooth damped camera glides, `Photo` / `Plaster` / `Wire` shading, projected on-model pins, and live caliper line overlay.
  - `src/app/ResultView.tsx` — edge-to-edge 3D stage, floating 4-tab bottom dock, compact single-card readout, and hidden corner `Raw Data` drawer.
  - `src/app/app.css` — complete warm-gallery design token system & responsive mobile/desktop layout (`390px` portrait to `1440px+` desktop).
- **Preserved invariants:**
  - 100% local in-browser processing, zero uploads.
  - `?engine=baseline` and `Raw Data` engine switch work cleanly.
  - Zero third-party network requests (`indexHtml.test.ts` green).
  - All hygiene checks (`cssHygiene.test.ts`, `sourceHygiene.test.ts`, `listenerHygiene.test.ts`) green.

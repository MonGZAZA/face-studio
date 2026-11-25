# CHOM Face Studio (proof of concept)

CHOM Face Studio is a mobile-first web app. It scans a person's face with a phone camera, builds a textured 3D model of it, and lets them try aesthetic changes on that model. The editor works like The Sims 4 "Create a Sim": you adjust the nose, eyes, lips, jaw, chin and face shape, and clear acne. Built-in **naturalness limits** stop the result from ever looking weird.

```
Scan (or photo, or sample face)  ->  3D reconstruction  ->  Studio (shape + skin edits, before/after, photo view)
```

Everything runs **on the device** in the browser. No server, and no image ever leaves the phone.

---

## Run it

Requirements: Node 20+ and the dependencies already in `node_modules` (otherwise run `npm install` once).

| Command | What it does |
| --- | --- |
| `npm run dev` | Dev server at http://localhost:5173 (desktop; the webcam works on localhost) |
| `npm run dev:phone` | HTTPS dev server on your LAN, for testing the real camera scan on a phone |
| `npm test` | All unit and integration tests (vitest, Node) |
| `npm run typecheck` | `tsc --noEmit` |
| `npm run build` | Typecheck plus production build into `dist/` |
| `npm run preview` | Serve the production build |

### On a phone

Browsers only allow camera access on **HTTPS** (or localhost), so:

1. Run `npm run dev:phone` on the PC. Vite prints a `Network:` URL.
2. Put the phone on the **same Wi-Fi** as the PC.
3. On the phone, open `https://<PC-LAN-IP>:5173`. To find the IP, run `ipconfig` on Windows and read "IPv4 Address" (for example `https://192.168.1.23:5173`).
4. The certificate is self-signed, so accept the warning: on Chrome, *Advanced -> Proceed*; on Safari, *Show Details -> visit this website*.
5. Allow camera access when the scan starts.

If the phone can't reach the PC (because of a guest network or a firewall), use a tunnel instead:

```
npm run dev:phone
ngrok http https://localhost:5173
```

Then open the `https://….ngrok-free.app` URL on the phone. Windows Firewall may also need to allow Node on private networks.

No camera handy? **"Try with a sample face"** on the welcome screen opens the studio with a built-in demo face. **"Upload a photo"** builds a model from a single front-facing photo.

---

## Architecture

```
                         ┌──────────────────────────── browser / phone ─────────────────────────────┐
                         │                                                                            │
  camera ──► src/scan ───┤  MediaPipe FaceLandmarker (WASM, GPU→CPU)  478 landmarks + head pose       │
  photo  ──►  detectPhoto│  CaptureController: pose bins (frontal, ±4 yaw, up/down), blur/blink/light │
                         │  gates  ──►  ScanResult { views[], frontalIndex }                          │
                         │                         │                                                  │
                         │                         ▼                                                  │
                         │  src/reconstruct   align views (similarity per view) ─► robust fusion of   │
                         │                    468 vertices (metric cm via iris) ─► bake UV texture   │
                         │                    from best views (exposure match, push-pull fill)        │
                         │                         │                                                  │
                         │                         ▼  FaceModel { positions, uvs, triangles,          │
                         │                         │              texture 1024², frontal photo }      │
                         │          ┌──────────────┼───────────────────────┐                          │
                         │          ▼              ▼                       ▼                          │
                         │   src/edit         src/skin (Web Worker)   src/photo                       │
                         │   27 controls ─►   blemish detect + heal,  warp the original frontal photo │
                         │   displacement     smooth, even tone       with the edited mesh + skin     │
                         │   fields + guards  ─► retouched texture    delta ─► "Photo" view           │
                         │          │              │                       │                          │
                         │          └──────────────┴──────────┬────────────┘                          │
                         │                                    ▼                                       │
                         │   src/studio  StudioScreen + FaceViewer (three.js) : sliders, presets,     │
                         │               naturalness meter, compare, undo/redo, tap-to-select, share  │
                         └────────────────────────────────────────────────────────────────────────────┘
```

The shared contracts live in `src/core/types.ts`. Every algorithm works on plain data (`Float32Array` geometry and `RGBAImage` pixel buffers), so it runs and is unit-tested in Node. Browser-only code (camera, canvas, WebGL, workers) is kept in thin files.

### Module map

| Path | Role |
| --- | --- |
| `src/App.tsx` | App state machine: welcome → scan / photo / sample → processing → studio. Lazy-loads the heavy chunks and drops stale async results. |
| `src/core/` | Shared contracts (`types.ts`), the pure `RGBAImage` helpers (`image.ts`) and named landmark indices (`landmarks.ts`). |
| `src/data/canonicalFace.ts` | MediaPipe canonical 468-vertex face: positions (cm), UVs, 898 triangles, silhouette loop, left/right mirror map. Generated by `scripts/gen-canonical.mjs` from `assets-src/canonical_face_model.obj`. |
| `src/scan/` | `ScanScreen` (guided capture UI), detector wrapper, pose estimation, quality gates, `CaptureController` state machine, `detectPhoto`, `preloadDetector`. |
| `src/reconstruct/` | `reconstruct()`: multi-view alignment and fusion, texture baking, inpainting. `createSampleFace()` is the procedural demo face. |
| `src/edit/` | `createEditEngine()`: personalised displacement bases, soft knee, proportion guards, mesh-validity guard, presets, `featureOfVertex` for tap-to-select. |
| `src/skin/` | `createSkinEngine()`: skin mask, blemish detection, patch-based healing, frequency-separated smoothing, tone evening, healing brush. |
| `src/photo/` | `createPhotoRenderer()`: projects the model onto the frontal photo and warps it with a face + ring mesh, adding the retouched skin delta. |
| `src/studio/` | `StudioScreen`, `FaceViewer` (three.js renderer and orbit), panels, history, tweening, skin Web Worker runner. |
| `src/ui/`, `src/screens/` | UI kit (Slider, Switch, Dialog, Toast, NaturalnessMeter, …) and the Welcome and Processing screens. |
| `public/models`, `public/wasm` | MediaPipe `face_landmarker.task` model and the tasks-vision WASM runtime, served locally (works offline). |
| `src/integration.test.ts` | Headless end-to-end checks: sample face → edit → skin; synthetic scan → reconstruct → edit → skin → photo. |

---

## How the naturalness limits work

Each slider value lies in [-1, 1] and maps to a realistic procedure range (for example nose width ±3 mm, chin ±6 mm, eyes ±8 %). `engine.apply(params)` then works in these steps:

1. **Personalised, local, symmetric edits.** Each control is a smooth displacement field built in the person's own face frame, with feathered falloffs. It is mirror-symmetric and scales with their face size. The person's own asymmetries are kept, because displacements are *added* to their mesh.
2. **Soft knee.** Up to 0.65 a slider acts 1:1. Beyond that it meets gentle resistance and levels off (the amber zone on the slider).
3. **Naturalness score** (0-100, shown on the meter). It is `100·exp(-E)`, where E sums the size of each edit, a penalty for many large simultaneous edits, and how far facial proportions drift outside population norms. There are 14 norms, including facial thirds, eye spacing against eye width, nose width against intercanthal distance, mouth width, upper/lower lip ratio, the nasofrontal and nasolabial angles, Goode tip projection, chin-to-lip projection, jaw-to-face width and canthal tilt. They are widened to include the person's own starting values, so nobody gets pushed toward an "average" face.
4. **Mesh validity.** No triangle may collapse, balloon, fold or flip.
5. **Scale-back.** If a combination breaks the floor (score ≥ 55), a proportion band, the natural surface-strain margins (stricter than the hard validity limits, so natural mode never looks more squeezed than free mode) or a displacement cap, the engine scales back. Each stage is continuous in the sliders, so a 0.01 slider step never makes the face pop. Each feature has its own budget, so pushing the nose never retracts the jaw unless a proportion actually involves both. Only the controls pushing a violated proportion outward give way. Sliders never flip sign and never exceed what was asked. `effective` is reported **in slider units** (the soft knee is inverted), so the thumb shows what is really applied, `apply(effective)` reproduces the same face, and re-grabbing a slider never shrinks the edit. A short note explains any limit, for example "Eyes limited to keep proportions natural".

The user can switch **Natural limits** off, after a confirmation dialog. Then only the hard ±1 range and mesh validity apply.

### Studio interaction notes

- **Looks combine.** A look only replaces the sliders of the features it is about (Refined nose + Fuller lips can both be on, and hand-made edits on other features are kept). Tapping an active look removes it. "Natural you" resets every shape slider.
- **Back is safe.** The Android back gesture or browser Back works like the in-app Back button: it cancels a scan, and in the studio it asks before discarding edits. Reloading with edits asks first.
- **Thumb reach.** Undo / Redo sit next to Compare at the bottom of the preview. Skin (acne removal) is the second tab. On screens under 700 px tall the slider hint lines are hidden so more sliders fit.
- **Healing brush.** It zooms the face to 1.8x and folds the sheet away, with the status, Undo and Done in a bar at the bottom of the preview. Double-tap-to-reset is off while healing, so quick taps on neighbouring spots all heal.
- **Photo view.** While a slider or look tween is moving, the photo warps at reduced resolution (about 0.26 Mpx, roughly 3 ms on a desktop). It renders once at full resolution when the slider is released.
- **Scan.** "Start scan" is always on screen. Switching apps or locking the phone pauses the scan ("Camera paused - Tap to continue") and keeps the views already captured. When the camera can't be used, "Use a photo instead" opens the photo picker directly.

### Mouse and keyboard (desktop)

On a computer (window at least 900 px wide) the edit tools move to a side panel and the 3D face takes the rest of the screen.

| Action | Mouse / key |
| --- | --- |
| Reshape a feature directly | **Left-drag on it** (hovering shows which feature you will grab) |
| Turn the face | Right-drag, or left-drag on the background |
| Move the face | Shift + drag, or middle-drag |
| Zoom | Scroll wheel |
| Compare with the original | Hold **Space** (or hold the Compare button) |
| Jump to a tab | **1–9** (Looks, Skin, then each feature) |
| Undo / Redo | Ctrl+Z / Ctrl+Y (or Ctrl+Shift+Z) |
| Reset the camera | **R** |

Drag directions follow the face, not the screen: dragging a nostril, eye, mouth corner or jaw corner **away from the midline** makes it wider or further apart, and dragging **up/down** moves it up/down. Dragging the chin down makes it longer. In a 3/4 or profile view, dragging toward the front of the face projects the nose tip, chin or cheekbones. A full slider range is about 170 px of drag. Sculpting goes through exactly the same naturalness limits as the sliders, and each drag is one undo step. The mapping lives in `src/studio/sculpt.ts` (with tests).

Skin tools keep pores and texture. Smoothing only reduces mid-frequency blotchiness, tone evening only corrects local redness (it never lightens or whitens), and healed spots are filled with real neighbouring texture.

---

## Real-device testing (debug mode)

Open the app with `?debug=1` (for example `https://192.168.1.23:5173/?debug=1`). The setting is remembered on that phone; `?debug=0` turns it off.

- The scan screen shows a live readout: detector fps, head yaw/pitch/roll, sharpness, brightness, phase, filled pose bins, and the current instruction or problem.
- **Export log** (on the scan screen, and in the studio top bar after a scan) downloads a JSON file with device and camera info, a timeline of pose, quality and instructions (about 10 samples per second), every captured view's angles and quality, the outcome, and recent analytics events.
- The log contains **no images and no landmark coordinates**, only numbers, so it is safe to send back for tuning.

What to test: 5-10 scans on 2-3 phones (an iPhone and a mid-range Android), different skin tones, with and without glasses, bright and dim light. Send the logs plus a note on whether the 3D face looks like the person.

## Seeing small edits

- **Feature focus.** Selecting a feature (by tab, tap or keyboard) zooms the camera onto it: eyes and lips about 1.75x, nose 1.65x, brows 1.6x, jaw 1.2x. Press R or double-tap to return.
- **Profile inset.** Nose and jaw show a live side view in the lower-left corner, so the front and profile change together, like a surgeon's photo set.
- **3D before/after split.** The Split button works in 3D as well as in Photo view: the original face on the left, the edited face on the right, with a draggable divider. You can still turn the face while split.

## Realism

- **Delighting** (`src/reconstruct/delight.ts`). After baking, the low-frequency shading over the skin is estimated on a small grid (eyes, brows, lips and nostrils are masked out) and half of it is divided out. It works on luma only, with the gain capped at 0.75-1.4. Room shadows and hotspots soften while skin colour, pores and freckles stay. Applied to scans and photos, not to the sample face.
- **Glossy eyes and lips.** The viewer gives the eye and lip triangles their own physical materials (clear-coat on the eyes, a soft sheen on the lips), so they catch highlights as the face turns. The eyes are still part of the surface, not separate eyeballs.
- **Neck.** A soft skin-toned neck, coloured from the person's cheeks, sits behind the jaw and fades out at the bottom, so the face reads as a head rather than a floating mask.
- The viewer already refines the 468-vertex mesh (Phong tessellation) for smooth silhouettes.

## Naturalness score (what the meter shows)

The limiter (see above) still works on slider energy and guarantees the floor of 55 in natural mode. The **displayed** score also measures **visible change**: the RMS surface displacement of each feature, normalised per face by the largest change any single natural slider of that feature can make. When the face changes less than the sliders suggest (opposing edits that cancel out, or near-invisible sliders such as tip size), that feature's energy is discounted, down to 35%. Visible change can only forgive, never add, so the natural-mode floor still holds. With limits off, the strict slider-energy score is shown. The norms and weights should be tuned with surgeons once real scans exist.

## CHOM integration

- **Consent.** Before the first scan or photo, a dialog explains that face data is processed on the device only, and records consent (with a policy version) in local storage. Under Thai PDPA, face data used for this purpose is sensitive personal data, so the copy and flow need sign-off from CHOM's DPO / legal team before launch.
- **Saved looks** (`src/chom/looksStore.ts`). In the Looks tab, "Save this look" stores the slider values, skin settings, naturalness and a 256 px JPEG thumbnail **on this device only**. It keeps up to 12 looks and drops the oldest when storage is full. Tap a card to apply it to the current face; heal taps are not carried over, since they belong to one face.
  - `LooksStore` is the seam for the backend: a Supabase store would write a look to `ai_simulations` (params as JSON, thumbnail in a private storage bucket).
  - It is intentionally not connected yet. The database security migration (`supabase/migrations/20261120_security_hardening.sql`) must be applied first.
- **Procedures for this look** (`src/chom/procedures.ts`). The current edits are mapped to procedures from the CHOM catalogue, using the same ids, names, price ranges and downtime as `apps/web/src/data/catalog.ts`, so the platform can join on `id`. Edits that no common procedure can make (eye spacing, mouth width or height) are called out. Prices are indicative ranges, shown with a "not a medical prediction" note.
- **Analytics hooks** (`src/core/analytics.ts`).
  - Events cover the scan funnel (start, complete, cancel, photo, no face), reconstruction time, feature selection, edits, sculpting, looks, compare, share, saves and procedure views.
  - Nothing is sent anywhere: events stay in memory (and in the console in dev) until the host app attaches a sink with `setAnalyticsSink()` after consent.
  - Events never include images, landmarks or measurements.

## Performance and offline

- **Reconstruction runs in a Web Worker** (`src/reconstruct/runReconstruct.ts`), falling back to the main thread if workers are unavailable. On a desktop an 11-view synthetic scan takes about 1 s, with main-thread stalls under 20 ms.
- **Installable and offline.** `public/manifest.webmanifest` and `public/sw.js` make the production build installable ("Add to Home Screen") and usable offline after the first visit.
  - The face model, WASM and build assets are cached. Pages are network-first, falling back to the cached shell.
  - The service worker only registers in production builds over HTTPS or localhost. Bump `VERSION` in `sw.js` on each release.
  - It could not be verified inside the Claude desktop browser pane, which blocks service workers; check it in Chrome or Safari.

## Procedure coverage

The editor was checked against the facial procedures listed by facial plastic surgery societies and university clinics, plus the procedures most requested in Thailand and Korea. Every editor control is linked to procedures in `src/chom/procedures.ts`, and a test enforces that no control is left unmapped.

| Area | Procedure (Thai) | Control(s) |
| --- | --- | --- |
| Nose | Augmentation rhinoplasty, bridge (เสริมจมูก, สันจมูก) | Bridge height, **Bridge start** (radix) |
| Nose | Dorsal hump reduction / osteotomy (ลดโหนก, ตัดกระดูกจมูก) | **Hump**, **Bridge width** |
| Nose | Tip plasty (ปลายจมูก) | Tip projection, tip rotation, tip size, nose length |
| Nose | Alar base reduction (ตัดปีกจมูก) | Nose width |
| Eyes | Double eyelid (ตาสองชั้น) | **Double eyelid** (crease drawn into the texture), plus the "Double eyelid" look |
| Eyes | Epicanthoplasty (เปิดหัวตา) | **Inner corner** |
| Eyes | Lateral canthoplasty (เปิดหางตา) | **Outer corner**, tilt |
| Eyes | Ptosis correction (แก้ตาตก) | **Opening** |
| Eyes | Tear-trough filler / lower blepharoplasty (ใต้ตา) | **Under-eye** |
| Brows | Brow lift (ยกคิ้ว) | Brow height, arch |
| Forehead | Forehead augmentation (เสริมหน้าผาก) | **Forehead** |
| Temples | Temple filler (ขมับ) | **Temples** |
| Cheeks | Malar augmentation / cheekbone reduction (โหนกแก้ม) | Cheekbones |
| Cheeks | Apple-cheek / mid-face filler | **Apple cheeks** |
| Cheeks | Buccal fat removal (กระพุ้งแก้ม) | Cheek fullness |
| Cheeks | Nasolabial fold filler (ร่องแก้ม) | **Smile lines** |
| Jaw | Mandibular angle reduction, masseter botox (ตัดกราม, เหลากราม, โบท็อกซ์กราม) | Jaw width, jaw angle |
| Jaw | V-line contouring | V-line, face width |
| Chin | Genioplasty / chin implant (เสริมคาง) | Chin forward, chin length, chin width, lower face |
| Lower face | Facelift / thread lift (ดึงหน้า, ร้อยไหม) | **Jowl lift** |
| Lips | Lip filler / reduction (ปาก) | Upper lip, lower lip, corners, mouth width |
| Lips | Lip lift (ยกริมฝีปาก) | **Lip lift** |
| Lips | Cupid's bow / lip contouring (ปากกระจับ) | **Cupid's bow** |
| Whole face | Facial asymmetry correction (แก้หน้าเบี้ยว) | **Symmetry** (0-100%, blends toward the face's own mirror image), plus the "Balanced symmetry" look |
| Whole face | Fat grafting / volume restoration (เติมไขมัน, หน้าเด็ก) | "Youthful volume" look (temples, mid-cheeks, smile lines, forehead, under-eye, jowls) |
| Cheeks | Dimpleplasty (ลักยิ้ม) | **Dimples** (drawn into the texture beside the mouth corners) |
| Skin | Botox for wrinkles: forehead lines, frown lines, crow's feet (โบท็อกซ์ลดริ้วรอย) | Skin tab: **Smooth wrinkles** |
| Skin | Melasma, freckles, sun spots (ฝ้า กระ จุดด่างดำ) | Skin tab: **Fade dark spots** |
| Skin | Acne, scar and mole treatment, lasers | Skin tab: clear blemishes, smooth, even tone, healing brush |

**Bold** marks controls added in the last two rounds (45 shape/texture controls plus 5 skin sliders in total). Natural limits, symmetry and the mesh-validity guard apply to all of them; each has a locality test (it moves its own region and nothing far away).

**Not simulated, on purpose:**
- Otoplasty: ears are not part of the face scan.
- Neck lift and chin liposuction: the neck is not scanned.
- Hairline lowering and hair transplant: hair is not modelled.
- Septoplasty: a breathing procedure with no visible change.
- Forehead reduction / hairline lowering: needs hair, which is not modelled.

Procedures that are not in the CHOM web catalogue yet (alar reduction, epicanthoplasty, ptosis correction, forehead augmentation, facelift and others) show "Price on consultation". Add them to `apps/web/src/data/catalog.ts`, then copy the price range into `src/chom/procedures.ts`.

How the newest tools work:
- **Symmetry** builds a displacement field from the scanned face to its own mirror average (in the personal face frame), so it corrects a deviated nose, uneven jaw or brows and leaves a symmetric face unchanged. It is one-sided (0-100%), goes through the natural limits and mesh-validity guard like every other control, and is excluded from the "edits keep your own asymmetry" guarantee on purpose.
- **Smooth wrinkles** lifts only the band of fine dark lines (about 1-6 px at 1024²) inside forehead, frown-line and crow's-feet zones, capped at the surrounding skin level, and always keeps about 10% of each line so the result does not look frozen.
- **Fade dark spots** lifts patches darker than the local skin tone at a medium scale (melasma, freckles, sun spots) inside the skin mask. Strongly red areas are skipped (Even tone and blemish removal handle redness).
- **Dimples** and the **double-eyelid crease** are texture-only (painted shading), because both are far below the 468-vertex mesh resolution. They show in 3D and in the Photo view.

Sources used for the procedure list: [AAFPRS procedures](https://www.aafprs.org/AAFPRS/Procedures/Home.aspx), [Stanford facial plastic surgery](https://aemreview.stanfordhealthcare.org/medical-treatments/f/facial-plastic-surgery/procedures.html), [UPMC / Pitt cosmetic facial plastic surgery](https://www.otolaryngology.pitt.edu/divisions/facial-plastic-reconstructive-surgery/cosmetic-facial-plastic-surgery), [Statista, Thailand face and head procedures](https://statista.com/statistics/1012523/thailand-number-face-head-surgical-procedures-by-type), [Thieme, component dorsal hump reduction](https://www.thieme-connect.de/products/ejournals/html/10.1055/s-0041-1723827), [Bangkok Hospital plastic surgery services (Thai)](https://www.bangkokhospital.com/th/bangkok/center-clinic/surgery/bangkok-plastic-surgery-and-reconstruction-center/our-surgical-services), [KTC: facelift types (Thai)](https://www.ktc.co.th/article/healthy-beauty/beauty/surgical-facelift), [KTC: beauty clinics and treatments (Thai)](https://www.ktc.co.th/article/healthy-beauty/beauty/beauty-and-operative-clinic), [KTC: thread lift (Thai)](https://www.ktc.co.th/article/healthy-beauty/beauty/thread-lift), [Thaiger: fillers and botox (Thai)](https://thethaiger.com/th/news/1466310/), [HDmall: rhinoplasty types (Thai)](https://hdmall.co.th/blog/hdcare/type-of-rhinoplasty/).

## Demo face

"Try with a sample face" loads `public/demo/demo-face-2.jpg`, an AI-generated portrait of a person who does not exist (StyleGAN, public domain on Wikimedia Commons; see `public/demo/CREDITS.md`). It runs through the same photo pipeline as an uploaded selfie and opens in the Photo view. If the photo or the face detector cannot load, the app falls back to the painted procedural face. Commons notes that the UK and Hong Kong give computer-generated images 50 years of copyright, so have legal confirm this, or use a licensed synthetic face, before any public or commercial use.

## Language (ไทย / EN)

A ไทย / EN switch sits in the welcome screen corner and the studio top bar. The choice is remembered on the device; the first visit follows the browser language. `src/i18n.ts` keys translations by their English text (`tr('Compare')`), translates dynamic messages such as limit notes and toast texts by pattern, and falls back to English for anything missing. A test checks that every control label, hint and look has a Thai translation, so new controls cannot ship untranslated. The scan screen already shows Thai sub-lines under each instruction.

## Photo view interactions

- **Tap a feature on the photo** to open its tab (the nearest photo landmark decides the feature).
- **Feature zoom:** selecting Eyes, Nose, Lips, Brows or Jaw zooms the photo onto that feature, as the 3D camera does. "Whole face" zooms back out. The zoom re-centres when the window is resized.
- **Mouse on the photo (desktop):** hovering shows the feature name, and dragging a feature sculpts it with the same mapping and natural limits as in 3D (the photo is treated as a frontal view).
- Saved looks made in Photo view use a crop of the edited photo as their thumbnail.

## Slider panels

Each feature shows its 3-4 most-used sliders first; the rest sit under "More options". That section opens on its own whenever one of its sliders is edited (for example by a Look or Undo), so an active edit is never hidden. Which controls count as "more" is set in `ADVANCED` in `src/edit/controls.ts`. Every feature panel also ends with "Achievable with": the one or two procedures that match the edits on that feature, with price ranges. Tapping one opens the same detail dialog as the Looks tab.

## Sample face speed

The photo demo face is built once per session and cached. The app also starts building it in the background (in the reconstruction worker) about 2.5 s after the welcome screen appears. Opening "Try with a sample face" then takes about 0.3 s instead of about 8 s, including after "Start over".

## Consultation tools

### Analysis tab (`src/analysis/metrics.ts`, `src/studio/AnalysisPanel.tsx`)

Eight measurements of the original and edited face, each shown with a range bar and a "typical range" chip:

- nose width ÷ inner-eye distance (Asian guideline ≈ 1, Park 2015)
- mouth width ÷ nose width (canon ≈ 1.5)
- eye width ÷ inner-eye distance (facial fifths)
- middle ÷ lower third, and upper lip ÷ lips-to-chin (≈ 1 : 2)
- nose–lip angle (Thai survey ideals: about 88–98° for women, 97–108° for men)
- forehead–nose angle
- lower lip to Ricketts' E-line

Profile values are marked approximate. Because 468 landmarks only roughly locate the columella and lips, these metrics are calibrated so the canonical average face lands in the middle of each range. Reviews warn that canons vary by ethnicity and sex, so the app presents them as guidance, not targets.

**Proportion guides** draw facial thirds, fifths through the eye corners, nose width and mouth width on the photo. They use `PhotoRenderer.projectEdited`, so they follow every edit and zoom with the photo.

### Recovery preview (`src/chom/recovery.ts`)

A timeline in the Analysis tab (day 2, week 1, week 2, month 1, month 3, month 6, final) adds typical swelling to the edited areas, in 3D and on the photo, with a short note for each stage. The swelling curves follow published patient guidance:

- **Rhinoplasty:** peaks around days 2–7, about half gone at 6 weeks, ~90% by 6 months, tip settled by ~12 months (ASPS, University of Utah Health).
- **Double eyelid:** suture 1–3 days, incisional 7–14 days.
- **Bone contouring:** 2–4 weeks for the main swelling.
- **Fillers:** about a week.

This is illustrative only.

### Procedure planner (`src/chom/techniques.ts`)

The Looks tab opens with "Plan by procedure": 6 procedures and 21 techniques, each with a typical visible change, downtime, how long it lasts and a trade-off note:

- **Rhinoplasty:** I-shaped silicone, L-shaped silicone, open rhinoplasty with cartilage, tip plasty, alar reduction, hump reduction
- **Double eyelid:** suture, incisional, incisional with inner-corner opening, ptosis correction
- **Chin:** filler, implant, sliding genioplasty
- **V-line:** masseter botox, thread lift, V-line surgery
- **Lips:** filler, lip lift
- **Cheeks:** buccal fat removal, cheekbone reduction, fat grafting

Mark any two techniques with **Compare** to see them **side by side**: A on the left of the split, B on the right, in Photo and in 3D, applied on top of your other edits. Use A, Use B or close.

### Consultation summary (`src/studio/report.ts`)

"Save consultation summary" (Looks tab) exports a 1080×1600 PNG in the active language. It contains before/after, matching procedures with price ranges and downtime, the proportions that changed, the naturalness score and a medical disclaimer. Before/after images are rendered fresh at full resolution.

### Welcome, tour and polish

- On desktop (1024 px and wider) the welcome screen is a two-column hero: copy and actions on the left; on the right, the sample face with a scanning sweep and highlight chips (clicking it opens the sample).
- A 4-step first-run tour covers features, planner, analysis/recovery and the consultation summary. It shows once, can be replayed with "?", and Esc closes it.
- On narrow phones, Reset all is icon-only.

### Fix: uploaded photos kept their proportions

Selfie-distance perspective correction is now applied only to camera scans. For uploaded photos the camera is unknown, and the iris-based distance guess over-corrected cropped or telephoto portraits. On the demo photo the middle ÷ lower third ratio went from 0.85 (wrong) to 1.12, against 1.23 measured on the 2D photo. The remaining gap is head tilt and lens perspective. `src/reconstruct/photoProportions.test.ts` guards it.

## CHOM website hand-off

Contract: `docs/face-studio-integration.md` (v1, owned by the website side). Studio side: `src/chom/bridge.ts`.

- **Embedded** (iframe on the website's `/scan`) or **opened by the website** (popup with `window.opener`): the Looks tab shows "Send this look to CHOM". After an explicit consent dialog it posts `{ type: 'chom:look', version: 1, consent: true, procedures, controls, thumbnail, note, lookId }` to the parent/opener, targeting only the configured CHOM origin, then waits for `chom:look:ack` from that origin.
- **Standalone**: "Plan this look on CHOM" opens `<CHOM>/plan?from=studio&procedures=...` with procedure ids only (no face data in the URL).
- Configure the website origin with `VITE_CHOM_WEB_ORIGIN` (default `http://localhost:3000`). The website must list this studio's origin as `NEXT_PUBLIC_FACE_STUDIO_URL`.
- Procedure ids stay studio ids; the website owns the alias table. Twelve procedures now show the web catalog's price ranges (`inCatalog: true`); the six that only have a "closest" page on the website keep "price on consultation".

## Known limitations

- **Face only.** No ears, hair or back of the head. The neck is a simple stand-in, not scanned.
- **Topology resolution.** The shape is 468 landmark vertices fused across views and smoothed in the viewer. There is no photometric or depth-sensor refinement, so fine detail (nostril shape, eyelid creases) comes from the texture. Eyes and mouth are closed surfaces with the photo painted on: now glossy, but not separate eyeballs or teeth.
- **Texture.** Delighting only softens low-frequency lighting, so strong side light still shows. Mixed lighting can leave seams between views.
- **Single photo.** A model from one photo has a generic profile.
- **Synthetic validation only.** Scan, reconstruction and skin detection were validated on synthetic and procedural data in a desktop browser. They have **not yet been tested end to end on real phones and real faces**. Use debug mode to collect logs.
- **Naturalness norms are not clinically calibrated.** The ranges and weights are reasoned from aesthetic literature, not tuned with surgeons.
- **Not a medical prediction.** The edits are plausible visualisations to support a consultation, not a simulation of tissue, healing or a surgical outcome.

## Next steps

Research-backed improvement ideas, with sources and a ranked roadmap, are in [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md).

1. Real-device testing with debug logs. Then tune the scan thresholds and blemish detection, and confirm the transformation-matrix convention.
2. Surgeon review of control ranges, presets, proportion norms and naturalness weights.
3. Denser geometry (photometric refinement or a learned 3DMM / depth network), plus separate eyeballs and teeth.
4. A wider scan covering ears, hairline and neck.
5. Connect `LooksStore` and analytics to Supabase after the security migration and a PDPA review. Link "Procedures for this look" to clinic pages and consultation booking.
6. Full Thai localisation, an accessibility pass, and an Expo wrapper once the web version is validated on phones.

### Full head in 3D (`src/studio/head.ts`)

The 3D view shows a whole head, not just a face mask. Around the scanned face, the app builds:

- a skull shell from average adult proportions: head length ≈ 1.27 × width, a jaw floor, and a neck merged into the same surface
- ears at ear height
- a hair cap with a soft, irregular hairline

Where the face is, the shell sits just behind it, and that offset is spread smoothly into the rest of the head. The face's faded edge therefore blends into skin.

The head follows every edit and stays behind both the original and the edited face, so the before/after split works. Each part is coloured from the scan:

- **Skin:** taken from just inside the face edge.
- **Hair:** taken from the photo above the forehead, or a natural dark brown if there's no photo.
- **Cheek sides:** where the camera barely saw them, they fade into the skin colour.

You can turn the 3D view all the way round (±180°). Clicking the hair or the back of the head doesn't sculpt the face behind it.

### "My hair": hair captured from the scan (`src/scan/hairSegmenter.ts`, `src/studio/hairFit.ts`)

After reconstruction, up to 6 small frames from different angles are kept with their camera mapping. MediaPipe's HairSegmenter (`public/models/hair_segmenter.tflite`, 782 KB, Apache-2.0) marks the hair pixels in each frame, and the 3D hair is fitted to those masks:

- **Hairline:** for head directions facing a camera, the app checks whether the scalp point projects onto hair.
- **Volume:** for directions near a frame's silhouette, the app steps outward from the scalp until it leaves the hair. This works like a visual hull along the head normal.
- **Colour:** the overall colour is a trimmed mean of the hair pixels, with highlights dropped. Each vertex also gets its own colour where a frame saw it.
- **Unseen areas (the back):** filled from the mirrored side, then blended into the short-hair default as confidence drops.

The result is drawn as the **My hair** style, using 10 strand layers over a soft undercoat and a scalp tinted toward the hair colour. It's selected automatically once ready, and the other styles (Short, Bob, Long, Tied back, No hair) stay available.

Segmentation runs in the background after the studio opens. The picker shows "Reading your hair…" meanwhile.

### Clinic-style viewer (modelled on Canfield VECTRA and Crisalix consult screens)

- **Face only / Full head:** the scan itself is the default; the generated head with hair is optional. The hair model only loads for the full head.
- **Display:**
  - **Photo:** the photo-textured face.
  - **Clay:** uniform grey with side lighting, to judge contours without the photo. Shading is smoothed with normals interpolated from the full face.
  - **Change map:** each point is coloured by how far it moved from the scan along the surface normal (blue = reduced, red = added, ±4 mm scale).
- **Standard views:** Front, ¾ right/left, profile right/left and Below (worm's-eye, for the nose).
- **Before ↔ After slider:** blends the shape from the scan to the edit.

Honest limit: clinic scanners such as VECTRA (stereo cameras, ~1 mm triangles) measure geometry far more densely than the 468-point MediaPipe mesh. Measurements here are estimates. Closing that gap would need the iPhone TrueDepth camera, through a native app, or multi-view refinement.
- **Measure (3D overlay):**
  - **Profile:** nasolabial and nasofrontal angles drawn as wedges with values, and Ricketts' E-line with the lower-lip distance. Green means inside the typical range, amber means outside.
  - **Front:** facial thirds with the middle-to-lower ratio, plus inner-eye, nose and mouth widths in mm.

  The overlay is re-projected every frame, so it follows rotation, zoom and edits. Values come from `analysis/metrics.ts` and are estimates.
- **Side by side:** before (left) and after (right) in two half-width views that share one camera, so turning one turns both. It works with Clay, Change map and Measure (measurements on both sides, so changes such as the nasofrontal angle can be read directly). It turns off Split, and Split turns it off.
- **3D report** ("Save 3D report", Looks tab): an A4 PNG, 1240×1754, in the style of a clinic consult sheet. It contains:
  - standard views (front, ¾ right, profile right with angle overlays, base) in Before / After / Change map columns
  - the full measurement table: before → after, change, typical range, and green or amber status
  - naturalness, matching procedures and a disclaimer that marks the estimates

  It's built from `FaceViewer.captureViews()` and `clinicalReport.ts`. The live view state is restored afterwards.

### Detailed nose controls (15, grouped Bridge / Tip / Nostrils)

- **Bridge:** start (radix), height, hump, **lower bridge** (segment above the tip), bony width.
- **Tip:** projection, rotation, size, **width** (domes only), **definition** (sharper or softer), **supratip** (break or fullness), **columella** show.
- **Nostrils:** alar base width, **flare** (rims only), nose length.

Every control is checked by the editing tests:
- it moves its own region and nothing far away
- left/right mirror symmetry
- linearity
- mesh validity, alone and in random extreme combinations
- every slider visibly moves something (≥ 0.6 mm in natural mode)

### Round: phone layout, speed, nose shapes, scan detail, Goode ratio

- **Phone layout:** the face is framed below all toolbar rows (Face/Head, display/views, legend) and above the before/after slider. Chips are compact under 600 px wide.
- **Speed:** the generated head is built only when "Full head" is switched on. Face only no longer pays for building it, or for re-fitting it on every slider drag.
- **Nose shapes** (Nose tab): Natural refine, Soft K-style, High straight bridge, Button tip, Straight profile, Slim nostrils. Each is a one-tap starting point that sets only the nose sliders. Tested: valid, naturalness ≥ 70, visible change, Thai labels.
- **Scan detail meter:** next to the percentage, Basic → Good ("keep turning for more") → Great, based on the angles captured (`scanDetail`, tested).
- **Goode ratio:** nose-tip projection ÷ nose length (ideal ≈ 0.55–0.60). It appears in Analysis, the 3D report table and the profile Measure overlay, and is tested to respond to tip projection.
- **3D report:** when the nose was edited, it shows nose close-ups (zoomed profile with angles, and zoomed from below) instead of the ¾ and base rows. Captures ignore the on-screen toolbar offset so the crops are centred.
- **Eyes:** a gentler clear coat. The profile inset caption is now localised.
- **Balance proportions** (Nose tab, `src/edit/suggest.ts`): a greedy search over 10 nose controls on the engine's natural-mode output. It looks for the smallest change that brings nose width ÷ inner-eye distance, the Goode ratio and the nasofrontal and nasolabial angles into their typical ranges. Tested: it more than halves the out-of-range penalty, stays natural (≥ 70), touches only nose controls, and leaves a balanced nose almost alone.
- **Jaw tab** is grouped into Jaw / Chin.
- **Balance profile** (Jaw / Chin tab): the same search over chin forward and length, lip position and lower-face length. It targets the E-line, facial thirds and the lower-third split. Both Balance buttons change only their own controls, so edits elsewhere (lips, face) are kept, and Undo reverts them. On the test scan it moves the chin forward to bring the lower lip back within the E-line range.

### Depth accuracy: parallax-driven fusion

MediaPipe's per-frame depth is a regression pulled toward an average face, so a nose that projects more than average comes out flatter. `fuseShape` now sets its depth trust from the spread of head angles:

- **Single photo or under ~15° of yaw:** unchanged. The regressed depth is trusted at 0.25, with a prior toward the canonical depth.
- **50° or more (a normal scan):** 0.05, with a weaker prior, so the side views' image positions triangulate the real depth.
- **In between:** a smooth blend.

On a synthetic face whose nose projects 4.5 mm more than average, with the detector's depth fully biased to the average and 0.8 px landmark noise, mean error drops from 0.85 mm to under 0.6 mm and most of the real extra projection is recovered. `src/review/reconstruction.depth.test.ts` guards this.

Real-data check: in dev, `dev:phone` also saves each scan's raw landmarks (`.dev-captures/scan-*.json`, no images), so the fusion can be compared on real scans.

### Profile silhouette fit (`src/reconstruct/silhouette.ts`, `profileRefine.ts`)

After reconstruction, the most turned scan frames (kept as full-resolution face crops,
`model.profileViews`) are segmented with the multi-class selfie segmenter, and the depth of the
midline profile (bridge, tip, columella, lips, chin) is nudged so the 3D outline matches the outline in
the photos. Safeguards, because on real scans a few px of pose error can read as millimetres:

- the model is re-projected with the **same perspective as the photo** (camera distance per view, the
  fusion's own value) and **re-aligned per view** on landmarks away from the profile (eyes, brows,
  forehead, cheekbones), so pose and perspective are not mistaken for shape;
- only outline points near the midline count (at ~55° the far cheek, not the chin, is the outline);
- a correction is applied only where **both sides of the face agree within 1.5 mm** (or a clean
  ≥60° profile saw it), across **at least two neighbouring profile points**, capped at 6 mm.

Synthetic tests recover a 3 mm more projected nose to ~0.7 mm. On the first real scan (old upload,
720 px side views, 51–56° only) the evidence did not agree, so nothing was changed: new scans store
full-resolution crops for a fair test. Turn it off with `?profileFit=0`.

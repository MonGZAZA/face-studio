# Research notes: techniques that would make CHOM Face Studio better

Five research rounds, each comparing published practice with what this code base does today, ending in
concrete, ranked actions. Effort: S = a day or less, M = a few days, L = a week or more.
Evidence labels: **[paper]** peer-reviewed or arXiv, **[vendor]** marketing / product docs (claims,
not measurements), **[ours]** measured in this repo.

---

## Round 1: scan and 3D reconstruction accuracy

### What the field reaches
- Smartphone video reconstruction can reach ~1 mm. Agrawal et al. (WACV 2020) report a median
  accuracy of about 0.95 mm against a structured-light scanner, sub-millimetre over most of the mesh,
  using multi-view consistency plus **landmark, edge and silhouette constraints** in one optimisation,
  and ear-contour landmarks for the side views **[paper]** ([arXiv 2003.08583](https://arxiv.org/pdf/2003.08583)).
- Clinical comparisons: smartphone photogrammetry / video vs a white-light scanner gave 0.22–0.47 mm
  mean bias with ~1.3–1.4 mm spread; a systematic review lists one smartphone system at 0.93 mm
  accuracy / 0.79 mm precision **[paper]** ([asymmetry study](https://www.researchgate.net/publication/389528445_Evaluating_the_Accuracy_of_Smartphone-Based_Photogrammetry_and_Videogrammetry_in_Facial_Asymmetry_Measurement),
  [systematic review](https://www.researchgate.net/publication/381148745_Accuracy_of_Smartphone-Based_Three-Dimensional_Facial_Scanning_System_A_Systematic_Review)).
- Single-image learned methods: MICA (ECCV 2022) is ~1.08 mm median / 1.37 mm mean on the NoW
  metrical benchmark, TokenFace ~0.97 / 1.24 mm **[paper]** ([MICA](https://arxiv.org/pdf/2204.06607),
  [NoW leaderboard](https://now.is.tuebingen.mpg.de/metricalevaluation.html)). A parametric model
  (FLAME) fitted to lightstage data still leaves ~0.79 mm, and is weakest in "perceptually critical"
  regions **[paper]** ([FaceSnap](https://arxiv.org/pdf/2608.31033)).
- Photometric fitting (landmarks + a photometric loss restricted to skin + regularisers) is the common
  open recipe; it is sensitive to hair and glasses, which is why the photometric term is masked to
  skin **[paper/code]** ([photometric_optimization](https://github.com/HavenFeng/photometric_optimization)).

### What we do today [ours]
- Fuse MediaPipe's 468 landmarks from ~12 views (yaw −72°..+72°) with a robust similarity per view,
  adaptive depth trust from parallax (2c3ce85), iris-based metric scale.
- No silhouette or edge constraint; geometry is capped at 468 vertices; MediaPipe's z per view is a
  learned guess. On the real scan the old vs new fusion differed by only 1–2 mm, so the remaining
  error is mostly what the landmarks themselves cannot see (the true profile line of nose and chin).

### Actions (ranked)
1. **Profile silhouette fitting (M, biggest accuracy win for surgery planning).** In the ±50–72° views,
   take the face outline from the multi-class segmenter we now ship (face-skin vs background/hair)
   and pull the fused mesh's projected outline onto it (nose dorsum, tip, columella, lips, chin,
   jaw). This is exactly the constraint Agrawal et al. add, and it fixes the measurements clinics care
   about most (nasofrontal / nasolabial angle, tip projection, chin projection).
2. **Densify before refining (S).** Loop-subdivide the 468-vertex mesh once (~1.8 k vertices), so the
   silhouette and photometric terms have vertices to move between landmarks (smooth nose bridge,
   alar groove, chin curve).
3. **Photometric multi-view refinement on skin only (L).** After fusion, adjust the densified mesh so
   the skin texture agrees across views (masked to face skin, robust to specular spots).
4. **An accuracy harness (S).** Keep a few real scans with a known measurement (ruler in frame, or
   caliper-measured nose width / IPD) in `.dev-captures`, and report the error in mm per release, so
   "more accurate" is measured, not felt.
5. **Optional learned prior (L).** A MICA-style shape prior (ONNX in the browser) as the fusion's prior
   instead of the canonical face; only worth it if items 1–3 plateau.

---

## Round 2: making the 3D face render look real

### What the field does
- **Skin is not plastic because light scatters under it.** The cheap real-time standard is Penner's
  *pre-integrated skin shading*: a lookup texture indexed by N·L and surface curvature replaces the
  diffuse term, giving the soft reddish light falloff at shadow edges (nose sides, jaw) with no blur
  passes. Separable SSS (Jimenez et al.) is the higher-quality screen-space option, under 0.5 ms a
  frame **[paper]** ([Penner, SIGGRAPH 2011](https://www.slideshare.net/slideshow/penner-preintegrated-skin-rendering-siggraph-2011-advances-in-realtime-rendering-course/13966747),
  [Separable SSS](https://graphics.unizar.es/papers/Separable-Subsurface-Scattering.pdf)). A recent
  WebGL / Babylon.js skin renderer drives scattering from a thickness texture plus a scattering
  distance texture **[paper]** ([arXiv 2611.14451](https://arxiv.org/pdf/2611.14451)).
- **Bake the skin colour, not the room light.** Delighting separates albedo from the lighting
  baked into the photos; learned delighting can leave shadow artefacts or bake specular highlights into
  the albedo, so geometry-based models plus inpainting of specular spots remain common
  **[paper]** ([Deep Portrait Delighting](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136760402.pdf),
  [analytical skin model](https://cgi.di.uoa.gr/~graphics/Downloads/papers/conferences/s33.pdf),
  [delighting prior 2026](https://www.alphaxiv.org/abs/2605.05636.md)).
- **Detail normals:** wrinkles in the face normal map, pores from a tiling micro-normal texture
  **[vendor docs]** ([Unreal: creating human skin](https://dev.epicgames.com/documentation/unreal-engine/creating-human-skin-in-unreal-engine)).
- **What makes a CG face read as fake:** eyes first (size / texture mismatch with the face, and
  *enlarged eyes on realistic faces raise eeriness*), then inconsistent realism between parts, and
  atypical proportions are judged more harshly on photoreal faces **[paper]**
  ([PMC4264966](https://pmc.ncbi.nlm.nih.gov/articles/PMC4264966), [eye-tracking, Farid](https://farid.berkeley.edu/downloads/publications/tr18a.pdf),
  [weak uncanny valley](https://cris.maastrichtuniversity.nl/en/publications/virtual-faces-evoke-only-a-weak-uncanny-valley-effect-an-empirica/)).

### What we do today [ours]
- `MeshPhysicalMaterial` with sheen (skin), glossier eye / lip materials, ACES Filmic tone mapping,
  soft studio light rig. Texture delighting (`delight.ts`) divides out *blurred* luma shading by half.
- Eyes are part of the face texture on the flat MediaPipe eye surface (no eyeball, no cornea).

### Actions (ranked)
1. **Geometry-based delighting with the light fit we already wrote (M).** For each scan view, fit the
   room light (`shading.ts`, first-order SH on skin) against the fused mesh normals, divide that
   shading out *before* baking, then blend views. Removes the one-dark-cheek / bright-forehead look
   far better than a blur, and keeps creases (they are not low-frequency in the normals' fit).
2. **Pre-integrated / wrap skin diffuse (S–M).** `onBeforeCompile` on the skin material: wrap lighting
   with a slight red shift at the terminator, scaled by curvature (precompute per vertex from the
   mesh). Biggest single "less plastic" step for little cost.
3. **Tone mapping for faithful skin tone (S).** ACES shifts skin hue and contrast; try
   `THREE.NeutralToneMapping` (Khronos PBR Neutral, designed to keep base colours) and AgX side by
   side on several skin tones; for a clinic, colour fidelity beats filmic drama.
4. **Eyes (M).** Add eyeball spheres behind the lids (sclera + iris from the scan photo, a cornea bump
   with a sharp environment catchlight); keep the lids from the scan. And keep the eye-size edit
   tightly limited: research says enlarged eyes on photoreal faces look eerie.
5. **Detail normal in clay mode (S).** A high-pass of the texture luma as a faint normal map so clay /
   change-map views show creases instead of a smooth mannequin.
6. **Specular from skin regions (S).** A roughness map: T-zone slightly shinier, cheeks rougher, lips
   glossier (we have the feature masks already).

---

## Round 3: hair and the rest of the head

### What the field does
- **Strand-level hair from photos is possible but slow.** HairStep turns a portrait into strand and
  depth maps, then grows 3D strands; Neural Haircut fits strands to a monocular video; Im2Haircut
  works from one photo. Reported times are minutes per head (about 2 / 4 / tens of minutes for 10 k
  strands for NeuralHDHair / DiffLocks / HairStep) **[paper]**
  ([HairStep](https://arxiv.org/pdf/2303.02700), [Neural Haircut](https://arxiv.org/abs/2306.05872),
  [Im2Haircut](https://im2haircut.is.tue.mpg.de/), [timings, arXiv 2608.13679](https://arxiv.org/pdf/2608.13679)).
- **Whole-head completion uses learned priors.** FATE, GAF and GASP build 360° Gaussian-splat heads
  from a phone video or even one image, filling the unseen back of the head from a generative or
  synthetic prior; FHAvatar reconstructs face and hair as separate parts from a few phone images in
  minutes **[paper]** ([FATE](https://arxiv.org/html/2411.15604v2), [GAF](https://arxiv.org/html/2412.10209v2),
  [GASP](https://arxiv.org/html/2412.07739v1), [FHAvatar](https://www.alphaxiv.org/abs/2603.23345.md)).
  All need a GPU server, not a phone browser.
- **Real-time hair shading:** Kajiya-Kay anisotropic highlights along the strand direction, plus
  Marschner's two highlights (a white one shifted toward the tip, a coloured sparkly one modulated
  by noise); opaque and translucent hair drawn in separate passes to avoid sorting. A Marschner-style
  shader costs little more than Kajiya-Kay **[paper]**
  ([Scheuermann, SIGGRAPH 2004](https://history.siggraph.org/wp-content/uploads/2022/12/2004-Talks-Scheuermann_Practical-Real-Time-Hair-Rendering-and-Shading.pdf),
  [polygonal hair, arXiv 2302.06468](https://arxiv.org/pdf/2302.06468)). Games still use hair cards
  with alpha maps **[paper]** ([hair LoD, EGSR 2025](https://sites.cs.ucsb.edu/~lingqi/publications/paper_egsr25_hairlod.pdf)).

### What we do today [ours]
- Procedural head shell conformed behind the face; hairstyles plus layered strand shells; hair
  colour and coverage projected from up to 6 scan photos, with a hair segmenter for the hairline and
  volume. Per-vertex comb (flow) directions already exist (`head.ts`). Face-only is the default view.
- Hair shading is a matte material: no direction-dependent highlight, so hair reads as a painted shell.

### Actions (ranked)
1. **Kajiya-Kay / dual-highlight hair shader (S–M).** We already have per-vertex comb directions:
   use them as strand tangents in an `onBeforeCompile` shader: primary white highlight shifted toward
   the tips, secondary tinted highlight broken up by noise, plus a soft rim. This is the classic step
   that turns "helmet" into "hair".
2. **Alpha-to-coverage on the strand shells (S).** `material.alphaToCoverage = true` with MSAA gives
   soft, order-independent strand edges (no sorting artefacts) on WebGL2.
3. **Silhouette cards (M).** A ring of thin alpha cards along the hair outline (temples, nape, top)
   breaks the perfect shell edge, which is what the eye uses to judge hair.
4. **Keep face-only as the clinical default (decided).** Clinic systems (VECTRA, Crisalix) focus on the
   face; the head is context. Matches the research: inconsistent realism (photoreal face, CG hair) is a
   known uncanny trigger, so less CG hair on screen is safer.
5. **Server-side full head (L, later).** If a back end exists one day, a GASP / FHAvatar-style
   reconstruction from the same scan frames would give a genuine 360° head and hair; out of scope for
   an on-device proof of concept.

---

## Round 4: edits that look like real surgery (plausibility and honesty)

### What the field knows
- **Skin does not follow the skeleton 1:1, and thickness matters.** On 98 rhinoplasty patients,
  the soft-tissue response to bony / cartilage changes was predictable in every nasal zone except the
  nasal spine area, lowest at the nasion, and differed significantly between thick, medium and thin
  skin (and with age, not sex) **[paper]** ([Precision rhinoplasty II, PubMed 3347658](https://pubmed.ncbi.nlm.nih.gov/3347658/)).
- **Ratios can mislead.** The Goode ratio (0.55–0.60) correlates with attractiveness, yet one study
  found relative tip projection rose while absolute projection from the face was inconsistent
  **[paper]** ([Moubayed et al., JAMA FPS](https://doi.org/10.1001/jamafacial.2013.1416),
  [10-7-5 analysis](https://journals.lww.com/prsgo/fulltext/10.1097/gox.0000000000002632~evidence-based-nasal-analysis-for-rhinoplasty-the-10-7-5)).
- **Asian norms differ from Western textbook values.** East Asian subjects average a more acute
  nasolabial angle (~97° vs ~105°) and a more obtuse nasofrontal angle (~139° vs ~134°); Southeast
  Asians have narrower nasolabial angles than Caucasians; Thai-specific data is sparse **[paper]**
  ([Asian vs Western comparison](https://e-aaps.org/journal/view.php?number=646),
  [Asian tip surgery meta-analysis](https://www.sciencedirect.com/science/article/pii/S2352587823000876),
  [AI ideal noses by ethnicity](https://pmc.ncbi.nlm.nih.gov/articles/PMC13101559/)).
- **Simulations vs real results.** VECTRA simulations vs actual outcomes: raters preferred the real
  result 77.5 % of the time and the real tip projected *more* than simulated (rotation matched). In a
  Crisalix study, simulation accuracy correlated with patient satisfaction (ρ = 0.66). With 3D-printed
  guides, final tip position landed within ~0.8 mm of the plan **[paper]**
  ([Persing et al. 2018](https://www.springermedizin.de/three-dimensional-imaging-in-rhinoplasty-a-comparison-of-the-sim/15781524),
  [Yamamichi et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12493035/),
  [guide study](https://link.springer.com/content/pdf/10.1007/s00266-021-02350-z.pdf)).
- **Plausibility priors.** Interactive face editors keep results natural by projecting edits onto a
  PCA model learned from real faces (soft prior or hard per-coefficient bounds) **[paper]**
  ([Zhang & Prakash, Face to Face](https://people.computing.clemson.edu/~ekp/courses/cpsc9500/assets/3dmmrevisited2009.pdf),
  [Gaussian Process Morphable Models](https://arxiv.org/pdf/1603.07254)).

### What we do today [ours]
- Edits move the skin surface directly through local basis rules; a naturalness limiter caps each
  feature; measurements with typical ranges (nasolabial 88–108°, nasofrontal 115–140°, Goode
  0.55–0.60, E-line −4..+1 mm) and "Balance proportions" search inside those ranges.
- One fixed set of ranges for everyone; no notion of skin thickness.

### Actions (ranked)
1. **Population-aware typical ranges (S).** A selector (East / Southeast Asian, Western, …, and sex)
   for the Analysis ranges and the Balance targets; default Southeast Asian for CHOM. Show the source
   of each range in the report. Avoids pushing Thai patients toward Western angles.
2. **Skin-thickness setting (M).** Thin / medium / thick (doctor-set, or from the scan's tip
   sharpness). Thick skin blunts fine tip definition and supratip changes: scale the tip-definition,
   supratip and alar-groove controls down and smooth them more for thick skin. Matches the
   documented thickness-dependent soft-tissue response.
3. **Absolute + relative measures together (S).** Next to Goode, report absolute tip projection
   change in mm from the alar crease, since ratios alone can rise while the nose does not project.
4. **"Simulation ≠ guarantee" calibration note (S).** The report already disclaims; add the
   research-backed specifics (tip projection tends to come out larger than simulated; rotation is
   reliable) so doctors can set expectations.
5. **Plausibility prior (L).** Learn a small PCA shape space from consented scans as they accumulate
   (on-device or anonymised) and add a soft "stay in the space of real faces" term to the limiter.
   Needs data first; note for later.

---

## Round 5: the live mirror, steadier, faster, cleaner

### What the field knows
- **On a screen, lag hides if the overlay is drawn on the same frame it was tracked on.** HoloFace
  notes perceived latency is small when the augmentation is rendered onto the captured image itself,
  and that predicting further ahead *adds* error **[paper]** ([HoloFace](https://arxiv.org/pdf/1802.00278)).
  Prediction (Kalman position/velocity/acceleration per landmark, 20–50 ms ahead) is for see-through
  AR, not camera passthrough **[patent]** ([landmark prediction](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10380802)).
- **Jitter vs lag** is the core trade-off; the One Euro filter is the standard balance; learned
  predictors (N-euro) beat tuned filters **[paper]** ([Shao et al., MobiCom 2023](https://cave.cs.columbia.edu/Statics/publications/pdfs/Shao_Mob23.pdf)).
- **Speed:** MediaPipe's web GPU delegate is opt-in per task; the web demo is noticeably less
  responsive than Android native on the same phone; a third party reports ~9 ms MediaPipe inference on
  an iPhone 16 Pro (WebGPU) **[docs / vendor]** ([Face Landmarker docs](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?hl=fr),
  [issue #398](https://www.github.com/google-ai-edge/mediapipe-samples/issues/398),
  [micro-facemesh](https://cdn.jsdelivr.net/npm/@svenflow/micro-facemesh@0.1.2/README.md)).
- **Video → texture upload is often the real bottleneck on Safari** (70+ ms reports, cross-process
  copies); `requestVideoFrameCallback` tells you a new frame exists but does not make uploads
  zero-copy and is not perfectly reliable in Safari; WebGPU `importExternalTexture` is the zero-copy
  path **[bug reports]** ([WebKit 235043](https://bugs.webkit.org/show_bug.cgi?id=235043),
  [rVFC](https://web.dev/articles/requestvideoframecallback-rvfc.md.txt),
  [WEBGL_dynamic_texture](https://registry.khronos.org/webgl/extensions/proposals/WEBGL_dynamic_texture)).
- **Background-preserving warps:** as-rigid-as-possible (ARAP) shape manipulation runs in real time
  with a two-step closed form (rotation fit, then scale); Laplacian + ARAP hybrids handle ~7 k vertices
  in real time **[paper]** ([Igarashi et al.](https://www-ui.is.s.u-tokyo.ac.jp/~takeo/papers/rigid.pdf),
  [Laplacian/ARAP hybrid](https://ranger.uta.edu/~huang/papers/GMOD10.pdf)). For portraits the
  content-preserving warp keeps straight lines straight (see the earlier live-mirror research:
  Shih et al. 2019; Tang et al. 2021).

### What we do today [ours]
- Detect and draw the same video frame (detect, then upload, synchronously): the right choice per
  HoloFace, so **no prediction is needed**. One Euro smoothing, rigid-point pose, 3D shading, occlusion
  mask (every other frame on a 256 px copy).
- Per frame in JS: projection fit, warp-mesh rebuild including a Delaunay triangulation of the outer
  band, new typed arrays and a fresh index buffer, a 192 px CPU copy for brightness.

### Actions (ranked)
1. **Measure on the phone first (S).** A dev overlay with ms per stage (detect, warp, segment,
   upload, draw) and fps, logged to `/__dev/log`. Every later choice depends on these numbers.
2. **Stop re-triangulating every frame (S).** The band's topology is fixed (rings + border); build the
   triangles once and only update positions; reuse all typed arrays and the index buffer
   (`bufferSubData`). Cuts allocations and GC hitches.
3. **Detect only on new frames (S).** Drive the loop with `requestVideoFrameCallback` where it works,
   falling back to rAF; never run the landmarker twice on one frame.
4. **Background-safe warp (M–L).** Densify the band into a grid and solve a small ARAP / Laplacian
   system each frame (or every 2nd, warm-started), with the person mask from the segmenter marking
   background cells as stiff and long background edges as "keep straight". Fixes bent door frames and
   walls next to a slimmed jaw, the most visible remaining artefact.
5. **Live skin retouch (S–M).** We already have model UVs per face vertex: sample the retouch delta
   texture in the live shader so planned skin edits (blemish removal, tone) show live too, like the
   Photo view.
6. **WebGPU path later (L).** `importExternalTexture` for zero-copy camera frames and MediaPipe's
   WebGPU backend; only if step 1 shows the upload or detection dominating on iPhones.

---

## Roadmap: what to do first

Picked across all five rounds by realism gained per day of work.

| # | Action | Round | Effort | Why first |
|---|---|---|---|---|
| 1 | Profile silhouette fitting (nose / lips / chin outline from side views) | 1 | M | Fixes the measurements surgery depends on. **Built** (needs a fresh scan to validate on real data) |
| 2 | Population-aware ranges (Southeast Asian default) | 4 | S | Stops nudging Thai patients toward Western angles |
| 3 | Geometry-based texture delighting (reuse the SH light fit) | 2 | M | Removes baked one-sided shadows on the 3D face |
| 4 | Pre-integrated / wrap skin shading + neutral tone mapping | 2 | S–M | "Less plastic" for little cost |
| 5 | Live mirror: phone timing overlay, fixed band topology, rVFC | 5 | S | Smoothness on real phones |
| 6 | Kajiya-Kay dual-highlight hair shader + alpha-to-coverage | 3 | S–M | Hair stops reading as a painted shell |
| 7 | Skin-thickness setting for tip edits | 4 | M | Matches documented soft-tissue response |
| 8 | Accuracy harness (scans with known measurements) | 1 | S | Makes "more accurate" measurable |
| 9 | Background-safe live warp (ARAP band) | 5 | M–L | Last visible live artefact on big jaw edits |
| 10 | Eyeballs with cornea catchlight; tight eye-size limit | 2 | M | Eyes drive the uncanny effect most |

Longer term (needs data or a server): learned shape prior (MICA-style or PCA from consented scans),
photometric multi-view refinement, server-side full-head / hair avatars (GASP, FHAvatar).

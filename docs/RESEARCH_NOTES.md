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

## Round 6: showing the edited face mesh as accurately as possible (live, hybrid 3D)

Question: how do current systems put an edited 3D face onto live video, and what is the most accurate honest way to do it in a
browser? Sources are cited inline; "(summary)" marks a number or claim I could only read through a model summary, not the paper text.

### What the field does

1. **Mesh-guided image warp** (our current approach). Google's AR work fits a generic 3D face mesh per frame from a single camera, and
   products warp the image with it ([Google, Real-Time AR Self-Expression](https://research.google/blog/real-time-ar-self-expression-with-machine-learning/)).
   The most careful published version is [Parametric Reshaping of Portraits in Videos](https://ar5iv.labs.arxiv.org/html/2205.02538): a 3DMM is
   fitted in stages (pose per frame, identity once from up to ten frontal frames, expression per frame), the edit is applied to the *identity*
   mesh, and the result drives a 2D MLS grid warp. Their own limits: big deformations distort the surroundings, no hair model, and the pipeline
   is offline (about 0.5 s a frame on a desktop CPU, summary).
2. **Contour stability matters more than interior accuracy.** The same paper maps the contour with a signed-distance field so occluded
   or reshaped contour pixels land on the right silhouette, and uses dense contour terms to stop the chin jittering.
3. **Depth-tested mesh as an occluder.** MediaPipe's own 3D face transform renders the face mesh into the depth buffer so virtual objects
   hide correctly ([Google, MediaPipe 3D Face Transform](https://developers.googleblog.com/mediapipe-3d-face-transform/)).
4. **Neural rendering** ([Deferred Neural Rendering](https://niessnerlab.org/projects/thies2019neural.html), and 2025 Gaussian head avatars such as
   [GTAvatar](https://arxiv.org/pdf/2512.09162) and FastAvatar/FlexAvatar) gives the best realism but needs learned models, training per person or a
   big feed-forward network, and a server or strong GPU. Not a fit for a phone browser today.
5. **Learned 3D face regression** ([DECA, EMOCA, SMIRK](https://arxiv.org/html/2404.04104v2), [RealDenseFace](https://arxiv.org/pdf/2608.09238)) is
   the accuracy frontier for single images. On the metric NoW benchmark DECA reports a median of about 1.1 mm and SIDER 0.66 mm
   ([NoW](https://now.is.tuebingen.mpg.de/metricalevaluation.html)); these are whole-face averages, not nose or chin figures, and the protocols differ
   between papers so they cannot be compared directly.

### What limits accuracy (and what that means for us)

| Fact | Source | Consequence for CHOM |
|---|---|---|
| MediaPipe z is relative (scaled like x, weak-perspective); metric depth needs an assumed camera. Rotation is the reliable part, distance is not. | [MediaPipe blog](https://developers.googleblog.com/mediapipe-3d-face-transform/), [WebEyeTrack](https://arxiv.org/pdf/2508.19544) | Trust the fitted rotation; treat scale and distance as estimates. We already fit rotation from rigid points and estimate distance from the iris. |
| Depth was trained mostly on synthetic data; one study found a fixed canonical depth table beat each image's own z. | [FaceKit](https://arxiv.org/pdf/2610.09288) | Do not use live z for the warp: use the scanned mesh's depth (what we do). |
| Selfie perspective changes the nose and face depth; focal length cannot undo it; camera distance and focal length are ambiguous from one face. | [Selfie rectification](https://arxiv.org/html/2412.19189v2), [camera distance from faces](https://vision.ucsd.edu/sites/default/files/publications/pdfs/Camera%20distance%20from%20face%20images.pdf) | Keep the perspective-sensitivity guard on the profile fit (already built); never claim mm accuracy from one photo. |
| One Euro smoothing removes jitter but also small real motion; confidence-weighted variants help. | [Google face mesh on mobile](https://arxiv.org/pdf/1907.06724), [overview](https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/beauty-filters-gaze-correction-ar-effects-mediapipe) | Already filtering per axis; a confidence-weighted cutoff from our tracking-health score is a cheap next step. |
| SH relighting handles low-frequency light only (no cast shadows). | relighting survey papers ([2104.00484](https://arxiv.org/pdf/2104.00484.pdf), [2311.08843](https://arxiv.org/pdf/2311.08843v1)) | Our SH shading ratio is the right fidelity for a live preview; do not promise shadows. |

### What it means for "3D" in the live mirror (hybrid, chosen with the user)

Keep the person's real pixels (the realism comes from the camera), and use the edited 3D mesh only where 3D genuinely adds accuracy:

1. **Depth-tested drawing.** Give each face vertex its camera-space depth from the edited mesh and enable the depth test, replacing today's
   painter's ordering of triangles. This is the same idea as the MediaPipe occluder buffer. It fixes overlap order on turned heads (nose over cheek).
2. **Scan-texture fill where video would stretch.** Where a warped triangle is much larger than its source (a nose side that the camera never saw, a
   grazing cheek), blend toward the scan texture sampled through the mesh UVs, re-lit with the same SH light. This is the cheap analogue of what the
   rectification paper does with learned inpainting, using data we already own.
3. **Contour first.** Judge success by silhouette stability (the reshaping paper's lesson) before interior detail.
4. **Honest scope.** No hallucinated skin, no cast shadows, fade out near the tracker's yaw limit (~58-60 deg), as now.

How to verify without a device: render the edited model through a virtual camera as ground truth and compare to the mirror's output at several
yaws (docs/virtual-camera.js already renders cameras of chosen resolution and field of view).

### Not found / unverified

- No regional (nose tip, chin) mm errors for any method, and no smartphone-specific benchmark, in what I could retrieve.
- I could not read the numbers inside the MediaPipe face-mesh paper or the UCSD camera-distance paper (the PDFs did not extract), so mesh error
  and distance accuracy are not quoted.
- Nothing I found measures background distortion directly; the person-mask approach in the live warp is our own, validated on a fake webcam only.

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
| 11 | Hybrid 3D mirror: depth-tested mesh + scan-texture fill on stretched triangles | 6 | M | Correct occlusion and revealed sides on turned heads; keeps live pixels |

Longer term (needs data or a server): learned shape prior (MICA-style or PCA from consented scans),
photometric multi-view refinement, server-side full-head / hair avatars (GASP, FHAvatar).

## Loop log (self-paced improvement passes)

1. **Landmark smoothing, lips and jaw (measured on simulated noise; the per-point betas live on inside SimilaritySmoother, see note 21).** One Euro with a single beta (0.05) trailed the lower lip and chin by 7.4 px RMS on a simulated 3 Hz talk (2 cm jaw, 720p, 1 px noise) and 3.9 px on a 1 Hz 4 cm yawn. Per-landmark beta (0.2 for the lips and everything below the mouth corners, 0.05 for the rigid upper face) gives 3.2 px and 2.0 px, with the same rest steadiness on the nose (the shimmer test still passes). Code: `liveBetaPerPoint` in `src/live/oneEuro.ts`, test in `liveStability.test.ts`. Also: the hand/hair check no longer samples the lips (an open mouth read as "covered").
2. **One Euro derivative cutoff (measured, kept at 1 Hz).** With the per-point betas, raising dCutoff from 1 to 2 / 4 Hz cut yawn lag 2.0 -> 1.3 / 1.1 px and talk lag 3.2 -> 3.4 / 1.5 px, but raised rest jitter on nose+chin from 0.41 to 0.47 / 0.52 px (still-face shimmer is the most visible flaw, and the stability test caps it). Not worth it; minCutoff 0.3-0.5 changed neither much. Current tuning stays.

3. **Tracker hold-on thresholds (REVERTED in note 20: no measurable effect).** `minFacePresenceConfidence` and `minTrackingConfidence` were MediaPipe's defaults (0.5). The landmark model's face-presence score dips for a few frames with a wide-open mouth, a big smile or a hand near the face, and below the threshold the tracker drops the face and re-detects (a stall and a jump in the mirror). Both are now 0.35 (`src/scan/detector.ts`). Not measurable without a real camera, so this one is by design and unverified; if the mirror ever keeps a ghost face after someone leaves, raise them back toward 0.5.

4. **Fast-motion warning limits.** The "moving too fast" factor started at 0.9 face-widths/s and hit zero at 2.4, i.e. an ordinary head turn already lowered confidence and faded the edit. The smoothing now keeps up (nose lag ~2-3 px at 200-400 px/s, see `oneEuro.ts`), so the limits are 1.6 / 3.0 (`HEALTH_LIMITS.speed`). Motion blur on a real sensor is the remaining limit; not measurable here.

5. **Brief tracker dropouts.** When the tracker lost the face for a frame or two, the mirror drew the plain camera frame (a flash of the unedited face) and the health smoother saw "no face". It now keeps the last good warp and health for up to 4 camera frames (~130 ms at 30 fps, `HOLD_MISSED_FRAMES` in `LiveMirror.tsx`); a real loss still shows after that, and the filters reset after 5 missed frames as before. Not unit-testable (it lives in the render loop); type-checked only.

6. **Trimmed pose refit.** The live pose fit used plain least squares over the rigid points, but some of them (brow, glabella, cheek) move with expressions. The fit now drops points whose residual exceeds 2.5x the median (and at least 0.4% of the frame width) and fits again (needs 14+ points left; liveWarp.ts). Synthetic brow raise: pitch drift 1.32 deg -> 0.73 deg, nose edit moves 0.03 px either way: a small, safe gain.

7. **Cost check after the trimmed refit.** `computeLiveWarp` (1280x720, full mesh) measured 0.34 ms/frame in Node, up from 0.29 ms: negligible next to the tracker. No change needed.

8. **Slider drag, found by extracting and testing the maths (`src/ui/sliderMath.ts`).** The limit re-anchor added earlier fired whenever the shown value had not changed since the previous pointer event. The thumb is updated by a re-render, so for a frame or two after every move it lags the finger, and this was mistaken for a natural limit: it re-anchored mid-drag and the thumb fell behind the finger (the "slider is hard to use" feel, on touch). It now needs the shown value to stay put for 140 ms before treating it as a limit, then stays pinned to the finger until the value moves again; the unit tests cover a normal drag, a limit then a reversal, and a late re-render.

9. **Research check on the hold-on thresholds.** The MediaPipe docs only confirm the three confidence options default to 0.5 and what each means (presence = is a face in frame, tracking = is the track still valid); nothing published tunes them for open-mouth loss, so the 0.35 choice in item 3 stays a reasoned, unmeasured setting. One useful fact: the docs say the tracker smooths landmarks only when `numFaces` is 1, which is our setting (`MAX_FACES = 1`), so do not raise it.

10. **Whole-project check after passes 1-9.** `tsc` clean, 444 tests pass, `vite build` succeeds (one pre-existing chunking warning about `reconstruct.ts`). The ideas left on the live-tracking list can only be judged on real webcam footage (motion blur, low light, the 0.35 presence threshold, the 4-frame dropout hold), which this session cannot produce; further passes will favour pure, testable logic and UX.

11. **Geometric oracle for the live warp (deep pass).** New liveOracle.test.ts projects the scanned face and the edited face through real pinhole cameras (phone 35 cm / laptop 55 cm / webcam 65 cm, yaw 0/20/40, pitch 15; iris points included so the distance is estimated as with real tracker output) and compares the warp with the true edited projection. Result: warp error 0.3 px rms on average, 0.05-0.4 px for the nose presets, 1.0-1.5 px rms at worst (the V-line preset, `soft-vline`; the first run of this experiment labelled it sharp-jaw by mistake). So the warp *geometry* is accurate across cameras and angles; the remaining realism limits are elsewhere (appearance: texture, shading, the edit being only 1-3 px on screen for natural-limit edits). The worst vertices (172/397 jaw, 58/288 lower cheek) are held back to ~20% in a frontal view by the fold guard: the true projection folds two steep triangles there, so it is deliberate; a smarter fix (move the interior neighbours instead of scaling all three vertices) is a candidate for a later pass. Also measured: the untangle area threshold (0.12 vs 0.005) makes no difference to the outliers, so they are real folds, not an over-cautious threshold.

12. **Whole-image oracle and the fold guard (big pass a).** New test support `src/live/rasterOracle.ts` (a CPU rasteriser) and `liveImageOracle.test.ts`: the edited face with a texture glued to its surface is drawn through a real pinhole camera (phone 35 cm, laptop 55 cm; yaw 0/25, pitch 15) and compared, pixel by pixel, with the unedited frame re-drawn through the warp exactly as the mirror does (band, then face triangles in order, no culling). Baseline: warp mean error 0.2-1.4 grey levels (no warp: 0.5-5), but 0.35-0.41% of pixels more than 40 levels off in the frontal phone views of the V-line and Thai-trend presets. Cause: two steep triangles per side at the jaw/cheek corner are turned inside out by the edit (truth projection too: s0=37 px2 -> s1=-115 px2), and `untangle` answered by shrinking the displacement of all three vertices, which also pulled the silhouette vertex back from 8.7 px to 1.5 px. Fix: inside-out triangles are left alone by `untangle` and dropped from the draw list instead (`cullInverted`, degenerate triangles; their footprint is covered by the neighbours, as the true surface hides them behind the silhouette); triangles that are only compressed (area < 12% of the original but still positive) are still shrunk as before. Result: frontal phone V-line 1.25 -> 0.94 mean error and 0.41% -> 0.12% bad pixels, Thai-trend 1.22 -> 0.93 and 0.35% -> 0.09%; every other case identical (no regressions); cost is one pass over ~900 triangles (computeLiveWarp stays ~0.35 ms/frame). Tests: 450 pass. Not yet explored: the ~1 grey-level residual is partly my rasteriser sampling the source with nearest-neighbour; the GL path is bilinear.

13. **Expression oracle (big pass b).** `src/live/expressions.ts` (mouth open 2 / 4.5 cm, smile, raised brows; test support) plus new cases in `liveImageOracle.test.ts`: the tracker sees the expressive face, the edit rides on top, and the warped frame is scored against the true render of (expression + edit). 80 cases (4 presets x 2 cameras x yaw 0/25 x 5 expressions): warp error 0.2-1.8 grey levels (no warp: 0.4-6.9), at most 0.24% bad pixels. Expressions add at most ~0.5 grey levels over the neutral case (4.5 cm mouth open on the Thai-trend preset, laptop: 1.35 -> 1.82); smile and brows add nothing visible, the pose fit moves 1-2 degrees under brows with the trimmed refit. No defect found, so no production change: the value of this pass is the permanent guard (453 tests pass) and the evidence that expression robustness of the warp itself is fine; if the mirror looks bad with a wide-open mouth on a real camera, the cause is tracking (landmarks, mask), not the warp geometry.

14. **Landmark smoothing through the pipeline (big pass f): head layer + face layer (superseded by note 21; FaceSmoother is gone).** Built a noise model (1 px landmark noise, 1.5 px on the lips and jaw, a slow shared wobble of the whole detection) and swept filters over four scenarios: still face (steadiness; also the image flicker of the warped frame via the rasteriser), 200 px/s pan, 25 deg/s turn, 3 Hz talking. Findings: (a) a single One Euro per point must trade shimmer against lag, and the per-point betas of note 1 fixed talking lag at the price of 35% more shimmer on the lower face; (b) the image-domain scores were nearly flat across filters once the landmark noise was realistic (error floor ~2 grey levels from perspective/edit placement, not from smoothing), so the criterion that separates filters is vertex lag and shimmer, which matter for the *look* (a trailing edit swims, a noisy one flickers); (c) separating the head from the face wins on all axes: the head position is the mean of ~35 rigid landmarks (noise averaged away) so it can use a high beta (no lag), while the remainder (expression, rotation, per-point noise) is low-passed with the per-point betas. New `FaceSmoother` in `oneEuro.ts` (centroid One Euro 0.4 Hz / beta 0.15, local 0.4 Hz / beta 0.03, 0.2 on lips and lower face) replaces the per-point filter in `LiveMirror.tsx`. Against the per-point filter: still shimmer equal (0.57 vs 0.59 px std over nose, chin, cheek and lip), 200 px/s pan lag 3.0 vs 4.6 px (single filter 5.5), talking / yawning lag 3.5 / 2.3 px unchanged (single 7.5 / 4.0). A first attempt with one low local beta (0.05) made talking as bad as the single filter (7.4 px): the per-point local betas are required. Raising the centroid beta to 0.3 gives pan lag 1.5 px but 25% more shimmer; 0.15 is the balance. Cost: two small filter passes per camera frame, negligible. Tests: three new ones in `liveStability.test.ts` (steadiness, pan lag, talking lag against the per-point baseline); the two older shimmer / lag tests now run against the production smoother. 455 tests pass.

15. **Pose fit vs tracker depth (candidate g, measured, no change).** MediaPipe z is relative and weak, so the pose fit could mislead the warp. Simulated: z scaled 0.7 / 1.0 / 1.3 and 1 cm of z noise on top of 1 px x,y noise, yaw 0/20/40/50 (laptop 55 cm, V-line preset, 8 noise draws each). Yaw error reaches 3.5 deg in the worst combination (z scale 0.7 with noise, yaw 50), but the edit placement error is 1.45-1.48 px in EVERY cell (it is the 1 px landmark noise itself, which the smoother removes): a 3 deg pose error moves a 1-3 mm edit by well under 0.05 px. So the facial transformation matrix would not improve anything visible for edits of natural size; skipped. If limits are ever raised so edits reach centimetres, revisit.

16. **Per-frame profile of the live loop (big pass c).** JS stages measured in Node (1280x720, full mesh, shading on, 600 frames each, microseconds per camera frame): FaceSmoother 21, computeLiveWarp 324 (416 with the shading / light fit), 468 luma samples 14, mouth + jitter + speed + face box + edge margin 2.6, coveredFraction 1.4, computeHealth 2.9, skin amounts 0.4: about 0.46 ms in total, 1.4% of a 33 ms frame. So the JS maths is not where frame time goes and optimising it would be invisible; the real costs are the tracker (detect), the segmenter (GPU) and the read-backs, which only a real browser with a camera can time (`?perf=1` shows detect / luma / segment / warp / draw per stage). One change with a plausible win and no visible cost: the 192-px brightness copy (`drawImage` + `getImageData`, a GPU to CPU read-back) is now taken every 3rd camera frame instead of every frame (`lumTick` in `LiveMirror.tsx`); it only feeds the slow light fit (mixed at 0.15 per frame) and the darkness check, so 10 Hz is enough. Unmeasured on a device (no camera here): expect a fraction of a millisecond to ~2 ms per frame on phones.

17. **Shading oracle (big pass d, shading part).** `rasterOracle.ts` gained a lit surface (ambient 0.55 + one Lambert light, normals rotated into the camera frame) and `renderWarpShaded` (the mirror multiplies the warped frame by the per-vertex shade ratio). `liveShadingOracle.test.ts` scores warp vs warp+shade against the lit render of the edited face (4 presets, laptop and phone, yaw 0/25, light fitted from the frame by the real `fitLight`). Result: the shading never hurts and removes about 10-35% of the error left after the warp (balanced profile on a phone 0.32 -> 0.21, Thai-trend laptop 1.16 -> 1.05, fuller lips 0.16 -> 0.12). Calibration: scaling the ratio deviation by 0.5 / 1 / 1.5 / 2 / 3 gives errors 0.258 / 0.214 / 0.208 / 0.249 / 0.374 on one case; the optimum sits at 1.0-1.5 in every case, so the current strength is right (a 1.3x boost would gain 0.005 grey levels, not worth fitting to a synthetic light). Natural edits change the shading by only 1-4% (max |ratio - 1| 0.013-0.039): shading is not the limiting realism factor. NOT covered: the skin smoothing / even-tone shader and the edge feathering run only in the GPU shader (no CPU twin to score); they need a browser render to measure.

18. **Occlusion mask measured with the real segmenter (big pass e).** Hypothesis from the earlier passes: an open mouth or the neck under the jaw could be labelled as an occluder and switch the warp off where the V-line and lip edits live. Test: the real `selfie_multiclass_256x256` model (the one the mirror loads) run in the dev browser on the app's two public demo faces, counting the classes inside the face oval (silhouette loop) by zone. Result (occluder classes are hair 1, body skin 2, others 5; face skin 3 and background 0 never count): demo face 1: jaw band (lowest 20% of the oval) 0.0% occluder, mouth rows 0.0%, forehead 2.5% (a few hair pixels); demo face 2: jaw band 1.3% (350 px of class 2 in a 30 000 px band), mouth rows 0.5%, upper face 45.7% (bangs over the forehead: hair, correctly left unwarped). So the neck does not bleed into the jaw band, the mask protects hair and hands where it should, and `occluderFromCategories` already ignores class 0 and 3, so a dark open mouth labelled background or face skin cannot switch the edit off. NOT tested: an actual open-mouth photo or a hand over the chin (no such image available here, and the user's own scans stay local); both are covered by the class rules above but only a real frame can confirm. No code change. The lip exclusion added to `COVER_SAMPLES` earlier stays as a harmless precaution.

19. **Real FaceLandmarker under low light, blur, noise and distance (pass k).** The real model (the app's own, IMAGE mode) on the public demo face 1 drawn at 90% of a 512 px canvas (face 251 px wide) through canvas filters, error = RMS landmark distance to the clean image. Robust: brightness 0.6 / 0.4 / 0.25 / 0.15 -> 0.5 / 0.5 / 1.1 / 1.5 px, no failure; blur 1.5 / 3 / 5 px -> 1.0 / 2.6 / 3.5 px; noise sigma 8 / 20 / 40 -> 0.7 / 1.3 / 2.3 px; face size down to 0.22x (55 px) fine (0.7 px), 0.13x (37 px) lost. Weak spots: dark AND noisy (0.25 + sigma 20: 4.2 px; 0.15 + sigma 20: 10 px; 0.25 + sigma 40: lost on 4/4 frames), and clipped contrast (0.25 + contrast 2) lost. Preprocessing before detection (4 noise draws each): brightening alone makes it worse (4.2 -> 6.6 px; it amplifies the noise); a 1 px blur is neutral on mild noise (4.2 -> 4.6) but rescues the failures (0.25 + sigma 40: 4/4 lost -> 0/4, 8.3 px; 0.15 + sigma 20: 10.1 -> 7.7 px, 7.1 px with gain x4 added). Change: when the smoothed skin brightness is below 0.13 (hysteresis, off above 0.20) the mirror runs detection on a canvas copy blurred by 1 px (`src/live/lowLight.ts`, wired in `LiveMirror.tsx`; with no face found the room brightness from the 192 px copy decides, so a tracker that lost the face in the dark can get the denoised frame; Safari without canvas filters just gets a plain copy). Caveats: white sRGB noise is a simplification of real sensor noise and the model runs in VIDEO mode (tracking) in the mirror, which is more tolerant than IMAGE mode; not measured on a real dim-room camera. Tests: the switch and its hysteresis (459 pass).

20. **Real landmarker in VIDEO mode, and the presence / tracking thresholds measured (pass l) - note 3 reverted.** A synthetic video of the public demo face (512 px canvas, face ~251 px, noise sigma 8): still, 110 px pan at ~170 px/s, zoom 0.4x-1x, roll +-26 deg, and a skin-coloured block over the mouth and chin for 15 frames, fed to the real `detectForVideo` (a dev-only `devLandmarker()` handle in `detector.ts` gives scripts access). Result: no dropouts in any scenario (90/90 frames found), landmark error vs the known transform 1.6 px still, 2.2 px pan, 1.6 px zoom, 2.2 px roll (0.6-0.9% of the face width); under the fake hand the tracker keeps reporting a face with 11 px mean error (it does not lose the track; it hallucinates, which is what the occlusion mask is for). The thresholds from note 3 made NO difference: identical numbers for presence / tracking 0.5, 0.35 and 0.2, and a negative control with 0.999 and 0.05 gave the identical output too (nose x 243.4 -> 258.5 in all four), so either `setOptions` does not re-apply them in VIDEO mode or they never come into play for this footage. An unmeasurable setting with a possible downside (a ghost face after the person leaves) is not worth keeping: `minFacePresenceConfidence` / `minTrackingConfidence` are back to MediaPipe defaults in `detector.ts`; note 3 is superseded. Not covered: a face that really leaves the frame, and real camera footage.

21. **The whole chain on real landmarks (big pass m): the smoothing was costing more than it saved - replaced.** Method: the REAL FaceLandmarker (VIDEO mode) on a synthetic video of the public demo face (512 px canvas, noise sigma 8, 90 frames per scenario: still, 90 px pan, zoom 0.8-1.0, roll +-23 deg); the mirror pipeline (smoother, then computeLiveWarp with a base mesh built from the clean detection and the Thai-trend edit) is compared, as an image, with the same warp driven by the EXACT landmarks (the known transform applied to the clean detection). Findings: (1) the real tracker is very steady already: raw jitter on a still face is 0.19 px x / 0.10 px y at the nose tip (MediaPipe smooths in VIDEO mode), not the 1 px my synthetic noise model assumed in notes 1, 14 and the stability tests; (2) so smoothing barely helps at rest and costs lag in motion: image error (grey levels) raw / single One Euro / per-point betas / FaceSmoother (note 14): still 0.79 / 0.79 / 0.79 / 0.80, pan 0.99 / 1.71 / 1.39 / 1.26, zoom 0.84 / 1.60 / 1.38 / 1.41, roll 1.28 / - / - / 1.95. The filters I tuned on simulated noise made the picture 27-68% WORSE than no filter at all while the head moves. (3) New `SimilaritySmoother` (oneEuro.ts): the rigid landmarks give a 2D similarity (centroid, scale, in-plane roll) against their first layout; the head similarity is filtered on its own with a high beta, and every landmark is filtered in the head frame (only expressions and out-of-plane turns remain), reusing the per-point betas (0.03 rigid / 0.2 lips and lower face). Settings `LIVE_SIM` (head 1 Hz beta 2, similarity 1 Hz beta 3, local 0.6 Hz): still 0.79 with nose jitter 0.11 px (42% below raw), pan 0.99, zoom 0.88, roll 1.33 - within 5% of raw while still removing 42% of the jitter; versus the FaceSmoother it replaces: pan -22%, zoom -37%, roll -32% error. FaceSmoother and the hierarchical constants are deleted. Lesson recorded: tune filters against the real tracker, not a noise model. Tests: a still face is clearly steadier than raw (<0.6x, simulated 1 px noise), pan lag below 0.75x the per-point filter, talking lag within 10% of it, and a new zoom/roll test (lag under 0.35x of the per-point filter, below 2 px); the old 1 px shimmer test was relaxed to what the new filter does on that harsher noise (0.44 px). 460 tests pass. Not measured: real webcam footage (sensor noise, compression) may be noisier than the synthetic video, in which case a slightly stronger local filter would pay off; the knobs are LIVE_SIM and liveBetaPerPoint.

22. **Health limits against the real tracker (pass n).** Same harness as note 21 (real FaceLandmarker, synthetic video of the public demo face, the whole health chain). Real values: fitError 0.005-0.008 in every scenario (the limits start at 0.045: lots of headroom); landmark jitter 0.05 px still, 0.3-0.4 px while panning at ~0.75 face-widths/s; confidence stays 1.0 through slow pans, zoom (0.6-1.0), a small face (0.45x), and the only things that dropped it were an extreme shake (150 px at 1.2 Hz: speed up to 4.4 face-widths/s, acceleration read as jitter 2.7 px, so "fast" and "shaky" both fire, as intended) and in-plane roll. Roll: the real tracker holds the face at EVERY roll up to 90 degrees (landmark rms 0.8 / 1.3 / 5.1 / 2.6 / 2.1 / 3.6 px at 0 / 20 / 40 / 60 / 75 / 90 deg on a 180 px face, fitError 0.002-0.009, estimated roll within 1 deg), and only flips when the head is upside down (110+ deg: 138-162 px error, estimated roll 41 / 44 / -5 deg, fitError 0.012-0.019, so it cannot be caught by the fit). The limits warned from 25 deg and faded the edit from 40 deg, which put a tilted phone or a head on a pillow into "weak" for no reason (+-40 deg: confidence 0.33-0.85, weak on every frame). Changed: `HEALTH_LIMITS.rollDeg` 25-50 -> 60-85 and `FADE_LIMITS.rollDeg` 40-65 -> 75-100 (`liveHealth.ts`), with a test (full confidence and full edit up to 55 deg, warning by 72 deg, edit gone at 105 deg). Also measured: a DIFFERENT person (demo face 2 landmarks against the face 1 scan) gives fitError only 0.017, below the 0.045 where badFit starts, so the fit cannot tell two faces of similar build apart (a person swap is not detected; tightening the limit to separate them would sit just above the 0.009 seen for the same face, too close to call, so it stays). Pitch and yaw limits are not re-validated: they need real 3D head turns, which a flat photo cannot give. 461 tests pass.

23. **Expressions and out-of-plane turns through the real chain (pass o), plus dropouts (pass p) - no change.** The public demo face was mesh-warped on a canvas (per-triangle affine draws from the detected landmarks, the same trick as the mirror) to fake a jaw drop (1 / 2 / 3.5 cm), a smile, raised brows and a 3D yaw turn (the scanned mesh rotated and projected: 10 / 20 / 30 / 45 deg), and the REAL detector, the pose fit and the health limits were run on each. Results: the tracker follows the jaw drop (measured mouth opening 1.22 / 2.44 cm for 1 / 2 cm faked, on top of 0.2 cm neutral) and saturates at 2.67 cm for a 3.5 cm fake (lip rms error 13 px, 6% of the face: but the fake is a stretched lip texture, not a real open mouth, so this says little about real mouths); the smile reads as widen 1.24 and the brows as 0 cm / 0.99, i.e. no false mouth reading; the rigid fit stays clean (fitError 0.006-0.012 for every expression; pitch drifts 2.5 deg with the biggest jaw drop). Turns: the pipeline yaw reads 8.1 / 14.5 / 22.1 / 33.5 deg for 10 / 20 / 30 / 45 deg (about 75% of the true angle; the fit error grows 0.014 -> 0.023, still far below the 0.045 where badFit starts), landmark rms 3.0-7.1 px. Health confidence stays 1.00 in every case (the mouth limits start at 6.5 cm and the smile limits at 2x width), so none of the limits is contradicted. Dropouts (pass p): across all the real-tracker runs of notes 20-23 the detector missed 1 frame in about 900 (the 0.45x small-face clip), so the 4-frame hold (note 5) rarely fires and is harmless; the trimmed refit (note 6) changes nothing measurable with real landmarks (fitError 0.005-0.008 either way). Caveat that matters: yaw is under-read by ~25% on turned heads, so the "turned" warning (starts at 46 deg) corresponds to a true angle of about 60 deg; the limits were calibrated on rendered heads with the real tracker (README), so they are left as they are. Fake expressions cannot replace a real open-mouth video: a recorded clip would be the next measurement.

24. **Scan flow and first load (pass h).** Measured in the dev browser (warm cache) and from the production build. Build: the first screen needs only `index` 98 kB gzip + `jsx-runtime` 3 kB + CSS 9 kB (about 110 kB); everything else is a lazy chunk (studio 96 kB, three.js 134 kB, detector 47 kB, mirror 16 kB, scan 16 kB, reconstruction worker 65 kB). Models and engine are not in the bundle: tracker engine 14.7 MB (two builds, only one is fetched), face model 3.8 MB, hand / hair segmenter 16.4 MB (loaded only when the mirror opens, with a progress bar and a cap). The service worker precaches only the shell and caches models and hashed assets on first use. Time from tapping "Try with a sample face" to the studio tabs being in the DOM: 329 ms (the demo model is prepared in the background), and the edit path is 3 taps (tab, slider, or a preset card). Finding: the welcome screen started the 14.3 MB engine + 3.8 MB face model download at once, on every connection (the dev run transferred 14.4 MB within 1.5 s of opening the app), plus the studio chunks and the demo build. Change: new `src/prefetch.ts` policy wired into `App.tsx`: with Save-Data nothing is prefetched; on slow-2g / 2g / 3g only the small chunks are, and the 18 MB tracker waits until a scan or photo is started (ScanScreen already calls preloadDetector then); on 4g and when the browser cannot say, nothing changes. Tests: the policy. Not measured: a real cold first visit on a phone (the dev server reuses the browser cache); the largest remaining first-use cost is the 16.4 MB segmenter, which a smaller model (none ships with MediaPipe) or an int8 version would shrink.

25. **Accessibility audit of the studio (pass q).** A DOM script run in the in-app browser on the studio with the sample face (desktop 1024x768 and the 375x812 mobile preset): every one of the 54 interactive controls on desktop has an accessible name, none is below 36 px, no text token is below 4.5:1 contrast (the two controls a naive check flagged are dark text on a rose gradient: false positives, measured ~9:1), no image lacks alt text, the page has lang and a title, no horizontal scroll at 375 px. Gaps found: (1) on touch layouts the language buttons (44x36), the 3D / Photo radios (60x36, 81x36) and the sheet grip (375x22) were under the 44 px platform guidance (they pass WCAG 2.2 AA, minimum 24 px); (2) the studio screen had no landmark (no main, no nav, no h1; the welcome and processing screens already use main). Changes: `@media (pointer: coarse)` raises the radios and language buttons to 44 px and gives the grip an invisible 44 px hit area (`styles.css`, re-measured: only the grip element itself, 26 px, is below 40, its hit area is 44); the studio root is now `role="main"` with an `aria-label` (translated: Face studio). Not covered: keyboard focus order and the reduced-motion paths beyond what earlier rounds tested, the scan screen live view (no main landmark while the camera runs) and screen-reader runs; the contrast check reads solid backgrounds only (gradients are checked by hand). 463 tests pass.

26. **The hand / hair segmenter on a crop of the face (pass r) - real model, real tracker.** Measured in the dev browser with the real `selfie_multiclass_256x256` model through the real `OcclusionTracker`, on the public demo face 2 (bangs over the forehead: a real occluder, 45% of the upper face) placed in a 1280x720 frame at three sizes; ground truth = the same model on the full 1024 px photo; score = IoU of the occluder mask inside the face outline. Load: 0.9-1.3 s with the file cached (GPU), ~28-30 ms a pass whatever the input size or crop (the model resamples to 256x256 internally). Finding: the mirror squeezed the whole frame into 256x144 cells, so a face 18% of the frame height got only ~26 cells of mask: occluder IoU 0.918 / 0.890 / 0.669 for a face 55 / 30 / 18% of the frame height (person-mask IoU 0.97 / 0.96 / 0.89). Change (`occlusion.ts`, `LiveMirror.tsx`): once a face is tracked the segmenter is fed a square crop 2.2x the face box (`cropAround`; wide enough to cover the warp ring band) and the result is laid back on a 512-cell-wide frame grid (`cropToFrameGrid`; outside the crop counts as face skin: no occluder, the background is not frozen where the warp does not reach); with no face yet the old whole-frame path runs. Result in the production path: 0.940 / 0.936 / 0.903 (face 55 / 30 / 18%), i.e. +0.022, +0.046, +0.234; cost: the JS grid work is 1.4 ms a pass (0.36 ms before), measured update 66 / 56 / 58 ms against 65 / 49 / 46 ms (the browser was throttled, so absolute numbers are inflated; segmentation runs every ~4-6 frames and `segmentInterval` adapts to the measured cost). The mask reaches the shader as a larger texture (R8, 512x288). Tests: crop geometry, the crop-to-frame mapping, outside-of-crop rule, a crop that sticks out of the frame (466 pass). Not measured: a real hand in front of the face. Aside found while measuring: `Image.decode()` hangs in the hidden browser pane (use `onload` in measurement scripts).

27. **The shader's unsharp mask against the truth (pass j, sharpening part) - kept at 0.55.** A CPU twin of the mirror shader's resample (bilinear) + unsharp (0.55 x (c - 4-neighbour blur) x smoothstep(0.3, 2.5, shift) x face weight) was run on the phone-sized oracle with analytic textures of 4 to 90 px period (V-line and Thai-trend presets), scoring the mean error against the true edited render and the retained fine detail (mean absolute Laplacian, output / truth). Findings: resampling by sub-pixel shifts really does soften fine detail (k = 0: 89-97% of the truth's detail left at 4-13 px periods, 99%+ above 36 px); the unsharp mask restores it (k = 0.55: 94-98%, k = 0.9: 98-100%, k = 1.4: over-sharp, 101-103%) but pays for it in pixel error: +4% at 0.55 and +11% at 0.9 on the finest texture (the mask amplifies the sampling phase error too), nothing measurable on texture coarser than 36 px. The current 0.55 sits at the knee: detail back within 2-6% of the truth for under 4% more error, so it stays. Not covered: the skin Smooth / Even-tone sliders (they intentionally remove texture, so there is no truth to score them against) and the real photographic noise that the mask also amplifies. `rasterOracle.renderModel` now takes an optional texture function so other textures can be scored.

28. **Background bending scored as an image (pass t) - the first user complaint now has a number.** `rasterOracle` gained `renderWarpWithBackgroundFreeze` (a CPU twin of the shader rule: on the band triangles, where the warp maps background onto background, the untouched frame is shown) and `dilateMask`; `liveBackgroundOracle.test.ts` puts a 64 px tile / door-frame grid behind the face (the truth leaves it alone) and scores the background pixels the warp touches. Results (grey-level error against the true, unmoved background, plain warp -> with the person-mask rule; phone 35 cm / laptop 55 cm): V-line 170 -> 8.7 / 3.6, Thai-trend 170 -> 7.3 / 5.4, balanced profile 170 -> 28 / 8.8 (2145 / 280 touched pixels); the face area is identical with and without the rule (1.05 -> 1.05). So the grid lines that the plain warp displaced by whole line widths are restored to within a few grey levels; the remaining error is the strip between the face outline and the grown person mask, where bending cannot be avoided without a sharper mask (the segmenter crop of note 26 helps there). The test asserts: the plain warp bends (> 100), the rule restores (< 40 and < 25% of the plain error), the face is untouched (< 0.01). Not covered: the occluder mix (hand over chin) needs a hand mask and a lit truth; and the person mask here is the exact face render, whereas the real one comes from the segmenter (IoU 0.90-0.99 around the face, notes 18 and 26), so real strips will be a little wider. 468 tests pass.

29. **Keyboard and focus audit of the studio (pass s).** In the dev browser on the studio with the sample face: 48 interactive elements, 40 in the tab order, no positive tabindex (no forced order), and EVERY control shows a visible focus indicator (each was focused with `focus-visible` and its outline / box-shadow / background / border compared against the unfocused state: zero without a change). The DOM tab order runs top bar, stage controls, then the edit sheet; the sheet's own scroll area holds the later tab stops (some at negative y until focus scrolls them in). Escape closes the Quick tour and focus stays on the "?" button. Gap found: opening the tour (a non-modal, labelled dialog) left keyboard focus on the page behind it (focus inside the dialog: false), so a keyboard user had to Tab through the whole screen to reach Next or Skip. Fix (`Tour.tsx`): focus moves to the primary button when the tour opens and returns to the element that had it when the tour closes. Re-verified: opened from the "?" button -> focus on Next, inside the dialog; Escape -> dialog gone, focus back on "Quick tour". The share button opens no dialog in the browser (it saves or shares directly). Not covered: arrow-key behaviour on the tab strip (all tabs are tab stops, a looser pattern than roving tabindex, acceptable) and the slider keyboard maths beyond the unit-tested drag code. Also: clicking the language switch persists the language in this browser profile; the audit put it back to English. 468 tests pass.

30. **The guided scan flow (pass x).** Replayed the unit-tested CaptureController with a simulated cooperative user (turns at a steady speed, holds otherwise) on four cameras (phone front, laptop 720p, 480p webcam, tablet portrait) at 12 / 25 / 45 degrees per second of head turn. All 12 runs complete: 20.4 s at 12 deg/s, 11-11.5 s at 25 deg/s, 7-8 s at 45 deg/s (120-341 frames); the prompt sequence is the same every time, hold, turn left, further left, turn right, further right, face the camera, chin up, chin down, done (9 prompts, 10 for the laptop / webcam / tablet at 25 deg/s where "hold still" shows once more before done), and no prompt flips back and forth. No code change; new permanent tests (`captureController.test.ts`) assert for each camera and speed: the scan completes, takes under 25 s, has at most 12 prompt changes and no prompt appears more than twice. A flat photo cannot exercise the real detector on a turning head, so this stays at the controller level (480 tests pass).

31. **The occlusion mix with a hand over the chin, as an image (pass w).** `rasterOracle` gained `renderWarpWithOccluder` (CPU twin of the shader's mix: where the occluder mask covers the destination pixel, the untouched frame replaces the warped colour) plus `erodeMask`; `liveOccluderOracle.test.ts` lays an elliptical hand with its own texture over the lower face of the V-line and Thai-trend presets (phone frame, hand covering chin, or mouth and one cheek), identical in the source frame and the truth. Results (mean grey-level error against the truth): inside the hand, plain warp 4.3-4.6 (chin) / 6.4-7.0 (mouth side); exact mask 1.0-1.2 / 3.8-4.2; mask 3 px too tight 2.1-2.3 / 4.1-4.6 (still half the plain error); a mask 3 px too wide costs a thin strip of face beside the hand (ring error +1.3-1.7 grey levels, 3.45 -> 5.19 on Thai-trend); the rest of the face is identical with and without the rule. Tried and rejected: also testing the mask at the SOURCE point (so hand pixels cannot be dragged onto the face): it only trims the ring error 15-19% (5.20 -> 4.22, 3.45 -> 2.95, and nothing at all with an imperfect mask) for an extra texture read per pixel; the ring beside the hand keeps 2-5 grey levels because the face texture that belongs there was hidden behind the hand and is not in the frame. The occlusion rule therefore stays as it is. Not covered: the real segmenter's hand shapes (fingers, motion blur), only an ellipse. 482 tests pass.

32. **Consolidated review of the session's diff (pass z) - and a real defect in the smoother it led to.** Read the changed files for dead code, stale comments and untested behaviour. Comments fixed: `LIVE_EURO` (kept as the baseline the tests compare against, no longer the mirror's setting), the `SimilaritySmoother` header, the README stability paragraph (it described the 1 px noise tuning), notes 1, 3 and 14 (marked superseded or reverted). Dead / debug-only: `devLandmarker()` (dev browser scripts only), the opt-in hybrid 3D code (documented, off by default), test-only helpers; kept. Duplicate: the iris-landmark builder is repeated in five oracle tests (accepted: test code, each pinned to its own camera). Defect found while testing the smoother on OUT-OF-PLANE motion (a synthetic 3D head: the scanned mesh turned +-40 deg at 0.4 Hz, nodded +-20 deg at 0.5 Hz, 0.25 px landmark noise): note 21 had only tried in-plane motion, and the similarity cannot take a turn out, so the head-frame filter (rigid beta 0.03, local 0.6 Hz) lagged 2.1 px behind the turn and 1.4 px behind a nod (raw landmarks 0.35 px; the old per-point filters 2.4-2.6 px). Sweep of the local filter: rigid / mobile beta 0.2 / 0.2 -> 1.0 px; 0.2 / 0.4 at 1.5 Hz -> 0.8; 0.5 / 0.5 at 1.5 Hz -> 0.61 (turn), 0.50 (nod), still-face jitter 0.18 px against 0.35 px raw. Adopted 0.5 / 0.5 at 1.5 Hz (`LOCAL_BETA_RIGID`, `LIVE_BETA_MOBILE`, `LIVE_SIM.local.minCutoff`; `liveBetaPerPoint` now takes the betas as parameters so tests can rebuild the old baseline). Real-tracker regression table (note 21 harness, image error vs the exact-landmark warp; raw / production now): still 0.794 / 0.795 (nose jitter 0.190 / 0.154 px), pan 0.994 / 1.000, zoom 0.836 / 0.869, roll 1.278 / 1.315: within 4% of the raw landmarks everywhere, jitter reduction 19% (it was 42% with the slower settings, which paid for it with 2 px of lag on head turns; with edits of 1-3 px on screen, lag is the larger sin). Tests: the 1 px shimmer bounds were relaxed to what the new filter does on that harsher noise (0.66 px), the baselines in the comparison tests are now the previous per-point design spelled out, and a new test pins the out-of-plane behaviour (turn < 0.9 px, nod < 0.75 px, still < 0.25 px). 483 tests pass.

33. **Health limits against natural 3D head motions (pass aa).** Following the lesson of note 32 (a setting tuned on one kind of motion must be tried on the others): a synthetic 3D head (the scanned mesh turned, nodded and tilted, 0.25 px landmark noise) through `JitterTracker`, `SpeedTracker` and `computeHealth`. Measured: jitter 0.24 px still, 0.25 slow look, 0.28 normal turn (+-40 deg at 0.4 Hz), 0.57 quick turn (0.8 Hz), 1.04 shaking the head "no" (+-25 deg at 1.5 Hz, the acceleration of the motion is read as shakiness), 0.62 nodding "yes", 0.26 tilt; speed up to 0.8 / 1.5 / 1.6 face-widths per second for the turn / quick turn / head shake, against the "fast" warning that now starts at 1.6 (note 4). Result: the minimum confidence is 1.00 in every case, no factor drops below 0.9, so the warnings only fire on real trouble. No code change; `liveHeadMotionHealth.test.ts` pins it (full confidence, > 0.95, for six motions). 489 tests pass.

34. **The similarity smoother's reference layout (pass bb) - robust, no change.** `SimilaritySmoother` takes the rigid landmarks' first-seen layout as the reference for scale and roll, which could have gone wrong if the first frame were a turned or expressive face, after a reset, or if a different person stepped in. Synthetic landmark runs (a 3D head turned +-30 deg at 0.3 Hz, 0.25 px noise, rms px against the truth after 2 s): first frame at yaw 0 / 25 / 40 / -40 deg -> 0.43 / 0.42 / 0.42 / 0.45; the face lost and found again (reset) mid-run 0.45; a different person (mesh 8% wider, nose 15% longer) stepping in with no reset 0.45, with a reset 0.46. The local filter works in the head frame, so a layout that differs from the reference only shifts the (smoothed) local coordinates; the choice of reference frame does not matter and no re-anchoring is needed. Pinned by `similaritySmootherRobustness.test.ts` (491 tests pass).

35. **Easing in time, not in camera frames (pass cc).** The mirror eased the edit strength (0.4 per frame down, 0.15 up) and the tracking-health smoother (0.6 / 0.08) once per CAMERA frame, so the same fade took twice as long on a 15 fps webcam as on a 30 fps phone camera: fading the edit out to 10% took 5 frames (167 ms at 30 fps, 333 ms at 15 fps) and bringing it back to 90% took ~15 frames (500 ms at 30 fps, 1 s at 15 fps). New `easeFactor(perFrame, dtMs)` in `liveHealth.ts` (= 1 - (1 - a)^(dt / 33.3 ms), identical at 30 fps and clamped to 1..250 ms) is used for both, with `dtMs` the real camera frame period measured in `LiveMirror.tsx`. After: the same fades take the same time at 15 / 30 / 60 fps (within one frame of rounding), and the 30 fps behaviour is unchanged. Tests: factor consistency (two 16.7 ms steps = one 33.3 ms step), equal fade times across frame rates, silly time steps (0, negative, NaN, 5 s), and the health smoother falling as fast on a slow camera as on a fast one (`liveHealth.test.ts`). Other per-frame constants left alone: the 0.1 EMA of the frame period (a rate estimate) and the 0.07 jitter EMA (a statistic, not an animation). 494 tests pass.

36. **Frame-rate independence of the guided scan (pass dd).** `captureController.ts` has no frame-count gates (it works on the observation timestamps), and the replay confirms it: a simulated cooperative user turning at 12 / 25 / 45 deg/s completes in the same time at 5, 8, 15, 30 and 60 fps (25 deg/s: 11.6 / 11.6 / 11.3 / 10.8 / 10.7 s, 45 deg/s: 7.8 / 7.4 / 7.0 / 7.1 / 6.9 s, 12 deg/s: 20.2-21.0 s), with the same nine prompts and 13/13 bins every time; new tests pin this (`captureController.test.ts`, within 25% of the 30 fps time, at most 12 prompt changes). Below that the simulation shows limits: at 3 fps a user who turns at 12 / 25 deg/s still completes (22.3 s, 13/13 bins; 13.3 s), but at 3 fps and 45 deg/s (15 degrees of head movement per detection) the prompts alternate between "further left" and "back right" and the scan times out with 9/13 bins (and 2 fps at 25 deg/s: 5/13). Tried: requiring at least two detections of agreement before a prompt changes on a slow tracker (agreement = max(200 ms, 1.8 x the smoothed detection period), capped at 700 ms): it did not remove the oscillation at 3 fps / 45 deg/s and made realistic 3 fps cases worse (3 fps / 12 deg/s: 12/13 bins instead of 13/13, 3 fps / 25 deg/s: 15.3 s instead of 13.3 s), and at 5 fps it slowed the 45 deg/s scan by 36%; reverted. The simulated user at 3 fps and 45 deg/s overshoots by a whole frame of movement per detection, which a person who can see the prompt does not do; the partial result after the timeout is still usable. No code change. 497 tests pass.

37. **Studio 3D viewer: GPU and heap leak check over five open/close cycles (pass ee / y) - no leak.** In the dev browser the WebGL create / delete calls were counted while the sample studio was opened and left five times. After each session the viewer's programs, vertex arrays and renderbuffers are all deleted (0 live), but 8 textures, 2 buffers and 6 framebuffers per session are not deleted explicitly (live counts after leaving: textures 8 / 16 / 24 / 32 / 40, buffers 2 / 4 / 6 / 8 / 10, framebuffers 6 / 12 / 18 / 24 / 30). They are not a leak: `FaceViewer.dispose()` ends with `renderer.forceContextLoss()`, so the browser frees every object of the old context with it (the counters see only explicit deletes); a context that is lost cannot hold GPU memory. The JS heap shows no trend (54 MB at the welcome screen, 94 / 129 / 109 / 148 / 113 MB with the studio open, 75 MB at the end: garbage-collector noise, not growth), and no canvas stays in the DOM after leaving. Not covered: the mirror's own context (it keeps one WebGL context per canvas on purpose, see the `webglcontextlost` handling) and a forced-GC heap measurement (not available in this browser). No code change.

38. **The live mirror's WebGL resources over five open / close cycles (pass ff) - no leak.** WebGL create / delete calls were counted in the dev browser while the mirror was opened and closed five times on the sample studio with a virtual camera (the demo face with a little changing noise through a `getUserMedia` override). Identical every cycle: with the mirror running textures 1109, buffers 27, programs 127, vertex arrays 8, framebuffers 56; after closing 1105 / 16 / 126 / 7 / 56 (the mirror's own 4 textures, 11 buffers and 1 vertex array are all deleted; the camera tracks stop: live streams 1 -> 0). Nothing grows from cycle to cycle. The ~1100 textures and ~126 programs that stay after closing belong to MediaPipe's own GPU graphs (the face landmarker and the segmenter), which are kept loaded on purpose so reopening the mirror does not repeat the 1-1.3 s start-up and the 16 MB model parse; closing them would give the GPU memory back at the price of that start-up on every open (not changed; a memory-pressure hook such as `visibilitychange` to hidden could do it if a device ever needs it). No code change.

39. **Cold-start cost of the live mirror (pass v).** In the dev browser with the virtual camera (the demo face, a 150 ms simulated webcam open): time from tapping "See it live" to the overlay going away and the first live frame: 1872 ms for the first open of the page (cold: tracker already loaded from the welcome preload, hand-and-hair model fetched and its GPU graph built now), 418 ms and 338 ms for the second and third opens (everything resident). The models were already in the local cache here, so the cold figure contains the 16 MB model parse and graph compile (~1.3 s) but not a network download, which on a real connection is the larger part (16 MB at 10 Mbit/s is about 13 s, behind the mirror's loading screen with its progress bar and the cap `MASK_WAIT_MS`). Change: `prefetchSegmenterModel()` (`occlusion.ts`) fetches the model file during idle time once the studio is open (`StudioScreen.tsx`), download only, no GPU work, so the first "See it live" finds it in the HTTP / service-worker cache; skipped under the Save-Data / slow-network policy of note 24. Verified in the browser: a single request for `selfie_multiclass_256x256.tflite` (15 988 kB) starts a few seconds after the studio opens and the mirror's own fetch later hits the cache. Not changed: the ~1.3 s graph compile on first open (it needs the GPU; building it earlier would hold GPU memory for users who never open the mirror); not measured: a real cold network. 497 tests pass.

40. **End-to-end smoke test of the whole site (pass ii).** In the dev browser with the virtual camera, as a user would use it, with `error` / `unhandledrejection` / `console.error` / `console.warn` and every `fetch` watched: welcome, "Try with a sample face" (studio in 5 s), skipping the tour, all nine tabs (Skin, Face, Eyes, Brows, Nose, Lips, Jaw, Analysis, Looks), six keyboard presses on a Nose slider (value read back: "Slightly stronger, +0.8 mm"), hold-to-compare, applying a look card (naturalness meter reads "99 out of 100, natural limits on"), saving the look (17.9 kB in `localStorage`), undo, the 3D and Photo views, "See it live" with the camera (open 9 s, close with Escape), back to start. Result: zero page errors, zero unhandled rejections, zero failed requests (none above 400 and no network errors). The only console output was MediaPipe's own native log while the mirror ran (XNNPACK delegate INFO, "OpenGL error checking is disabled", "Maximum number of pooled buffers reached"): informational, not from the app. A first run of the script reported "tab not found" for eight tabs: that was the script (it matched the aria-label and the text joined, so "Skin Skin" never matched an anchored name), not the app; the corrected run is clean. No code change.

41. **The studio photo renderer scored against the same truth (pass i) - as good as the live warp or better, no change.** `src/photo/renderer.ts` has its own implementation (its own displacement, ring propagation and a triangle rasteriser with bilinear sampling and painter order; it does not use `computeLiveWarp`, `untangle` or `cullInverted`). Fed a synthetic `FaceModel` (the oracle render as the frontal photo, landmarks with iris points) it was compared with the true edited render for four presets, two cameras and a frontal or 15 degree-turned photo: mean error 0.26-0.74 grey levels (the live warp on the same cases: 0.14-1.57; no edit: 0.34-5.2) and at most 0.11% of pixels more than 40 levels off (live warp up to 0.15%). So the jaw-corner fold that the live warp needed `cullInverted` for (note 12) does not hurt the photo view: its rasteriser draws bilinear and the band / face painter order hides the mirrored triangles. `photoOracle.test.ts` pins it (error < 1.0, bad pixels < 0.2%, under a quarter of the no-edit error; 501 tests pass). Not covered: the skin retouch delta (texture edits) and a photo that is not near-frontal (the studio assumes a frontal photo).


## 42. Source hygiene: a double-encoding bug found by the Thai coverage check, and a test so it cannot return

**Finding.** `src/live/LiveMirror.tsx` had been through Windows PowerShell 5.1 `Get-Content` / `Set-Content` early in a working session (UTF-8 read as Windows-1252, written back as UTF-8). Every "…", "·" and Thai character in that one file became "â€¦", "Â·", "à¸…": the mirror's loading and recovery texts were garbled and their Thai lookups could never match. tsc, the tests and the build all passed, so only the Thai coverage script (every `tr('...')` literal must occur in `i18n.ts`) exposed it. 7 lines repaired byte-exactly (decode each line's Windows-1252 code points back to bytes, re-read as UTF-8, skip lines that do not round-trip); no other file was affected.

**Result.** Thai coverage: 129 source files scanned, 0 `tr()` literals without an entry. New permanent test `src/sourceHygiene.test.ts` (a) fails on any mojibake pattern in `src/**/*.ts(x)|css` and (b) fails on any `tr('...')` literal missing from `i18n.ts`. Negative control: run against the broken backup of LiveMirror.tsx, both checks fail; on the repaired file both pass. Totals: 67 test files, 503 tests, tsc clean, build OK.

**Lesson.** Never edit sources with PowerShell 5.1 `Get-Content` / `Set-Content` (use the Edit tool or a Node script that reads and writes UTF-8 explicitly), and keep checks that look at the text itself, since type checks and behaviour tests cannot see a garbled string.


## 43. Docs pass: README now opens the live-mirror story with its current state

Added "Live mirror: current state (read this first)" to README.md (pipeline, SimilaritySmoother / LIVE_SIM, time-based easing, segmenter face crop + 512 grid + model prefetch policy, low-light denoise, health limits, the oracle test files and what each scores, how to run real-model measurements, what is still unverified). The older round sections stay as history. Test count at the time: 67 files, 503 tests. No code changed; hygiene test still passes.


## 44. Resident GPU graphs after the mirror closes (pass hh): the segmenter is freed when the tab sits hidden

**Measured** (WebGL create/delete counters, dev browser, public demo setup): the hand-and-hair segmenter alone holds 437 textures, 66 shader programs, 6 buffers, 4 framebuffers and about 19 MB of JS heap (57 -> 111 MB with the landmarker, 111 -> 130 MB with the segmenter); `dispose()` gives back all but 1 texture / 4 programs. Reloading it costs 0.38 s with the model cached (note 38 / 39), 1.09 s measured again after the release in the dev server. The landmarker is needed by scan, photo and mirror and costs 1-1.3 s to start, so it stays resident (not changed).

**Change.** `occlusion.ts`: `getOcclusion()` installs one `visibilitychange` hook; after `HIDDEN_RELEASE_MS` (30 s) hidden, with no mirror open, the shared segmenter is disposed (it reloads on the next mirror open, and the mirror already goes live without the mask while it loads). `holdOcclusion()` (called by `LiveMirror` for as long as it is open, released on close, double release safe) means an open mirror is never stripped. Verified for real: after faking `hidden` for 37 s the counters went 437 / 66 -> 1 / 4, and a later open reloaded it (438 / 70). `occlusionRelease.test.ts` pins the timing (frees at 30 s, not when the tab returns in time, never under an open mirror). 68 files, 506 tests, tsc clean, build OK.

**Why it is worth it:** costs nothing while the tab is used (the timer only runs when hidden) and gives back ~440 GPU textures and ~19 MB on a phone that has the tab in the background, where the OS decides which tab to kill. Not measured: actual kill rates on real phones.


## 45. The video size changing mid-session (phone turned sideways, camera switch) (pass 46)

**Question.** LiveMirror had no handling of `video.videoWidth/Height` changing: landmarks are normalised, the smoother's state and rigid reference are in the old layout, and the hand / person mask grid has the old shape.

**Measured** (`liveResize.test.ts`, face with 0.25 px noise, 1280x720 -> 720x1280, the face landing 350 px to the left, 120 px lower and 30% bigger): the smoother is 0.58 px from the truth on the first frame in the new layout and 0.23 px rms over the next 15 frames with no reset, 0.34 / 0.21 with one. The high-speed one-euro cutoff and the similarity split absorb the jump in a frame, so a reset gives no clear win and was not added (note 36).

**What did go stale:** the mask grid (e.g. 512x288 in a 720x1280 frame) stays in use until the next segmenter pass, which is up to several frames: a hand mask or background freeze in the wrong place. `maskFitsFrame` (occlusion.ts) now drops a mask or person grid whose aspect no longer matches the frame (5% tolerance) at the top of `update`; the next pass rebuilds it. Buffers were already re-allocated by length, so no memory issue. Pinned by tests; 69 files, 508 tests, tsc clean, build OK. Not verified on a real phone rotation.


## 46. The camera ending or freezing under an open mirror (pass 47)

**Gap found by reading the loop.** Nothing listened for the camera track ending (permission revoked, device unplugged, iOS / Android reclaiming the camera while the app was in the background) or for the video freezing: the loop kept redrawing the last frame and the last warp, so a frozen picture stayed on screen looking live, with "Tracking good" on top.

**Change.** `cameraWatch.ts` (pure, tested): `frameStalled` (no new camera frame for 4 s while the page is visible; a hidden tab never counts) and `cameraLostAction` (reopen the camera if the last automatic restart was more than 15 s ago, otherwise the error card). `LiveMirror` listens for the video track's `ended`, runs the stall check each loop, and on becoming visible again re-checks the track (and calls `video.play()` if the browser paused it). A lost camera restarts the whole mirror session once (`setAttempt`), a second loss within 15 s shows "Camera unavailable ... Try again" and stops the tracks.

**Verified for real** (dev browser, virtual camera, demo face): killing the track (stop + `ended`) on a live mirror re-called `getUserMedia` (2 -> 3) and the mirror was live again ("Tracking good") within 2.5 s; killing it again at once showed the "Camera unavailable" card with Try again and no further restart. 70 files, 510 tests, tsc clean, build OK. Not verified: real permission revocation or a real phone backgrounding. Small known cosmetic: the health pill still shows behind the error card.


## 47. WebGL context loss restart was broken, and the pill showed behind the error card (pass 48)

**Context loss.** The mirror already restarted itself on `webglcontextlost` (`setAttempt`), but the restart reused the same `<canvas>`, which still holds the lost context until the browser restores it, so `makeGl` returned null and the user landed on "Camera unavailable" (measured: `WEBGL_lose_context.loseContext()` on a live mirror in the dev browser -> `getUserMedia` called again, then the error card). The canvas now has `key={attempt}`: every restart gets a fresh canvas and a fresh context. Same test after the fix: the mirror is live again ("Tracking good") 6 s after the loss, camera reopened once (2 -> 3). A real device restoring the context itself is covered because the restart no longer depends on it.

**Pill behind the error card.** After a camera loss `ready` stayed true, so the "Tracking good" pill, edge glow and hint stayed over the "Camera unavailable" card. They are now gated on `shown = ready && stage !== 'error'`; verified (status and edge elements gone on the card). 70 files, 510 tests, tsc clean, build OK (no new unit test: both are DOM behaviours verified in the real browser).


## 48. Camera request that never answers, and open / close / open races (pass 49)

**getUserMedia with no answer.** The loading screen had no hint for a camera request that stays pending (a permission prompt can legitimately wait, so no hard timeout was added, which would also cancel a user still reading the prompt). Measured with a request that never resolves: the card sat on "Starting camera..." with no hint at all, forever. Now after 8 s on the camera step it says "Waiting for the camera. Allow access if your browser asks, or close other apps that use it." (Thai entry added; the hygiene test checks it). Verified at 10 s in the dev browser.

**Race check, nothing to fix.** With a camera that answers after 3 s: open, Close at 1 s, open again at 1.5 s, wait 9 s -> 4 `getUserMedia` calls (two from the dev-only double mount), 4 streams, exactly 1 still live, the mirror live with "Tracking good". The `if (!alive) stop tracks` guard and the lease release already cover a stale answer; Close during loading removes the dialog at once. 70 files, 510 tests, tsc clean, build OK.


## 49. Face landmarker GPU inference failing under a live mirror (pass 50) - recovers, no change

Reproduced with the dev hook (`__detector.failNextVideoFrame()`, a one-off throw from `detectForVideo`, the way a phone GPU fails mid-session) on a live mirror with the virtual camera: the detector rebuilt itself on the CPU (`delegate` GPU -> null for under a second -> CPU, mode stays VIDEO, the mirror's lease untouched), the live loop treated the gap as a few missed frames (`HOLD_MISSED_FRAMES`) and the pill stayed on "Tracking good" the whole time; 8 s later still live. CPU detection measured 30.6 ms a frame on the dev PC (the hidden pane runs the camera at 1 frame/s, so no fps figure is meaningful here), so on a slow phone the CPU fallback will be slower but it does not freeze or error. The segmenter has its own too-slow (>160 ms) and failure paths that switch the mask off (`tooSlow` / `failed`, note 24/26). No code change; nothing to pin that the hook test does not already cover (`captureController` and detector tests).


## 50. Two faces in the mirror: the tracker is sticky, identity is not checked, and a jump read as shake for ~50 frames (pass 51)

**Which face.** Real tracker (`MAX_FACES = 1`), a scene with the sample face on the left and the other demo face on the right, 25 probes per case: sample face 600 px / other 360 px, 360 / 600, 520 / 520 and 520 / 540 all tracked the left (first-found) face every time, 0 switches. In video mode the landmarker keeps the face it already holds, so the mirror never flickers between two people. It also means a second person gets the first person's edit: the fit check cannot reject them. Measured: the two public demo faces fit each other (2D similarity over 468 landmarks) to 0.0449 of face width, while the `badFit` fade starts at 0.045: the same size as expression and pose changes, so the threshold cannot be tightened without fading real users. Documented as a limitation in the README; not changed.

**A real bug found on the way.** When a different face took over the tracker and then the user came back, the pill stayed on "Lost - Tracking is shaky" for 16+ s. `JitterTracker` smooths a second difference per frame (0.93 / 0.07): a jump of hundreds of pixels peaks at ~12 px and takes ~50 frames to settle (measured 52 / 49 frames for two jumps: 1.7 s at 30 fps, 3.3 s at 15 fps, and 50 s in the hidden pane's 1 fps). A jump of more than a third of the face's width in one frame (real head motion is 0.03-0.1) is a discontinuity, not shake, so the estimate now restarts (`JitterTracker.jumped`). Same two jumps: peak 0.21 px, settled at frame 0. `jitterJump.test.ts` also pins that a steady face reads 0.2 px and that 0.1 face-width-per-frame head motion stays under 1.5 px. In the browser, other person then user again: "Tracking good" throughout (the old "Lost" for the other person was this bug, not identity detection). 71 files, 513 tests, tsc clean, build OK.


## 51. Audit of per-frame constants in the live loop: the dropout rule counted frames (pass 52)

**Audit** (liveMetrics, liveHealth, LiveMirror, occlusion, lowLight): already in time or harmless: edit strength and the health smoother (`easeFactor`, note 22), the speed estimate (uses dt, its EMA only smooths), `frameMsEma`, the low-light luma EMA (0.1 per frame, ~0.3 s at 30 fps and it only gates a hysteresis), the segmenter budget (`costMs`, measured in ms), the jitter estimate (fixed for jumps in note 50; its 0.93 / 0.07 decay is ~0.5 s at 30 fps, 1 s at 15 fps, acceptable). **Not in time:** `HOLD_MISSED_FRAMES = 4` (keep the last warp when the tracker loses the face) and `missed > 5` (restart the smoothers when it returns): 67 ms / 83 ms on a 60 fps webcam, 267 / 333 ms on 15 fps, 33 / 42 ms at 120 fps. A 100 ms tracker blip (a wide mouth, blur) flashed the unedited face on every camera above ~40 fps, and a 15 fps camera held a stale warp more than twice as long as intended.

**Change.** `dropout.ts`: `holdLastWarp(missedFrames, lostMs)` (hold while the loss is under 130 ms, always at least one frame) and `resetOnReturn` (after 170 ms and at least two frames); `LiveMirror` keeps `lastGoodAt`. At 30 fps this is the same behaviour as before (4 frames = 133 ms, 5 frames = 167 ms), so nothing changes for the camera everything was tuned on. `dropout.test.ts`: a 100 ms blip is held at 15 / 30 / 60 / 120 fps (the old rule had given up after 6 frames at 60 fps), a real loss drops the edit after the same time at every rate, a single missed frame on a very slow camera is not a loss. 72 files, 516 tests, tsc clean, build OK. Not verified against real camera blips (the hidden pane delivers 1 frame a second).


## 52. Where the real tracker gives out: face size and frame edge vs the health limits (pass 53) - no change

**Size** (real landmarker in video mode, the demo face drawn into a 1280x720 frame at 8 heights, 8 probes each; error = rms of 468 landmarks against the full-size detection scaled to that size): face width 397 px 0.85 px error; 198 px 0.59; 131 px 0.42; 98 px 0.49 (0.5% of the face); 76 px 0.62 (0.8%); 59 px 0.37 (0.6%); 49 px 1.0 (2.1%); 38 px 1.1 (2.9%); 30 px 1.0 (3.4%); detected every time down to 30 px, lost at about 22 px. Health `far` starts to warn at a 110 px face (and at 0.2 of the frame's short side) and fades the edit to nothing at 60 px: well before the tracker fails, and a little conservative on a clean image (error under 1% down to 59 px), but clean images are the best case (a real webcam face that small is blurred and noisy), so the limits stay (note 36: no clear win without real footage).

**Edge** (face 297 px wide moved off the right edge): error 0.7 px with the face inside, 1.2 px at 0.26 face-widths of margin, 1.5 px at 0.09, 1.8 px with 3% outside (margin -0.08), 3.5 px with 12% outside (-0.25), 4.5 px with 29% outside (-0.41), lost beyond. The tracker therefore guesses missing landmarks plausibly but with growing error; the `edge` factor warns at margin 0.05 and fades the edit out at -0.12 (about 3% of the face outside, error 1.8 px, 0.6% of face width): a safe margin, since the warp also samples outside the frame there. No code change. README current-state section extended with notes 44-52 and the new test count (72 files, 516 tests).


## 53. First-load audit: the font stylesheet was the only render-blocking resource (pass 54)

**Bundle (vite build).** First load = `index` 309 kB (101 kB gzip) + css 45 kB (9 kB gzip); everything else is lazy: StudioScreen 282 kB (97 gzip), three 543 kB (134 gzip), detector 158 kB (47 gzip), LiveMirror 42 kB (16 gzip), scan 43 kB, workers 29 / 65 kB. Static models: face_landmarker 3.6 MB, selfie_multiclass 16.4 MB (prefetched on idle, note 41), hair_segmenter 0.8 MB, the two MediaPipe wasm builds 14.7 MB each (a browser fetches one). Nothing avoidable found that is not already lazy or prefetched on a policy.

**Render-blocking.** `PerformanceResourceTiming.renderBlockingStatus` in the dev browser listed exactly one blocking resource: the Google Fonts stylesheet (a slow or blocked connection, clinic wifi, offline first visit, holds the first paint until it times out). It now loads with `media="print" onload="this.media='all'"` plus a `<noscript>` fallback (the CSS already uses `display=swap` and a system font stack, so the page paints at once and swaps). After the change: the stylesheet is `non-blocking`, switches to `all`, and Mitr / Noto Sans Thai load (checked with `document.fonts`). `indexHtml.test.ts` pins that no third-party stylesheet is render-blocking and that the noscript fallback exists. 73 files, tests green, tsc clean, build OK.


## 54. Service worker audit (pass 55): three ways it could keep the wrong thing, and the demo face was not cached

**Read** `public/sw.js`: app shell network-first with a cached fallback, models / wasm / hashed assets cache-first. **Problems found** (each reproduced by `serviceWorker.test.ts`, which runs the real file in a sandbox with a fake cache and fetch, and fails 3 of 4 tests against the previous version): (1) a navigation that returned an error page (500, 404) was stored as `/index.html`, so the next offline start showed the error page instead of the app; (2) any `200` under `/assets/`, `/models/`, `/wasm/` was cached for good, including the SPA fallback (`index.html` served with 200 for a chunk path a release removed): cache-first would then serve HTML as JavaScript; (3) `/demo/` (the sample faces) was not cached, so "Try with a sample face" failed offline.

**Change.** `cacheable(res, asset)`: only a plain `200` is stored, and an asset URL never stores `text/html`; navigations replace the offline shell only with a good page; `/demo/` is cached like the models. Verified by the sandbox tests (real files kept and then served from the cache with one network hit each; error / 206 / HTML not stored; error page does not replace the shell; other origins untouched) and the built `dist/sw.js`. 74 files, tests green, tsc clean, build OK.

**Not changed (noted).** Old hashed chunks stay in the cache across releases unless `VERSION` is bumped (a few hundred kB per release); the unhashed model URLs would need a version bump if a model file is ever replaced; offline readiness after a first visit relies on the idle prefetch (chunks, tracker, segmenter model) having run, so a visit shorter than that is not fully available offline. Not verified on a real device with real network loss.


## 55. Studio failure paths: the photo error banners were English-only, and an unreadable file said "no face" (pass 56)

**Found by exercising the upload in the real browser** (file input with synthetic files, consent accepted in the dev app): (1) the three messages App shows on the welcome screen (`MSG_NO_FACE`, `MSG_BUILD_FAILED`, `MSG_LOAD_FAILED`) had no Thai entry AND the banner rendered `{error}` raw, so Thai users always read English errors; the `tr('...')` coverage check of note 42 cannot see strings passed through a prop; (2) a file the browser cannot decode (a text file named `.jpg`, a corrupt image, HEIC without support) ended in "We couldn't find a face in that photo", which sends the user hunting for a better photo instead of a different file.

**Change.** `WelcomeScreen` renders `tr(error)`; Thai added for the three messages and a new `MSG_BAD_FILE` ("We couldn't read that file. Use a JPG or PNG photo."); `photo.ts` throws `PhotoDecodeError` when neither `createImageBitmap` nor `<img>` can decode, and `App.handleUpload` maps it to `MSG_BAD_FILE`. `messagesThai.test.ts` (new) fails if any `MSG_*` constant lacks a Thai entry (failed on exactly the three, before the fix) and pins the `tr(error)` render. Verified live: text-as-jpg shows the new message in English and, after switching, in Thai.

**Edge inputs measured** (through the real upload path): a blank 800x800 gray image, a 24x24 image and a 9000x6000 (54 MP) JPEG each reach "no face" in 0.26-0.46 s with no crash or stall (the decode is downscaled to 1920 on the longer side). Not changed: the scan screen's photo fallback sheet maps every failure to "no face". Not tested: HEIC on a real iPhone, camera permission denied on the scan screen (the live mirror's denied card was seen in earlier passes). 75 files, 524 tests, tsc clean, build OK.


## 56. Thai coverage hunt: aria-labels were English, and the coverage test was too weak (pass 57)

**Findings.** (1) 25 `aria-label` / `placeholder` / `alt` attributes were literal English strings (screen-reader labels: "Close", "Undo", "Redo", "Preview", "Edit tools", "Before and after divider", "Save or share image", "How it works", ...): a Thai user with a Thai screen reader heard English. (2) The `tr('...')` coverage check from note 42 matched by SUBSTRING (`i18n.includes(s)`), so "Close" and "Undo" counted as translated because the words occur inside other entries; the table also mixes quoted and bare keys (`Hair:`). Two real gaps hid behind that: `Undo` and `Loading face tracking` had no Thai entry. (3) Toasts already go through `tr` in `showToast`'s caller or are in the table (the scan found none missing).

**Change.** Every literal `aria-label` / `placeholder` / `alt` in the TSX is now `{tr('...')}` (25 of them); 18 Thai entries added (Close scan, Scan progress, How it works, Dismiss, Features, Preview, Original / Edited photo, Before and after divider, Back to start, Save or share image, Undo last heal, Redo, Split before and after, Edit tools, Keyboard and mouse shortcuts, Undo, Loading face tracking); `ScanScreen` subscribes with `useLang()` so its labels follow a language switch. `src/testHelpers/isI18nKey.ts` matches a real KEY (quoted either way or bare identifier) and is used by `sourceHygiene.test.ts` and `messagesThai.test.ts`; since every attribute literal is now a `tr()` call, the same check covers them. Verified live: the welcome screen's aria-labels switch to Thai and back. Left as they are on purpose: the scan tips (bilingual by design: English title plus a `th` line) and the language switch label ("Language / ภาษา"). 75 files, 524 tests, tsc clean, build OK.


## 57. Thai at 360 px, and the English text that was left in the studio's screen-reader strings (pass 58)

**Layout.** Emulated 360x740 with Thai on: the welcome screen and the studio (all 15 tabs, each opened in turn) have no horizontal document scroll (`scrollWidth` 360 everywhere) and no clipped text inside a button, tab or chip (every `scrollWidth` <= `clientWidth` + 2). The only elements past the right edge are the tab rail and the recovery-stage chips, which are horizontal scroll strips by design. Nothing to change. (The first version of the check flagged 9-12 elements per tab because it counted those strips; the real test is "text clipped inside its own box" plus "document wider than the viewport".)

**Screen-reader text.** The same sweep surfaced English that the attribute pass of note 56 could not see because it is built from a template: the live region after each tab change read "`Nose selected`" in English (`{tabLabel(tab).en} selected`), and each tab's `aria-label` was always the English label plus ", edited". Now `{tabLabelText(tab)} {tr('selected')}` and a localized label + `tr(', edited')`; Thai entries added (selected, edited). tsc clean; the hygiene checks still pass; 75 files, 524 tests, build OK.

**Not done:** a read of the Thai wording for naturalness and terminology (needs a Thai-literate reviewer; the code review can only check coverage and fit), the clinic report and share-image text in Thai, and the live mirror card at 360 px (the studio and welcome were checked).


## 58. Install metadata audit: no PNG icons, a fake maskable icon, an iOS icon iOS ignores (pass 59)

**Found** (manifest, index.html, sw.js): (1) the only icon was `icon.svg`, declared twice, the second time as `maskable`: that file has rounded corners with transparent corners, so every Android adaptive mask would show the transparent corners and clip nothing sensibly (maskable icons must be full-bleed with the artwork inside the central 80% safe circle); Chrome's installability and the Android WebAPK also expect PNG icons at 192 and 512; (2) `apple-touch-icon` pointed at the SVG, which iOS ignores (the home-screen icon becomes a page screenshot); (3) no `id`, no `mobile-web-app-capable`, no home-screen title, no status-bar style.

**Change.** Four PNGs rendered from the existing artwork in the dev browser's canvas (no new tooling; written to `public/` through a throwaway localhost endpoint that was shut down afterwards, only icon pixels moved): `icon-192.png` and `icon-512.png` (rounded, as the SVG), `icon-maskable-512.png` (full bleed, glyph scaled to 70% so it sits inside the safe zone: checked by eye), `apple-touch-icon.png` (180 px full bleed, iOS rounds it itself). Manifest: PNG icons with correct `sizes` and `purpose`, the SVG kept as an extra `any`, `id`, `lang`, `dir`, `categories`. index.html: PNG `apple-touch-icon`, `mobile-web-app-capable`, `apple-mobile-web-app-title`, status bar style `black`. The service worker pre-caches all icons so an offline install keeps its icon. `pwaManifest.test.ts` (new, 6 tests): reads the PNG headers and fails if a declared icon is missing or the wrong size, if a maskable icon is not PNG, if the apple icon is not a 180 px PNG, if the theme colours differ from the page, or if the service worker does not cache a manifest icon. 76 files, 530 tests, tsc clean, build OK (`dist` has the icons).

**Decided, not changed:** `orientation: "portrait"` stays: the scan and mirror UI are portrait-first on phones, and the mirror now survives a video size change (note 45) if someone rotates inside the browser anyway; an installed tablet is locked to portrait, which is a product choice for the clinic (say so if landscape tablets are the main device). No `screenshots` entry (Chrome's richer install UI wants some; they need real captures, not made-up ones). The 512 px PNGs are ~235 kB each because of the radial gradient; fetched once at install. Not verified on a real Android / iOS install.


## 59. What leaves the device: audit, a permanent test, and a deployment doc (pass 60)

**Audit.** Every `fetch` / XHR / beacon / WebSocket in `src/`: same-origin model, wasm and demo files, the Google Fonts stylesheet, and `/__dev/*` posts (dev-phone telemetry and the dev scan capture, each behind `import.meta.env.DEV`). The real production bundle contains no `/__dev/` string (checked in the built `dist` and again by the new test). Analytics (`core/analytics.ts`): an in-memory ring buffer, no sink attached by the app; all ~30 `track()` call sites pass only coarse choices or counts (control id, tab, views, ms, kind...). localStorage holds the language, the consent record, tour / coach flags, head / hair view choices, the mask guard: no face data. The CHOM hand-off posts to the configured origin only (never `*`) and only after consent.

**Test.** `privacy.test.ts` (3 tests): every `track()` property name is in an allow-list and none looks like content (image, landmark, thumbnail, name, text...: a probe file with `track('share', { thumbnail })` made it fail, then removed); the app attaches no analytics sink; a real production build (`vite.build` in memory, `NODE_ENV=production`, because vitest's `test` would keep `import.meta.env.DEV` true and leave the dev code in) has no `/__dev/` and no `sendBeacon` outside the vendor chunks.

**Doc.** `docs/DEPLOYMENT.md` (linked from the README): what leaves the device, a CSP derived from the code (`'wasm-unsafe-eval'` for MediaPipe, `worker-src blob:`, fonts, `frame-ancestors` for an iframe on the CHOM site), `Permissions-Policy: camera=(self)`, Referrer-Policy, cache and MIME rules, HTTPS, the iframe `allow="camera"` note. Not verified on a real host: the headers are a derivation, to be tried in report-only mode first. 77 files, 533 tests, tsc clean, build OK.


## 60. Test-suite speed and a review of the working tree (pass 61)

**Speed.** `vitest --reporter=json`: 77 files, 113 s of summed file time, wall 25.5 s, and one test (`naturalness.continuity`, "power-user sessions", 324 sweeps x 50 steps of the edit engine) took 24 s alone, so the whole run waited on it. Split into three slices of two sessions each in `naturalness.prevalence{1,2,3}.test.ts` on top of a shared `naturalnessSweep.ts` (the sweep, the engine, and a `sessions()` that draws the six sessions from the same seeded generator in the same order, so the slices cover exactly the sessions the single test did: 6 x 27 x 2 = 324 sweeps, same thresholds, same expectations). Wall time 25.5 s -> 17.1 s (the slices take 7 / 16 / 12 s; sessions 3-4 have more sliders at an end); nothing removed. Next slowest: integration 11 s, skin 10 s, reconstruction e2e 9 s: left alone (each is one real pipeline run).

**Working tree review.** 56 untracked paths and 42 modified: all intentional (the live-mirror modules and their oracle tests, the new guard tests, the icons, docs/DEPLOYMENT.md, `docs/virtual-camera.js` / `virtual-scan.js` referenced by the README, the public demo face landmarks); no scratch or `tmp*` files in the repo, `.dev-captures/` and `test-faces/` still ignored. README: test count and the guard tests listed. Nothing committed. 80 files, 535 tests, tsc clean.


## 61. Per-frame cost and allocation of the live chain (pass 62) - measured, no change

**Method.** A temporary bench (removed) ran 300 frames of the real chain on the canonical mesh with a preset edit, with the typed-array constructors wrapped to count bytes: `SimilaritySmoother.filter`, `computeLiveWarp`, and the jitter / speed trackers. **Result (node, this PC):** smoothing 0.027 ms and 0.1 KB per frame; metrics 0.003 ms and 0 KB; `computeLiveWarp` 0.41 ms, 89.6 KB and 44 typed arrays per frame (the per-vertex shift / weight / skin / shade arrays, the rigid-fit point sets, the sorted-residual copy, the `lmPx` buffer). **Reading:** the whole CPU side of a frame is ~0.45 ms against ~20-30 ms for the tracker and 30-100 ms for the segmenter on the CPU delegate (notes 24, 49), so CPU time is not where a slow phone loses frames. 90 KB x 30 fps = 2.7 MB/s of short-lived typed arrays is routine young-generation churn; removing it would need the returned frame double-buffered (`lastWarp` is held while the next warp is computed, so a single reused buffer would alias it) for a gain I could not measure in the 1 fps pane and would risk on the tracked-frame path. **Left as is** (note 36: no clear win). Everything held across frames is bounded: the analytics buffer (200), the smoother state, the mask grids (re-allocated only on a size change, note 45); the dev-only `window.__live*` objects are replaced, not appended. Not measured: a 5-minute heap trace on a real phone, which needs real camera frames at 30 fps.


## 62. Switching camera from the picker while live (pass 63) - works, no change

Tested in the dev browser with `enumerateDevices` overridden to list three cameras (A default, B always failing with `NotReadableError`, C working) and a `getUserMedia` that records the requested `deviceId` and counts live tracks. Start: picker shown with the three names, 1 live stream. Pick C: the old stream is stopped (still exactly 1 live), the mirror is live again ("Tracking good"), the picker shows C. Pick B (fails): "Camera unavailable" card, 0 live streams (no camera light left on), the picker snaps back to the default camera, so "Try again" asks for the default (`getUserMedia` calls recorded: default, default, camC, camB, default) and the mirror is live again with 1 live stream. The restart reuses the same `setAttempt` path as the camera-loss and context-loss restarts (notes 46, 47), so the lease, the loading card and the cleanup are shared. Nothing to change. The CPU budget of the segmenter with a CPU tracker was re-read instead of simulated: it is capped at a quarter of the camera frame interval and switches itself off above 160 ms a pass (note 24), so a slow device loses the hand mask before it loses frames.


## 63. A scripted Studio session in the real browser (pass 64) - clean, no change

Sample face opened in the dev browser with `console.error` / `console.warn`, `error` and `unhandledrejection` hooks installed. Driven by script: all 15 tabs opened in turn; the 39 sliders (Skin 5, Face 4, Eyes 4, Brows 2, Nose 15, Lips 4, Jaw 5) each focused and sent End, Home, two ArrowRight, ArrowLeft, PageUp, PageDown through the keyboard path; then undo until disabled (33 steps) and redo until disabled (33 steps, back to the same state); split view on and off (the divider appears); the Save / share button with `navigator.share` removed and the anchor click captured: a 1024 x 1024 PNG of 2.0 MB, "Image saved" toast, mean luma 86, std 45, 33% skin-tone pixels (a real picture, not blank); **zero** console errors, warnings, window errors or unhandled rejections over the whole session. Not covered: pointer dragging of the slider thumbs (covered by `sliderMath` tests and the earlier slider rounds, notes 14-18), a 4000 x 3000 upload (the decode is downscaled to 1920, note 55), the clinic report and recovery panels beyond rendering. No code change.


## 64. A degradation oracle for the real tracker (pass 65): which phone problems hurt, and does the health chain warn first

**Method.** The public demo face in a 1280 x 720 frame (face 392 px wide), a clean detection as the reference, then 16 degraded copies detected by the REAL landmarker (image mode, GPU): JPEG at 4 qualities, horizontal motion blur at 3 lengths, sensor noise, darkness, side light, a glasses bar, sunglasses, and a skin-coloured hand blob over the lower face or one cheek. Score = rms of the 468 landmarks after a 2D similarity fit, as a percentage of face width (the same quantity as `fitError`; the raw, unfitted value is within 0.1-0.8 points of it).

| case | fit error % of face width |
|---|---|
| JPEG q90 / q50 / q20 / q8 | 0.11 / 0.13 / 0.21 / 0.48 |
| blur +-3 / +-8 / +-18 px | 0.13 / 0.63 / **2.21** |
| noise s=12 / s=30 | 0.31 / 0.68 |
| dark x0.35 / x0.18 + noise | 0.24 / 0.98 |
| side light (left dark) | 0.21 |
| glasses bar / sunglasses | 0.72 / 0.69 |
| hand over one cheek | 0.78 |
| hand over the lower face | **1.82** |

All 16 were detected (rate 100%). Only two exceed 1.5%: heavy motion blur and a hand over the mouth.

**Does the health chain warn before it matters?** The `fitError` factor starts at 4.5% (it must tolerate real expressions, note 52), so it never fires here, and cannot be the guard. The guards are other factors, and they line up: (1) a +-18 px smear is 36 px = 0.09 face-widths in one exposure, i.e. ~2.8 face-widths/s at a 1/30 s shutter: the speed factor (warn 1.6, edit fully faded at 3.0) has already faded the edit to ~10%; the +-8 px case (1.2 fw/s, 0.63% error) correctly does not warn. (2) The hand over the lower face is what the occluder mask measures (`covered`, warn 0.22, off at 0.6) and the 1.8% error comes with a large covered fraction. (3) Darkness: the `dark` factor and the low-light denoise (note 25) act first (x0.18 + noise is 0.98%). **Conclusion:** every degradation that exceeds 1.5% is already covered by a factor that warns earlier, so no threshold change (note 36: nothing to fix). **Not measured:** a rotating head (no 3D renderer in the page; the turn limits are note 20's), real rolling-shutter and auto-exposure behaviour, and the demo face's own bias (one AI-generated face). The oracle is a page script, not a repo test: the real model needs the browser.


## 65. README freshness pass (pass 66)

Re-read against the tree after notes 42-64. Stale or missing, now fixed: the module map had no row for `src/live/` (the whole live mirror), `src/chom/`, `src/analysis/`, `src/review/` + `src/testHelpers/` or the top-level `prefetch.ts` / `runGuard.ts` / `devLog.ts` / `i18n.ts` (five rows added, each name checked against the directory listing); the opening claim "no image ever leaves the phone" now states the one thing that can (a look the user chooses to send to CHOM) and points to `docs/DEPLOYMENT.md`; the service-worker bullet now lists demo faces and install icons and the "only plain 200, never an error page or the SPA fallback" rule (note 54); "Next steps" item 6 said "full Thai localisation, an accessibility pass" which are done (notes 55-57), so it now asks for a Thai-speaker wording review and a real screen-reader pass, and a new item 7 asks for real-phone footage of the live mirror. Unchanged because still true: architecture diagram, run table, the round sections as history (the "Live mirror: current state" section above them is the source of truth).


## 66. The consultation report drew with fonts that were not loaded yet (pass 67)

**Found.** `buildClinicalReport` draws the 3D consultation report on a canvas (Thai and English text, headings in Mitr 600, body in Noto Sans Thai 400 / 600) and waited only for `document.fonts.ready`. That promise covers faces already loading; a canvas neither triggers nor awaits a font load, so a face the page never used is drawn in the fallback font. Measured in the dev browser on a fresh page after `ready`: Mitr 600 loaded (the studio uses it), **Noto Sans Thai 600 not loaded** (`document.fonts.check` false) although the report's tile labels and column heads use it, and the Thai subset of any face that the English screens never showed. Since note 53 made the font stylesheet non-blocking the faces also arrive later than before, so the window is wider.

**Change.** `REPORT_FONTS` (Mitr 600; Noto Sans Thai 400 and 600) is requested with `document.fonts.load(face, 'รายงาน 3D CHOM Aa0')`, a sample that pulls both the Thai and Latin subsets, before `ready` and before any `fillText`. After: all three faces report loaded (Mitr 600 and Noto Sans Thai 600, both subsets). `clinicalReportFonts.test.ts` pins the list against the weights the helpers are called with and that the load comes before the first draw. 81 files, 538 tests, tsc clean, build OK. Not visually compared: the report image itself (the rendering is unchanged apart from the font being the intended one on the first report of a session).


## 67. The same font assumption in three more canvas drawers (pass 68)

Following note 66's lesson, every `fillText` in the app: `report.ts` (the share-to-chat report: Mitr 600, Noto Sans Thai 400 / 500) had the identical `document.fonts.ready`-only wait, and the two wordmark watermarks (`FaceViewer.snapshot`, `photoSnapshot` in `StudioScreen`: Mitr 500, also "Before" / "After" labels) waited for nothing at all, so the first share image of a session could carry the wordmark in the fallback font. Only these four files draw text on a canvas (`grep fillText`); images (`createImageBitmap`, `Image.decode`) are all awaited, and the models are fetched with awaited promises.

**Change.** One helper, `src/ui/canvasFonts.ts` (`ensureCanvasFonts(faces, sample)`: `document.fonts.load` for each face with a sample that pulls the Thai and Latin subsets, then `ready`, never throws), used by all four drawers; for `FaceViewer.snapshot` it runs before `renderFrame()` so the "draw in the same task as render" rule (no `preserveDrawingBuffer`) still holds. `src/canvasFonts.test.ts`: every file that calls `fillText` must call `ensureCanvasFonts` (a new drawer without it fails the test), plus the share report's face list covers weights 400 / 500 and Mitr 600. `clinicalReportFonts.test.ts` adapted to the helper. 82 files, 540 tests, tsc clean, build OK.


## 68. Listener, timer and storage sweep (pass 69): no leak found, now guarded

Counted per source file (a script, then `listenerHygiene.test.ts`): `addEventListener` vs `removeEventListener`, `setInterval` vs `clearInterval`, `requestAnimationFrame` vs `cancelAnimationFrame`, idle callbacks, observers, and every `localStorage` / `sessionStorage` access. **Result: nothing leaks.** The unbalanced files are deliberate and now named in the test: `main.tsx` (service worker registration on load), `occlusion.ts` (one `visibilitychange` hook for the shared segmenter, note 44), `ui/Slider.tsx` (one capture-phase scroll listener shared by all sliders), `LiveMirror.tsx` (the `ended` listener on camera tracks that are stopped and dropped with the session). The one `setInterval` call has its `clearInterval` (a same-named method in `throttle.ts` is a declaration, not a call), the one `requestAnimationFrame` outside the mirror is a one-shot `nextFrame` helper, and the idle callbacks in `App` / `StudioScreen` clean up (`cancelIdleCallback?.`). All localStorage reads and writes sit inside `try`.

**Guard.** The new test fails when a file adds more listeners than it removes (unless listed), uses `setInterval` without `clearInterval`, uses `requestAnimationFrame` without a cancel, or touches `localStorage` / `sessionStorage` outside a `try` within the four lines above. Negative control: a probe file with an unmatched `addEventListener` and a bare `localStorage.getItem` failed two of the four checks; removed. Singleton list entries are checked for staleness. 83 files, 544 tests, tsc clean.


## 69. Error-handling and typing sweep (pass 70): clean, two more guards

Swept the tree for the usual quiet failures. **Type escapes:** zero `as any`, `@ts-ignore`, `@ts-expect-error` or `: any` in the app code. **`JSON.parse`:** two call sites (consent record, saved looks), both inside `try` (the looks store also drops malformed entries one by one). **Camera and media calls:** `getUserMedia` in `LiveMirror` and `ScanScreen` sit in `try` with a classified error card, `video.play()` is wrapped or awaited inside the guarded block; `fetch` of the demo landmarks, the segmenter model and the hair model are inside `try` or `.catch` chains with `ok` checks, `prefetchSegmenterModel` swallows its own failure. **State after `await`:** `App` uses the `job.current` token (17 guard references to 18 awaits), `LiveMirror` an `alive` flag; `ScanScreen` has no flag but is safe by construction: its unmount cleanup stops the tracks and releases the video, a camera that answers after unmount finds `videoRef.current` null and stops itself (`if (!video) { stopCamera(); return; }`), and the later `setStage` calls on an unmounted component are no-ops.

**Guards added** to `listenerHygiene.test.ts` (now 6 tests): every `JSON.parse` has a `try` within the four lines above it, and no file contains a type escape. Negative control: a probe file with a bare `JSON.parse` and an `as any` failed both; removed. 83 files, 546 tests, tsc clean, build OK.


## 70. CSS audit (pass 71): clean, now guarded

Read `styles.css` (1042 lines), `scan/scan.css` (499), `live/live.css` (82). **Keyboard focus:** a global `:focus-visible` ring (2 px gold, offset 2) after a global `:focus { outline: none }`, so mouse clicks show no ring and keyboard focus always does; no component removes the outline on its own. **Reduced motion:** one global `*, *::before, *::after` override (animation and transition durations 0.01 ms, one iteration, no smooth scroll) plus targeted rules for the loading ring, the photo zoom and the scan arrows. **`!important`:** 5 uses in total, all inside `prefers-reduced-motion` blocks. **z-index:** 11 distinct values from 1 to 60 (tour 50, toasts 60), no escalation. **Colour scheme:** `color-scheme: dark` on `:root` (native select popups and scrollbars match). Not handled: `forced-colors` (Windows high-contrast mode): custom chips and slider thumbs rely on background colours, so they may lose their shapes there; not testable in the in-app pane, left as a known gap.

**Guards.** `cssHygiene.test.ts` (4 tests): global focus ring present, reduced-motion block covers every element, an outline is removed only by the global `:focus` rule, `!important` appears only next to a reduced-motion query, `color-scheme: dark` declared. Negative control: a probe stylesheet with `outline: none` and a stray `!important` failed it; removed. 84 files, tests green, tsc clean.


## 71. Forced-colors (Windows high contrast) support (pass 72)

The gap noted in 70: in forced-colors mode the browser replaces backgrounds with the system palette, and the custom controls (tabs, pill / icon buttons, chips, the planner and recovery buttons, the segmented control, switches, the slider track / fill / thumb and the naturalness meter) are drawn with backgrounds, so they lose their shapes and the on / off or value state disappears. **Change:** one `@media (forced-colors: active)` block at the end of `styles.css`: a 1 px `ButtonText` border on every custom control, a 3 px `Highlight` border for the `.is-on` state, the slider and meter marks kept visible with `forced-color-adjust: none` (`GrayText` track, `Highlight` fill, `ButtonText` thumb with a `Highlight` ring), and the focus ring in `Highlight`. No `!important`, nothing outside the media query, so normal rendering is untouched. **Verified:** the block parses in the real browser (6 rules, the media query does not match there, so no visual change); `cssHygiene.test.ts` (5 tests) pins the block, the classes it covers and `forced-color-adjust: none`. **Not verified:** the actual high-contrast rendering: the in-app pane cannot switch it on, so the colours and borders are written to the spec (system colour keywords) but unseen. 84 files, 551 tests, tsc clean, build OK.


## 72. Head turns and the end-to-end scan: already measured, nothing new to add (pass 73)

The two remaining candidates were checked against the record before building anything. **Head turns through the real tracker:** measured in the phone-feedback round (README, "Measured, not guessed"): rendered heads through the real landmarker, the warp error is 0.10-0.27% of the face width and improves with the turn, the tracker gives up at about 58-60 deg, and the health chain warns from ~46 deg and fades the edit from ~57 deg (`HEALTH_LIMITS.yawDeg` warns 46 -> 66; the edit-failure limit is the later one), so the edit is gone before the tracker is; note 32 re-ran the smoothing on 3D turns and `liveHeadMotionHealth.test.ts` pins natural head motions against the health limits. `rasterOracle.renderModel` draws a grey CPU render, which is a worse stand-in for a face than the textured viewer renders already used, so repeating the sweep with it would add numbers but no information. **Scan flow end to end:** `docs/virtual-scan.js` and the smoke test of note 31 cover it; the scan prompt stability and frame-rate independence are `captureController.test.ts`; the camera-loss, picker and permission paths were exercised in the real browser in notes 46-48 and 62. Nothing found, so nothing changed. The loop continues at a long interval; the open items are the ones only real devices can settle (README "Next steps" 1 and 7): real-phone footage, a real screen reader, a Thai reader for the wording, the headers on a real host.


## 73. Accuracy research pass: registration-based landmark refinement (tested, not adopted)

**Literature read (what the field does, this month).** MediaPipe's own tracker already smooths landmarks in video mode with one face ([Face Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)). One Euro is the standard cheap jitter filter (a landmark repo reports -67% still-frame jitter for +0.4 NME points in motion); a Kalman filter reduces noise further in one gaze benchmark but lags more on abrupt moves; a learned predictor (N-euro, [Shao et al. 2023](https://cave.cs.columbia.edu/Statics/publications/pdfs/Shao_Mob23.pdf), ~50 ms look-ahead) is the only approach aimed at pipeline lag, which filters cannot remove. For precision beyond the detector: registration / optical-flow refinement ([Supervision-by-Registration, 1807.00966](https://arxiv.org/pdf/1807.00966), and patent literature fusing detector + flow landmarks, e.g. [US 11954905](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11954905)); dense UV-to-image flow for 3D face tracking ([FlowFace, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Taubner_3D_Face_Tracking_from_2D_Video_through_Iterative_Dense_UV_CVPR_2024_paper.pdf)) and real-time dense-prior FLAME fitting ([RealDenseFace](https://arxiv.org/html/2608.09238v1)): both need a GPU-class model and are out of reach in a phone browser next to the tracker. No head-to-head benchmark of the filters on face landmarks exists; the techniques that fit this app are registration refinement and a latency-aware filter.

**Experiment 1: how accurate is the real tracker, and can registration beat it?** The demo face (392 px wide) panned, zoomed and noised, fed to the real landmarker in video mode; ground truth = the clean reference detection moved by the known similarity (the reference stands in for the scan photo). Raw tracker error: median 2.8-3.9 px (0.7-1% of face width), p90 4.6-9.6 px. `SimilaritySmoother` on top: 2.98 vs raw 2.95 px rms while moving (it stabilises a still face, notes 21 / 32, but adds no accuracy in motion). Lucas-Kanade registration of 21x21 patches against the reference image, on well-textured landmarks only (template gradient test, noise-free): **median 0.06-0.15 px, p90 0.12-0.4 px**, a 20-50x cut, and robust to noise sigma 8 and, with a photometric gain / offset term in the solver, to a 0.7x darker image or a 60% side-light gradient (0.07-0.10 px median); the plain solver fails there (4.9 px median under side light: worse than the tracker), so a photometric term is mandatory. (A roll test was invalid: the ground truth ignored the rotation.)

**Experiment 2: does that reach the picture?** The warp is displacement-based (dst = src + field), so a landmark error moves WHERE the smooth edit field is applied, not how big it is. Measured with the real `computeLiveWarp` + `renderWarp` on the demo frames (8 frames, side light, noise 4): showing the unedited frame differs from the ideal-landmark warp by 1.62 grey levels mean (p99 23); the warp driven by the raw tracker landmarks differs by **0.14 mean (p99 4.0, p99.9 16)**, i.e. landmark noise costs ~9% (mean) to 17% (p99) of the edit's own visible size; a plain 3 px shift of the whole face costs about the same (0.18), so the error is mostly a global offset of the fit. Replacing the landmarks by the LK-refined ones on ~66 textured points gave 0.139 (no change: they are a small share of 468); using them to estimate a global similarity correction applied to all landmarks: landmark rms 3.53 -> 2.86 px (-19%), picture error 0.139 -> 0.125 mean and 4.04 -> 3.62 p99 (-10%), at 11 ms per frame of page JavaScript plus a per-frame face-crop pixel read-back, with a failure mode the test only half covered (appearance change between the scan and the live view: a different expression or lighting patch). **Decision: not adopted** (note 36: a 10% gain on a 0.14-grey-level difference is 0.014 grey levels, invisible, for ~11 ms a frame and new failure modes). The residual landmark error (2.9 px rms) is mostly non-rigid and per-point, where registration on untextured skin has no signal.

**What this says about "more accurate".** The live picture is already within 0.14 grey levels (mean) of what perfect landmarks would give; the remaining accuracy limits are (a) the tracker's own per-frame consistency (~3 px), which only dense registration / flow (FlowFace-class) could remove, (b) the accuracy of the scanned model that the edit is derived from (1.7 mm mean, landmark-limited, note 8), and (c) real-camera effects the synthetic frames do not have. Next accuracy candidates, in order: a Kalman / constant-velocity predictor against the One Euro on the real tracker's motion (the literature's lag-vs-noise trade-off, scored by this same picture metric rather than landmark rms), and the scan model's depth accuracy (the edit direction for nose projection depends on it).


## 74. Accuracy pass 2: test-time augmentation and a ceiling for any pose fix (neither adopted)

**Research.** The Face Landmarker's mesh model reads a 256 x 256 crop (FaceMesh v2; v1 was 192 x 192; [AXinc write-up](https://medium.com/axinc-ai/facemeshv2-detecting-key-points-on-faces-in-real-time-with-blendshapes-6381dbf78756), [Luxonis model card](https://models.luxonis.com/luxonis/mediapipe-face-landmarker/aim_AHWHb5AGeTeUve3J2gk4Sy)), so on a 392 px face (crop ~590 px) one model pixel is ~2.3 image pixels: the ~3 px tracker error of note 73 is about one model pixel, i.e. resolution-limited. The landmark literature I could find reports no test-time-augmentation (flip or shift averaging) gain for landmarks (papers state they use none), so this was measured, not assumed. Flip averaging also needs the left / right index swap (`MIRROR_MAP`) and, in video mode, alternating mirrored frames breaks the tracker's temporal ROI, so only shift averaging was scored.

**Measured (real tracker, pan / zoom demo sequence, sensor noise 4, tracker settled before each measurement; picture error = mean abs grey levels of the warp driven by those landmarks vs the warp driven by the ideal landmarks):** single detection 2.84 px landmark rms, 0.118 grey mean, 0.99 p99 3.59; two views shifted by 1.15 px: 2.59 px, 0.105, 3.26 (-9% / -11%) at twice the detection time (49 -> 98 ms in the dev pane); three or four views: 2.75 / 2.75 px, no better than two; four wide-offset views 2.81 px. The error is a systematic per-pose bias of the model, not independent noise, so averaging does not converge. (A first run showed 8.4 px for the single detection: an artefact, the first call after a jump of the sequence was scored with a stale track; the fair runs warm the tracker first.) **Decision: not adopted** (note 36): <= 11% for 2x detection cost.

**Ceiling for the pose idea (candidate C, MediaPipe's transformation matrix / a better rigid fit).** An oracle: take the raw landmarks and apply the ideal global similarity (Procrustes against the ground truth over all 468 points, which no pose estimator can beat). Landmark rms 2.81 -> 1.92 px; picture error mean 0.36 -> 0.346, p99 7.3 -> 7.08 (-4%). The raw landmarks' global errors are scale 1.1% and rotation 0.11 deg. So even a perfect head pose changes the picture by 4%; fusing the transformation matrix cannot pay off. **Decision: candidate C closed without implementing.**

**Where that leaves accuracy.** Everything between the tracker's output and the picture (smoothing, registration refinement, shift averaging, a perfect pose) is worth at most ~4-11% of a picture difference that is already ~0.12 grey levels against an edit that is ~1.6 on the same scale. The picture is insensitive to landmark error because the warp is displacement-based. What can still move the answer is what the displacement and shading are made FROM: the edit field (the scanned model's depth and the direction of the nose / jaw edits) and the rendering of the new surface (shading). Next: (B) the sensitivity of the picture to realistic scan depth error, and (E) the shading oracle.


## 75. Accuracy pass 3: how faithfully the warp reproduces the edit (FOV, displacement scale, a projective model) - not adopted

**Question.** The earlier passes closed the tracker-to-picture path (notes 73 / 74). What about the edit itself: does the warp move the face by what the plan says? Ground truth = the true pinhole render of the edited model (`rasterOracle`, four cameras: phone 63 deg / 35 cm, laptop 42 deg / 55 cm, wide 80 deg / 50 cm, tablet 55 deg / 40 cm; presets x four head poses).

**Camera field of view (candidate G): closed.** The app estimates distance from the iris under an assumed 63 deg vertical FOV. Giving it the TRUE distance instead changes the picture error by at most 3% (phone 0.58 -> 0.58, laptop 0.866 -> 0.843, wide 1.419 -> 1.416, tablet 0.704 -> 0.691; no-edit baseline 2.8; an orthographic fallback without iris costs 0.81 / 0.91 / 1.46): the iris scale makes f / D independent of the FOV assumption, so no FOV estimation is needed.

**Where the warp falls short.** Per preset on the laptop camera (error of the warp / error of showing nothing): big edits are reproduced well (soft V-line 0.22-0.35, Thai trend 0.29-0.37, balanced profile 0.27-0.47) but eyes, lips and cheek volume only 0.65-0.8 (about a quarter to a third of the edit signal is missing). By region (face-on): brighter eyes: the eye boxes 4.4 vs 4.9 (the lids' opening cannot be reproduced by moving pixels: the eyeball and sclera that a larger opening would reveal are not in the source), fuller lips 2.1 vs 3.2, youthful volume (cheeks) 1.6 vs 2.0. Vertex displacement itself is faithful: applied vs intended within 4-10% (eye contour 0.56 vs 0.59 px), so what is missing there is revealed surface, a limit of any image warp, not tracking or geometry.

**A systematic scale bias, and what explains it.** Regressing applied on intended displacement per vertex gave a slope of 0.88 face-on (0.93 at 25 deg) with almost no spread: a uniform ~12% understatement. Diagnosed to the pose fit: for a pure 1 cm lateral shift the true mean image shift is 33.97 px (phone) and the warp gives 29.87 px; the affine fit's x-row scale is 31.83 against a y-row 33.56 and a true 33.86 (the affine model absorbs part of the perspective of a 3D face: -6% in x), and the per-vertex gain averages ~0.94. **Part of it was the oracle:** it drew the iris at the model-origin plane, ~4 cm behind where a real iris is, so the app's iris distance read the origin distance. With the iris at the eye plane (now the oracle's convention; the one marginal bad-pixel threshold moved 0.0025 -> 0.003 for the same warp) the average slope is 0.97 / 1.00 / 0.84 / 0.98 for the four cameras, so the real bias is a few percent, not 12.

**Tested fixes.** (a) Normalise the perspective gains over the rigid fit points instead of all vertices: +0.1 to +0.9% picture error: no gain. (b) A projective (pinhole) displacement, [f ex + (u - cx) ez] / (Z - ez) with f / Z from the iris size: slope 1.00 / 1.02 / 0.86 / 1.01, picture error -8.2% / -2.5% / -0.6% / -6.7% (phone / laptop / wide / tablet). The real tracker's iris diameter is steady (0.86% std over a pan / zoom sequence, 0.33% frame to frame), but eyes closed in a blink can collapse the iris points, which would shrink every displacement for a few frames, and I have no blink footage to test that. **Decision: not adopted** (note 36: -0.6% to -8% is not a clear win and it adds a failure mode that the affine path does not have). If real footage ever shows the understatement, the fix is ready in this note's recipe: use `assumedFocalPx` (63 deg), Z_i = D_iris - (depth_i - depth_eyeplane), smooth D over time with a median to survive blinks.

**What this means for "more accurate".** The warp reproduces large edits to within ~25-35% of the edit signal and small, surface-revealing edits (eyes, lips, cheek volume) to ~70%; the displayed size of an edit is within a few percent of the plan (not exaggerated, not understated). The residual is inherent to warping existing pixels. Next: the shading of the new surface (E) and expressions (F).


## 76. Accuracy pass 4: shading (E), expressions (F) and scan depth error (I) - all closed

**Shading (E).** `liveShadingOracle` already scores the shading ratio against the lit render of the edited face: it removes 10-35% of the remaining picture error (balanced profile on a phone 0.32 -> 0.21 grey) and its strength is near optimal (scaling the deviation by 0.5 / 1 / 1.5 / 2 / 3 gives 0.258 / 0.214 / 0.208 / 0.249 / 0.374). Natural edits change the shading by only 1-4% (max |ratio - 1| 0.013-0.039), so even a perfect lighting model could remove at most the ~0.2 grey levels left, against an edit signal of 1.8-2.8: nothing worth a more elaborate light model (order-2 spherical harmonics would model real rooms better than ambient + one Lambert light, but the oracle's own light is that model, so the oracle cannot show a gain; real footage could).

**Expressions (F).** The expression oracle builds its truth as `expressed + (edited - base)`: the edit added in model space, the same assumption the warp makes, so it cannot show whether an edit should follow the jaw as it rotates. Bounded analytically instead: a 4.5 cm mouth opening rotates the jaw ~15 deg; a chin / jaw edit of 3 mm (about 6.5 px at the phone camera) then points ~15 deg off, a misplacement of at most sin(15 deg) x 6.5 = 1.7 px at the worst vertex, ~0.5 px at the 1-2 cm of ordinary speech; the mouth-width and mouth-open limits already fade the edit above that (health limits, note 20). Not worth a jaw-local displacement frame.

**Scan depth error (I).** Built the edit engine from a scan whose z is perturbed by a smooth random field of 1.0 / 1.7 / 3.0 mm RMS (three fields, five presets, two cameras, two poses) and warped the true face's frames with it, scoring against the true edited render: picture error 0.770 with the exact scan vs 0.765 / 0.765 / 0.762 with the perturbed one (-0.6% / -0.6% / -1.0%, no-edit baseline 2.58). The picture does not depend on the scan's depth accuracy within 3 mm (the scan's measured 1.7 mm mean error, note 8): the displacement field and the landmark-fitted pose carry the result. **No reconstruction work is warranted for the mirror's accuracy.**

**Reveal (H)** is inherent to warping (note 75). **Candidate list is now exhausted with numbers**; every measurable link from the tracker to the picture is within a few percent of its floor. The one remaining risk the oracles cannot cover is generalisation: every measurement so far used one face (`demo-face-1`). Next: repeat the tracker and picture measurements on `demo-face-2` and look for a face-dependent failure.

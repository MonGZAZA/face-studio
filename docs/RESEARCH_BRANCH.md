# Branch `research/accuracy-noncommercial`

For the current paper-facing synthesis of measured results, negative findings,
and remaining validation requirements, see
[`RESEARCH_EXECUTIVE_SUMMARY.md`](RESEARCH_EXECUTIVE_SUMMARY.md).

**Never merge this branch into `main` and never deploy it.** It exists to find out how accurate the scan can get when data and models that forbid commercial use are allowed. Whatever it learns can only reach the product as (a) numbers the developer derived and is entitled to ship, or (b) a method re-done on data with commercial rights. Datasets and weights fetched for this branch stay out of git (`research-data/` is ignored) and must not be redistributed.

## What is here

- `src/research/meshIo.ts` reads OBJ and PLY scans (TrueDepth app exports, clinic 3D photography, research datasets) and guesses the unit.
- `src/research/register.ts` registers the app's 468-vertex face onto a dense scan (similarity ICP, then non-rigid ICP). Synthetic check: a scan of the known test face, shifted and turned 5 degrees, is matched to 1.5 mm mean vertex error without landmarks (nose 2.0 mm). That is mostly sliding along the surface, not depth. Landmark correspondences from the detector will tighten it.
- Tests in `src/research/register.test.ts`.

## What needs the developer (not done by Claude)

Accepting a dataset licence, creating an account, or downloading a file is the developer's decision. Candidates found in research (note 110), with what each needs:

| Source | Needs | Notes |
|---|---|---|
| LYHM / Headspace (York) | licence agreement signed by a university employee | about 1,500 head scans, OBJ, mostly European |
| FaceScape (NJU) | licence form emailed to the authors | 847 people x 20 expressions, probably mostly Chinese |
| BU-3DFE / 3DFAW (Binghamton) | request to the authors | 100 people, varied ancestry |
| iPhone TrueDepth capture of volunteers | consent form, an app that exports PLY/OBJ (Heges, Orch, ...) | the only source that matches the real phone and real Thai faces |
| Clinic Vectra / 3dMD scans | patient consent, clinic approval | also gives lips and chin |

Put downloaded scans under `research-data/` (ignored by git). Never put real faces in `public/` or in tests.

## Five-view nasal ratio baseline

The [full comparison and reproduction instructions](FIVE_VIEW_RATIO_RESULTS.md) cover the learned corrections, sparse reconstruction methods, and external reproduction attempts.

From the Face Studio directory in PowerShell, run:

```powershell
$env:FACE_STUDIO_RATIO_EVAL = '1'
npm run test -- src/research/fivePhotoRatio.run.test.ts --reporter=verbose
Remove-Item Env:FACE_STUDIO_RATIO_EVAL
```

The evaluator joins the five existing AST-Face detector caches by subject. Within each batch it picks the render closest to the target yaw and zero pitch. It requires all five detections, weights the frontal view by 1.5, and uses the known render distance for the current perspective fusion. The report at `research-data/ast-face-five-photo-ratio-baseline.json` records cache hashes and row indices so later methods can use the same inputs.

The reference is 3D nose width divided by inner-eye distance, measured at Face Studio's landmark indices on each registered AST-Face mesh. The run replays cached detections from shaded renders. It measures the geometry stage against registered vertices, with no independent anatomical annotations or real-phone capture.

## Next steps once scans exist

1. Run each scan through the app's own reconstruction (render or use the paired phone video) and through `registerCanonical`; compare nose, chin and lip depth per vertex.
2. Fit a small ridge regression from the reconstruction (landmarks, fused positions) to the registered-scan depth offsets; report the error before and after on held-out people.
3. Only if it clearly helps, re-derive the numbers on data with commercial rights, or ship the learned offsets as the developer's own derived coefficients (check each dataset's licence on derived models).

## Results so far (2026-12-05)

Data: AST-Face public tier (`ASTFace_Public.zip`, 1.47 GB, OSF `ym24q`, 98 East Asian adults, registered neutral meshes with unified topology, paper CC BY-NC-ND 4.0), kept in `research-data/` and not committed. Scale of the meshes is "normalised" (about a decimetre per unit); the registration solves scale, everything below is normalised by outer-eye-corner distance.

1. **Registration** (`astface.run.test.ts`): the canonical face lands on all 98 scans (0.15 mm mean distance to the scan surface; this proves the vertices sit on the surface, not that each one is on the right anatomical spot).
2. **The generic face is not an East Asian average.** Nose tip ahead of the alar base 19.8 +- 2.5 mm (generic face 27.4 mm); lower lip ahead of the nose base -0.7 +- 2.3 mm (generic -5.2); chin ahead of the lower lip -15.3 +- 4.1 mm (generic -12.7). The generic nose is about 3 standard deviations too projecting. The 19.8 mm agrees with the 2025 Mahidol Thai figure for women (19.8 mm, snippet, definition may differ).
3. **A population-mean prior beats the generic face** (`priorShift.run.test.ts`, leave-one-out on 24 held-out real faces, detector depth set to the generic face's depth, 0.8 px landmark noise; mean absolute depth error in mm, generic prior -> mean prior):

| Scan | mean vertex | nose | chin | lip |
|---|---|---|---|---|
| front only | 2.88 -> 1.89 | 6.62 -> 3.37 | 5.20 -> 3.61 | 4.16 -> 2.40 |
| 3 views +-30 | 1.66 -> 1.27 | 2.95 -> 1.90 | 1.28 -> 1.19 | 1.41 -> 1.05 |
| full arc | 1.41 -> 1.20 | 2.60 -> 2.00 | 1.20 -> 1.13 | 1.44 -> 1.19 |

Caveats: the faces are Chinese, not Thai; the mean comes from the same population as the held-out faces; the detector bias is modelled as "depth equals the generic face", the real bias is unmeasured; the AST-Face licence is non-commercial and no-derivatives, so shipping a mean derived from it needs a licence check (or a mean from data with commercial rights, e.g. Thai scans from the clinic).

### PCA shape model on top of the mean prior: mostly not worth it (10 held-out faces, mm)

`shapeModel.ts` (PCA of the other 97 registered faces) and `shapeFit.run.test.ts`: fuse with the population-mean prior, then fit the fused face into the model (ridge, depth down-weighted), optionally changing only depth.

- Front-only scans: nose depth error 3.4 -> 1.9-2.3 mm in the best settings (z weight 0.03-0.1), chin 2.5 -> 2.1-2.6 (no gain), lip 2.8 -> 2.2.
- 3-view and full-arc scans: no gain or worse (vertex error 1.2 -> 1.4-1.8 mm; chin 1.0 -> 1.3-2.6; lip 1.2 -> 1.6-2.4). With 97 training faces the model cannot represent a new face to better than about 1.7 mm, so it hurts whenever the views already carry the shape.
- Verdict: keep the mean prior only. The PCA fit is a candidate for front-only / single-photo scans (nose only), to revisit with more training faces (Thai scans).

### FaceVerse v1 (East Asian 3DMM): downloaded, not used

`faceverse_v1.zip` (687,551,225 bytes, public Google Drive link from https://github.com/LizhenWangT/FaceVerse, code BSD-2-Clause, data licence not stated) holds `faceverse_base_v1.npy` (a pickled dict, read with a restricted unpickler that only allows numpy arrays, `python -I`): mean shape 28,632 vertices, identity basis 150 components, expression basis 74. Idea: sample identities, register the generic face onto each, and get hundreds more East Asian training faces and an independent check of the AST-Face finding. Not done: the mesh's axis conventions and unit are undocumented, and four axis-flip attempts gave inconsistent registrations (nose 6 to 17 mm, only 340-424 of 468 vertices matched), so no number from it is trustworthy. Needs the FaceVerse code (its renderer fixes the conventions) or a landmark list (keypoints index list) to start the registration correctly.

### Profile silhouette fit on real shapes: neutral at best (12 real faces, full-arc fusion, perfect masks, known camera distance, mm)

`silhouetteReal.run.test.ts`: masks rendered from the true registered face at +-38 and +-45 degrees (so mask quality, hair and background are not tested), `refineWithSilhouettes` applied to the fused face.

| | vertex | nose | chin | lip |
|---|---|---|---|---|
| generic prior, fusion only | 1.50 | 2.72 | 0.94 | 0.99 |
| generic prior + silhouette fit (guard off) | 1.51 | 2.83 | 1.59 | 1.18 |
| mean prior, fusion only | 1.28 | 2.09 | 1.00 | 0.83 |
| mean prior + silhouette fit (guard off) | 1.30 | 2.23 | 1.57 | 0.93 |

With the perspective guard on (the shipped default) the fit applies 0.00 mm in these runs. So on real face shapes the fit either does nothing (guard) or makes chin and nose slightly worse. The synthetic tests that pass (note 109 era) use a canonical face with a bump added; real shapes differ in ways the outline walk does not handle (far cheek at chin height, bridge vs outline). Possible causes not separated: the frame of my renderer vs the fused pose (small rotation / offset), the outline rule itself. Consequence: do not count on the fit for accuracy; the population prior is the measured gain.

### The app's reference ranges against 98 real East Asian faces (`metricsReal.run.test.ts`)

The Analysis tab's metrics computed on the registered scans (profile angles use the app's calibration, which puts the generic face at the middle of each range). Share of these faces the app would call "below / above typical":

| Metric | Mean +- SD | App range | Below / above |
|---|---|---|---|
| Nose width / inner-eye distance | 1.06 +- 0.05 | 0.90-1.15 | 0% / 6% |
| Mouth width / nose width | 1.26 +- 0.07 | 1.35-1.65 | 94% / 0% |
| Eye width / inner-eye distance | 0.74 +- 0.03 | 0.80-1.10 | 97% / 0% |
| Middle third / lower third | 0.99 +- 0.06 | 0.90-1.10 | 7% / 1% |
| Upper lip / lips-to-chin | 0.55 +- 0.05 | 0.42-0.58 | 1% / 30% |
| Nose-lip angle | 87.6 +- 8.6 deg | 88-108 | 57% / 2% |
| Forehead-nose angle | 126.0 +- 7.4 deg | 115-140 | 6% / 3% |
| Goode ratio | 0.44 +- 0.05 | 0.55-0.60 | 99% / 0% |
| Lower lip to E-line | +3.5 +- 3.0 mm | -4 to +1 | 0% / 81% |

Caveats: n = 98, Chinese not Thai; the registration smooths and slides, so single-vertex measures such as the nose-lip angle and Goode carry registration error of unknown size; the ranges are Western / mixed literature ranges. Even so, for a Southeast or East Asian clinic the app would label most people "outside typical" on four metrics (mouth/nose, eye width, Goode, E-line), which is a population mismatch, not a finding about the person. The Thai-specific figures found earlier (note 110) point the same way for the forehead-nose angle. To do before it matters: population-specific ranges from Thai data (clinic scans), and in the meantime wording on those four metrics that says the reference may not suit the person's ethnicity.

### Trained depth correction on all 98 scans (`learnGen.run.test.ts`, `learnFit.run.test.ts`)

Training data: every registered face rendered through the synthetic phone camera 3 times per scan type (front only / 3 views / full arc), landmark noise 0.5-1.3 px, view angles jittered by +-2 degrees, detector depth set to the generic face's depth, fused with the population-mean prior: 294 fused faces per scan type. Model: PCA basis (30 components) of the training people's true faces; ridge regression from the fused face's scores to the true face's scores (plus an intercept); the part of the fused face outside the basis is kept as it is. Cross-validated by PERSON (7 folds, the held-out people are in neither the basis nor the regression). Mean absolute error, mm:

| Scan | | vertex | nose | chin | lip |
|---|---|---|---|---|---|
| front only | fusion only | 1.82 | 3.01 | 3.32 | 2.34 |
| front only | learned (lambda 0.3) | 1.81 | 2.50 | 1.88 | 2.36 |
| 3 views | fusion only | 1.16 | 1.80 | 1.13 | 1.04 |
| 3 views | learned | 1.24 | 2.26 | 1.03 | 1.84 |
| full arc | fusion only | 1.11 | 1.95 | 1.10 | 1.08 |
| full arc | learned | 1.16 | 2.21 | 0.93 | 1.87 |

Verdict: worth it only for front-only (single-photo) scans, mainly the chin (3.3 -> 1.9 mm) and a little the nose (3.0 -> 2.5 mm); no gain on the lip, and it makes the nose and lip worse whenever there are several views (the views already carry the shape and 98 people cannot describe a new face closely). Final front-only model trained on all 98 people: `research-data/ast-face/model_front_k30.f32` (mean, 30 components, 30 x 31 weights; derived from non-commercial data, not committed).

Big caveat: the training assumes the detector's depth equals the generic face's depth. The real detector's bias is unmeasured, so the real gain may be smaller or larger. Data not used: the 10 HSRD-100 full-body scans (CC BY 4.0, commercially usable, but only 10 people and the face is a small part of a body mesh) and FaceVerse (conventions unresolved).

### Three numbers are enough for most of the gain (`normPrior.run.test.ts`, 20 held-out real faces, mm)

A prior that is the generic face with only nose-tip, lower-lip and chin depth moved (smooth bumps) to three target numbers (here the AST means: nose tip ahead of the alar base 21.0, chin behind lower lip -17.0, lip behind nose base -1.7) versus the generic prior and the full 98-face mean (leave-one-out):

| Scan | Prior | vertex | nose | chin | lip |
|---|---|---|---|---|---|
| front only | generic | 2.86 | 6.08 | 5.24 | 3.80 |
| front only | three numbers | 2.63 | 2.65 | 3.32 | 2.51 |
| front only | full mean | 1.83 | 2.58 | 3.48 | 2.47 |
| 3 views | generic | 1.59 | 2.80 | 1.11 | 1.27 |
| 3 views | three numbers | 1.51 | 2.06 | 0.95 | 1.30 |
| 3 views | full mean | 1.18 | 1.76 | 0.99 | 0.96 |

The three numbers capture nearly all of the nose, chin and lip gain for single-photo scans (the full mean mainly wins on overall vertex error). Those numbers are the kind of figure that open anthropometric literature gives (with SD), so this is a route to a commercially clean prior: set the three targets from published Thai norms instead of licensed scans. Upper-bound caveat: the targets here come from the same population as the held-out faces; literature numbers carry their own definition and sampling differences.

### Thai 3D norms: abstract read (2026-12-05)

Read in the browser pane (Mahidol repository, https://repository.li.mahidol.ac.th/handle/123456789/112157, DOI 10.1097/SCS.0000000000011936): Pongsri et al., "Quantitative Analysis of Sexual Dimorphism in Three-Dimensional Facial Anthropometry in Contemporary Thai Population", J Craniofac Surg 2025, 40 healthy adults (20 men, 20 women, 18-45 years, mean 28.6), Vectra XT 3D. Abstract values, men / women: nose length 43.7 / 37.9 mm, tip projection 23.9 / 19.8 mm, glabellar angle 146.8 / 150.9 deg, nasofrontal angle 137.1 / 142.6 deg, columella-labial angle 104.6 / 109.6 deg, upper lip 26.0 / 23.9 mm. So the earlier snippet figures are confirmed as printed in the abstract. Still unknown: the paper definition of "tip projection" (the full text was not available), so comparing it with the AST "nose tip ahead of the alar base 19.8 mm" is suggestive only, and n = 20 per sex gives no SD in the abstract. No Thai norms for lip or chin depth were found in readable form; the Khon Kaen and Chulalongkorn cephalometric papers and the Malay 3D paper (n = 109) are the leads to read next.

Malay 3D paper (Al-Khatib et al., Cleft Palate Craniofac J 2012;49(4):463-471, 276 Malays, 25 nose and lip distances, DOI 10.1597/11-151): the repository page shows the abstract only, no numbers; the tables need the full text. Chinese young adults 3D norms (HKU) and the Thai cephalometric norms were not readable either. Still no readable Thai lip or chin depth norm.

Search result (2026-12-05, standard web search over PMC / Thai-Jo / ThaiScience; values seen as snippets, not verified): the Khon Kaen article is also readable at https://he01.tci-thaijo.org/index.php/KDJ/article/download/241633/166001/ ; a Thai cephalometric table gave upper lip to E-line -1.8 +- 2.0 mm overall (women -2.2 +- 2.1, men -1.5 +- 1.9) and Pg-Pg prime 11.8 +- 1.7 mm. A Thai case report cites a normal female nasolabial angle 91 +- 7.98 deg (secondary citation). Goode 0.55-0.6 normal, below 0.67 inadequate (Asian rhinoplasty review, PMC4656173, not Thai-specific). Other leads: Thai nasolabial esthetic evaluation (https://www.thaiscience.info/Journals/Article/JMAT/10988897.pdf), PMC4656173 (Asian nasal anthropometry). None is a Thai photographic or 3D norm for lip and chin depth with a definition we can match to the generic face, so the three-number prior is still not set from literature.

### Thai cephalometric numbers read from the paper PDF, and a prior set from them (`thaiTargets.run.test.ts`)

Source (read in full, Table 3): Sutthiprapaporn et al., Khon Kaen Dent J 2020;23(2):31-4, 200 Thai adults (100 M, 100 F, 18-37) with pleasing profiles after orthodontic treatment, lateral cephalograms. Overall mean +- SD: nasolabial angle 99.9 +- 7.5 deg; upper lip to E-line -1.8 +- 2.0 mm; lower lip to E-line +0.5 +- 2.3 mm (M 0.2, F 0.9); nose projection (Pn to SnV) 13.1 +- 4.3 mm (M 14.8, F 11.5); lower lip to SnV 1.4 +- 3.1; soft-tissue pogonion to SnV -3.8 +- 5.1 mm. A treated "pleasing" sample, so a target, not a population norm.

Measured on the 98 AST scans with the same kind of definition (depth of the point minus depth of the subnasale, mm): nose 12.9 +- 2.1 (generic face 15.3; Thai 13.1), lower lip -1.7 +- 2.6 (generic -5.2; Thai +1.4), chin -8.7 +- 4.4 (generic -8.8; Thai -3.8).

**Correction of an earlier statement:** "the generic nose is 7.5 mm too projecting" used nose tip ahead of the alar base; by the subnasale definition used in cephalometry it is only about 2.4 mm too projecting. The size of the generic face's error depends on the definition, so literature numbers must be matched to a definition before they set a prior.

Prior from the Thai numbers (generic face with nose tip, lower lip and chin depth moved to 13.1 / 1.4 / -3.8), 20 held-out real faces, mean absolute depth error in mm:

| Scan | Prior | vertex | nose | chin | lip |
|---|---|---|---|---|---|
| front only | generic | 2.85 | 1.95 | 3.06 | 3.80 |
| front only | Thai numbers | 2.76 | 1.22 | 5.07 | 2.31 |
| front only | AST mean numbers | 2.63 | 1.21 | 3.01 | 2.52 |
| front only | full AST mean | 1.83 | 1.24 | 3.09 | 2.48 |
| 3 views | generic | 1.59 | 0.76 | 1.10 | 1.35 |
| 3 views | Thai numbers | 1.55 | 0.58 | 1.09 | 0.94 |
| 3 views | AST mean numbers | 1.52 | 0.59 | 1.40 | 1.44 |
| 3 views | full AST mean | 1.18 | 0.70 | 1.10 | 1.00 |

Reading: published Thai numbers set the nose and lower-lip depth as well as the AST means do (front only: nose 1.95 -> 1.22, lip 3.80 -> 2.31; 3 views: nose 0.76 -> 0.58, lip 1.35 -> 0.94), which gives a licence-clean route for those two. The Thai chin number (-3.8) is 5 mm more forward than the AST faces and makes the chin worse (3.06 -> 5.07): a pleasing-profile sample after treatment is not these faces, and the cephalogram chin point differs from the mesh chin. Leave the chin at the generic value until a matched figure exists.

### Does the Thai-number prior survive an accurate detector? (same test, mm; "biased" = detector depth equals the generic face; "unbiased" = true depth + 0.4 px noise)

| Scan | Prior | biased nose / lip | unbiased nose / lip |
|---|---|---|---|
| front only | generic | 1.95 / 3.80 | 1.00 / 2.51 |
| front only | Thai lip only (Li-Sn +1.4) | 1.91 / 2.40 | 0.98 / 2.19 |
| front only | Thai nose + lip (13.1, +1.4) | 1.22 / 2.31 | 1.22 / 2.01 |
| 3 views | generic | 0.76 / 1.35 | 0.50 / 0.60 |
| 3 views | Thai lip only | 0.71 / 0.70 | 0.51 / 0.72 |
| 3 views | Thai nose + lip | 0.59 / 0.98 | 0.69 / 0.53 |

The Thai chin number hurts in both cases (front only 1.90 -> 3.68 unbiased), so it is not used. Lip only is nearly free of risk (large gain when the detector is biased, a loss of 0.1 mm at most when it is not). Nose + lip gains 0.7 mm on the nose when the detector is biased and loses 0.2 mm when it is not. Because the real detector's bias on real phone faces is unmeasured, nothing is shipped to `main` yet; the decision hinges on measuring that bias (real captures with a 3D scan of the same person).

### HSRD-100 on Hugging Face has no scan files (checked 2026-12-05)

The dataset (digitalrealitylab/HSRD-100, CC BY 4.0, every person marked licence "Commercial", two Asian people HSR0081 and HSR0028) lists LOD0/LOD1/LOD2 zips, but each file is a 41-byte placeholder ("Placeholder for HSR0081-Body-074-LOD1.zip"); the real scans are not hosted there (the dataset README points to humanscanrepository.com). Nothing to download. If real textured photogrammetry scans with a commercial licence can be obtained there, they would let us render real photos, run the real MediaPipe detector and measure its actual depth bias, which is the missing number for the prior decision above.

HumanScanRepository (https://humanscanrepository.com): 304 people, 50+ poses each, 16K textures, a "Faces (FACS)" library, four "Free Download" sample scans on the home page (HSR0056-Body-039, HSR0018-Body-070, HSR0015-Body-029, HSR0022-Body-075; none of them Asian), full scans for sale at EUR 29.75 each, and an Asian male (HSR0199, 26) dataset page. Whether the free samples need an account or a licence click-through was not tested; creating an account or buying a scan is the developer's decision, not done here.

HumanScanRepository free samples (https://humanscanrepository.com/free-3d-human-models/): six full-body photogrammetry scans (HSR0152-Body-090, HSR0056-Body-039, HSR0044-Body-010, HSR0022-Body-075, HSR0018-Body-070, HSR0015-Body-029), "free to use for both personal and commercial work" with credit, no resale or redistribution of the models or derivatives. Each "Free Download" button is a shop add-to-cart link (a EUR 0 checkout), so getting a file means filling a checkout form (name, e-mail), which is a personal-data step left to the developer. Only HSR0015 (Hispanic, 23, F) is known from the HSRD-100 manifest; the others' ethnicity was not checked. These would be the first commercially usable, textured real scans, enough to render real photos and measure the real detector's depth bias on a few faces.

HumanScanRepository Faces library (https://humanscanrepository.com/faces/): about 11 pages of face and head scans (HSR0296 to HSR0308 series, "Face" and "Head" items) at EUR 35 each, no free ones seen; buying is the developer's decision. A face-only scan with texture is the best fit for the detector-bias measurement because the whole scan resolution goes into the face.

### The real detector's depth against real face shapes (`research-detector.html`, `src/research/detectorBias.ts`, 2026-12-05)

Method: 24 of the registered AST-Face shapes are drawn as a shaded skin-coloured mesh (eyes, brows, lips coloured; frontal, camera 35 cm, 45 degree field of view) in the dev browser, the app's own MediaPipe FaceLandmarker (CPU, IMAGE mode, the shipped `face_landmarker.task`) runs on each picture, and nose / chin / lip depth ratios (depth difference over the outer eye-corner distance, same definitions as above) from the detector's landmarks are compared with the true shapes. The faces are real shapes but the pictures are synthetic (no skin texture, no photographic shading), so the detector may behave differently on real photos.

Result (24 of 24 detected):

| Measure | Truth (mean +- SD) | Detector (mean +- SD) | Slope detector on truth | Correlation |
|---|---|---|---|---|
| Nose tip ahead of alar base / eye width | 0.223 +- 0.035 | 0.341 +- 0.005 | 0.01 | 0.07 |
| Chin ahead of lower lip / eye width | -0.188 +- 0.042 | -0.221 +- 0.013 | 0.19 | 0.61 |
| Lower lip ahead of nose base / eye width | -0.011 +- 0.021 | -0.114 +- 0.012 | -0.18 | -0.34 |

The detector's nose depth is almost constant (SD 0.005 against a true SD of 0.035) and unrelated to the real nose (slope 0.01): on these pictures it reports the same nose for every face, about 50% more projecting than these faces really are. Chin depth carries a little signal (slope 0.19), lip depth none. This supports the assumption used in all the "biased detector" experiments above (detector depth is close to the generic face's depth) and means that on a frontal view nose depth cannot be read from the detector at all, so the prior decides it. It still needs checking on real photographs (real faces with a scan, see the HumanScanRepository notes).

#### The detector regresses widths too (same page, 40 faces, ratios to the outer eye-corner distance)

| Measure | Truth (mean +- SD) | Detector (mean +- SD) | Slope | Correlation |
|---|---|---|---|---|
| nose width (alar to alar) | 0.431 +- 0.023 | 0.506 +- 0.014 | 0.29 | 0.47 |
| mouth width | 0.544 +- 0.015 | 0.651 +- 0.016 | 0.58 | 0.56 |
| face width (234 to 454) | 1.713 +- 0.049 | 1.567 +- 0.030 | 0.48 | 0.79 |
| jaw width | 1.301 +- 0.047 | 1.256 +- 0.040 | 0.75 | 0.88 |
| nose length (168 to 2) | 0.546 +- 0.021 | 0.534 +- 0.027 | 0.91 | 0.70 |
| lower third (2 to 152) | 0.758 +- 0.029 | 0.816 +- 0.034 | 0.83 | 0.71 |
| nose depth | 0.231 +- 0.030 | 0.340 +- 0.004 | -0.01 | -0.07 |
| chin depth | -0.183 +- 0.042 | -0.220 +- 0.014 | 0.12 | 0.36 |
| lip depth | -0.022 +- 0.024 | -0.113 +- 0.010 | -0.22 | -0.53 |

So on these pictures the detector shrinks the real differences between people for nose width (slope 0.29), mouth width (0.58) and face width (0.48), not only for depth. Heights and lengths follow the truth much better (0.8 to 0.9). This contradicts the earlier reading that frontal ratios from the detector are good: that check used a test truth built from the generic mesh itself, which cannot show this. Caveat as before: synthetic pictures (no skin texture); the app's alar/inner-eye ratio and mouth/nose ratio would be mostly the average face if this holds on photos.

### Frozen dense-model benchmark and statistical audit (2026-12-19)

The official UVFaceFusion and VGGTFace programs were run on the same frozen
five-photo AST-Face manifest: 97 subjects, 485 images, zero missing outputs and
zero inference errors for both models. Raw MAPE was 6.56% for UVFaceFusion and
27.15% for VGGTFace. On the 96-subject intersection with the exact-frame Face
Studio replay, paired bootstrap MAPE changes versus Face Studio were -7.65 pp
([-9.13, -6.14]) and +13.13 pp ([+10.57, +16.03]) respectively. Training-fold
calibration gave 3.21% for UVFaceFusion, with a -11.00 pp interval
([-12.03, -9.95]); VGGTFace calibration gave 10.49%, but its interval crossed
zero (-7.67, +1.34 pp).

The audit is reproducible with `research/statistical_benchmark_report.py` and
stored in `research-data/dense-benchmark/statistical-report.json`. These are
AST-Face results only; the Pan Shot transfer run remains the domain-shift test,
where calibrated UVFaceFusion scored 22.79% versus 16.34% for the original
Face Studio pipeline.

### A correction trained on the real detector's output (`detectorLearn.run.test.ts`; samples from `research-detector.html?export=1`, `research/receiver.mjs`)

Data: 490 detector outputs (98 real shapes x 5 random poses +-12 deg yaw / +-6 deg pitch, light directions and 4 skin tones, shaded renders; the app's MediaPipe FaceLandmarker, CPU). Each output is aligned onto the generic face with a similarity on the rigid landmarks, projected on a 30-component PCA basis of the TRAINING people's true shapes, and mapped to the true shape's scores by ridge regression. Cross-validated by person (7 folds; held-out people are in neither the basis nor the regression). Mean absolute error in mm (widths and depths measured as before; the truth is the registered scan):

| | vertex | nose depth | lip depth | chin depth | nose width | mouth width | face width | nose length |
|---|---|---|---|---|---|---|---|---|
| detector, aligned, as it comes | 5.20 | 5.00 | 7.73 | 9.25 | 4.32 | 7.18 | 21.41 | 3.25 |
| training-mean face (no detector) | 1.92 | 1.70 | 2.12 | 3.41 | 1.61 | 1.08 | 3.42 | 1.38 |
| learned correction (lambda 1) | 1.61 | 1.53 | 1.77 | 2.78 | 1.41 | 0.77 | 1.74 | 1.08 |

The learned correction beats both the raw detector and the mean face on every measure (against the mean: vertex -16%, nose depth -10%, lip -17%, chin -18%, nose width -12%, mouth width -29%, face width -49%, nose length -22%), so the detector's output does carry some real individual information once it is mapped through a model of real shapes; most of the gain over the raw detector comes from replacing its average-face bias. Keeping a share of the detector's own deviation outside the basis made things worse (vertex 2.5), so the subspace-only version is the one to keep. Caveats: synthetic pictures (flat shading, 468-vertex mesh, no texture), single frontal-ish view, 98 people from one population, trained and tested on the same kind of images; no number here predicts the error on real phone photographs.

#### Does the learned correction survive a different picture style? (same folds; second export with `shift=1`: camera 48 cm instead of 35, 38 instead of 45 degree field of view, glossier material, mottled skin; 294 samples, never used for training)

| Measure (mm) | detector, aligned | training mean face | learned, same style | learned, shifted style (lambda 1 / 10) |
|---|---|---|---|---|
| vertex | 4.90 | 1.92 | 1.61 | 1.88 / 1.83 |
| nose depth | 5.07 | 1.70 | 1.53 | 1.65 / 1.70 |
| lip depth | 6.87 | 2.12 | 1.77 | 2.00 / 1.92 |
| chin depth | 8.30 | 3.41 | 2.78 | 3.04 / 3.00 |
| nose width | 3.88 | 1.61 | 1.41 | 1.58 / 1.57 |
| mouth width | 6.61 | 1.08 | 0.77 | 0.92 / 0.92 |
| face width | 18.22 | 3.42 | 1.74 | 3.32 / 3.30 |

After a change of picture style the gain over simply using the training-mean face mostly disappears (vertex 1.92 -> 1.83-1.88; face width 3.42 -> 3.3; nose depth equal), while the raw detector stays 2.5 to 5 times worse than the mean face in both styles. So what generalises is "do not trust this detector's individual depth and widths; use a population shape"; the extra information the regression pulled out of the detector output is mostly specific to the picture style it was trained on. Practical reading: the population-mean (or a literature-based) prior is the robust part; a trained correction only helps if it is trained on real photographs from the app's own capture.

#### The same ratios on the two public demo photographs (`research-detector.html?photos=1`, no truth available)

| Photo (1024 x 1024) | nose depth | chin depth | lip depth | nose width | mouth width | face width | nose length | lower third | jaw width |
|---|---|---|---|---|---|---|---|---|---|
| demo-face-1.jpg | 0.334 | -0.136 | -0.146 | 0.503 | 0.770 | 1.526 | 0.532 | 0.850 | 1.209 |
| demo-face-2.jpg | 0.330 | -0.265 | -0.113 | 0.449 | 0.610 | 1.420 | 0.550 | 0.596 | 1.118 |
| shaded-mesh renders (40 faces), mean +- SD | 0.340 +- 0.004 | -0.220 +- 0.014 | -0.113 +- 0.010 | 0.506 +- 0.014 | 0.651 +- 0.016 | 1.567 +- 0.030 | 0.534 +- 0.027 | 0.816 +- 0.034 | 1.256 +- 0.040 |

On two real photographs the detector's nose depth is 0.334 and 0.330, inside the 0.340 +- 0.004 band it gives for 40 different real face shapes drawn as shaded meshes, while the other measures differ clearly between the two photos (chin depth -0.136 against -0.265, lower third 0.850 against 0.596, mouth width 0.770 against 0.610). So the "almost constant nose depth" behaviour is not an artefact of the synthetic pictures: it shows on photographs too (n = 2, no truth, the two photos are AI-generated public faces). Nose projection is not something this detector reports about the person.

### The product's own fusion on real detector outputs: turned views do not recover the nose (`detectorFuse.run.test.ts`, `detectorYaw.run.test.ts`)

Per face: one near-frontal sample, one yaw +35 and one yaw -35 sample (the app's MediaPipe on shaded renders, camera 35 cm; 98 real shapes), turned back into normalised landmarks and fused with `fuseShape` (camera distance known). Compared with the registered true shape (mm; slope and correlation of fused against true across the 98 people):

| Fusion | vertex | nose depth slope (corr), error | lip slope (corr) | chin slope (corr) | nose width slope | face width slope |
|---|---|---|---|---|---|---|
| 3 views, generic prior | 4.09 | 0.02 (0.12), 1.69 | 0.09 (0.25) | 0.21 (0.60) | 0.30 | 0.53 |
| 3 views, mean prior (leave-one-out) | 3.87 | 0.02 (0.13), 1.71 | 0.08 (0.23) | 0.20 (0.61) | 0.30 | 0.53 |
| front only, generic prior | 4.45 | -0.00 (-0.01), 4.21 | -0.09 (-0.39) | -0.04 (-0.26) | 0.35 | 0.66 |
| front only, mean prior (LOO) | 3.75 | -0.01 (-0.07), 2.97 | -0.10 (-0.41) | -0.05 (-0.34) | 0.35 | 0.68 |

Per view, aligned detector landmarks against truth at yaw 35 +-4 degrees: nose depth slope 0.03 (correlation 0.17), lip -0.02, chin 0.02, nose width 0.11 (frontal: 0.01, -0.22, -0.12, 0.28), so a turned head does not make the detector's depth follow the person.

Consequence: with the real detector the fused nose carries essentially no individual information even from a 3-view +-35 degree scan (slope 0.02): the multi-view "recovers 77 to 100% of the nose" results earlier in this file and in main's note 108 assumed landmarks that are the exact projection of the true face, which the detector does not give (its x and y are also pulled toward the average face, widths slope 0.3). Mean vertex error with the real detector is 3.9 to 4.5 mm, three times the 1.2 to 1.6 mm of the perfect-landmark simulations. What is left for nose depth: the prior (mean or literature numbers), the side-outline fit (image evidence that does not pass through the detector, untested here against real masks), a depth sensor, or real captures. Caveat as always: synthetic pictures, and the two real photos only confirm the constant nose depth.

### The outline fit on top of the real-detector fusion changes almost nothing (`detectorSilhouette.run.test.ts`, 98 faces, perfect masks, fusion sims and camera distance as in the product, mm)

| | vertex | nose | lip | chin | mean largest correction |
|---|---|---|---|---|---|
| fusion only | 4.09 | 1.69 | 2.42 | 3.28 | - |
| outline fit, guard on (shipped) | 4.09 | 1.69 | 2.42 | 3.28 | 0.00 mm |
| outline fit, guard off | 4.09 | 1.69 | 2.42 | 3.26 | 0.21 mm |

Even where the fused nose carries no individual information (slope 0.02) and the masks are perfect, `refineWithSilhouettes` applies nothing (0.00 mm with the guard, 0.21 mm without). Not diagnosed yet: candidates are the outline walk rejecting the evidence (profile vertex not on the projected outline, disagreement between the two sides, caps), or a frame mismatch between my masks and the fusion sims. Until that is understood, nothing in the shipped pipeline supplies individual nose depth except the prior.

#### Why the outline fit did nothing, and what it does with near-profile views (`ANG=60 detectorSilhouette.run.test.ts`; debug reasons from `refineWithSilhouettes`)

At +-35 degrees 4,578 of about 5,000 profile-vertex readings were rejected with "outline is off-midline": at that angle the outline at nose height is the far cheek or brow, not the nose, and the fit is built for views of 50 to 72 degrees (the scan's optional y5 bins). With frontal + yaw +-60 samples (detector failed on about 7% of the faces at that angle, 97 faces used), perfect masks, fusion sims and known camera distance:

| | vertex | nose | lip | chin | mean largest correction |
|---|---|---|---|---|---|
| fusion only | 3.93 | 1.69 | 2.35 | 3.21 | - |
| outline fit, guard on (shipped) | 3.92 | 1.62 | 2.34 | 3.14 | 0.98 mm |
| outline fit, guard off | 3.92 | 1.77 | 2.48 | 3.08 | 2.70 mm |

The fit now runs (3,122 accepted readings, 25 "too far", 78 "no clear edge") but its readings are noise around zero: mean +0.04 mm, mean absolute 2.58 mm, and applying them does not improve the nose (1.69 -> 1.62 with the guard, 1.77 without). A plausible cause, not tested: the fusion's pose for a 60 degree view comes from landmarks the detector pulls toward the average face, so the sims place the model a few degrees and a few pixels off, and a pose error of that size reads as millimetres of depth. If so the outline would only help with a pose from a source that does not use the face landmarks (the phone's own head tracking, or an iterative pose-and-outline fit).

#### Is pose error the cause? (`TRUEPOSE=1 ANG=60`, view poses from fusing the TRUE landmarks instead of the detector's, applied to the detector-fused shape)

| | vertex | nose | lip | chin | mean largest correction |
|---|---|---|---|---|---|
| fusion only | 3.93 | 1.69 | 2.35 | 3.21 | - |
| outline fit, guard on | 3.83 | 2.22 | 3.26 | 3.57 | 4.37 mm |
| outline fit, guard off | 3.83 | 3.02 | 4.14 | 4.46 | 5.00 mm |

With accurate poses the fit applies bigger corrections and makes nose, lip and chin worse; accepted readings average -2.02 mm (mean absolute 3.34), a systematic pull backward, not noise. So pose error alone does not explain the failure, and the test is confounded: the sims come from a different fusion than the shape they are applied to, so a few tenths of a millimetre of depth offset between the two gauges would show up as a constant bias; and the earlier perfect-landmark test on real shapes (guard off: chin 0.94 -> 1.59) already showed the walk itself is not neutral on real shapes. Open: a consistent test (shape and sims from the same fusion, with the fused shape deliberately perturbed) would separate frame bias from a bias in the outline walk.

#### A consistent test of the outline fit (`PERTURB=1 TRUEPOSE=1`): model = fusion of the TRUE landmarks (so shape and sims are consistent) with nose +3 mm, lower lip -3 mm, chin +3 mm; perfect masks; 97 faces, mm

| Views | | vertex | nose | lip | chin | readings accepted, mean |dz| |
|---|---|---|---|---|---|---|
| +-60 | perturbed model | 1.03 | 1.21 | 4.78 | 0.90 | - |
| +-60 | outline fit, guard on | 0.92 | 0.87 | 3.93 | 2.03 | 3,771 readings, 2.64 mm |
| +-60 | outline fit, guard off | 0.92 | 1.88 | 3.91 | 3.16 | |
| +-35 | perturbed model | 1.00 | 1.41 | 4.90 | 0.92 | - |
| +-35 | outline fit, guard on | 1.00 | 1.41 | 4.90 | 0.92 | 381 readings (4,600 rejected off-midline) |

With shape and sims consistent and everything else perfect, the fit at +-60 degrees repairs part of the nose error (1.21 -> 0.87) and a little of the lip (4.78 -> 3.93) but spoils the chin (0.90 -> 2.03; guard off: 3.16), and its individual readings scatter by about 2.6 mm; at +-35 it does nothing. So the outline walk is a weak, noisy instrument even in ideal conditions (two sides of the mesh outline, perspective, a 468-vertex mesh as the mask), and in the shipped pipeline (poses from the detector) it applies about 1 mm of mostly noise. It should not be counted on for nose depth; a depth sensor or real photographs with a scan are still the way to a measurable gain.

### Depth Anything V2 Small on the shaded renders (`research-detector.html?depth=1`, transformers.js 3.7.6 from jsDelivr, `onnx-community/depth-anything-v2-small`, q8, wasm; 30 real shapes, frontal)

The one permissively licensed single-image depth model found (Apache-2.0, browser build): its relative depth map sampled at the nose tip, alar base, chin and lower lip, nose protrusion normalised by the tip-to-cheek depth step, against the true nose projection / eye width across the 30 faces: nose slope -0.09, correlation -0.05; chin slope -0.26, correlation -0.09. It carries no information about the individual differences in nose or chin projection (true spread about 2 mm of nose projection and 4 mm of chin), as expected from a model trained to give scene depth, not millimetres of face relief. Not a route to nose depth; the shading-only pictures may handicap it, but nothing suggests a photograph would give a different answer at this scale.

### Training on several picture styles does not help on a new one (`detectorLearn2.run.test.ts`; styles A: 35 cm / 45 deg / matte, B: 48 cm / 38 deg / glossy and mottled, C: 28 cm / 58 deg / mid-gloss on a dark background; 7-fold by person, test on C only, mean absolute error mm)

| | vertex | nose | lip | chin | nose width | mouth width | face width |
|---|---|---|---|---|---|---|---|
| detector, aligned | 5.30 | 4.74 | 7.00 | 8.50 | 4.41 | 7.67 | 23.5 |
| training-mean face | 1.92 | 1.70 | 2.12 | 3.41 | 1.61 | 1.08 | 3.42 |
| trained on A only | 1.84 | 1.73 | 1.80 | 3.41 | 1.49 | 0.91 | 3.32 |
| trained on A + B | 1.83 | 1.69 | 1.83 | 3.35 | 1.47 | 0.89 | 3.28 |

On a style never seen in training the learned correction stays within about 5% of the plain training-mean face (vertex 1.92 -> 1.83) and adding a second training style gains nothing over a single style. What survives is small and specific: lower-lip depth (2.12 -> 1.8) and mouth width (1.08 -> 0.9); nose and chin depth do not improve at all. So a trained correction cannot be built from rendered pictures; the population shape does almost all the work, which is what the shipped Thai profile prior uses.

#### Adding the upper-lip figure to the Thai prior (Khon Kaen Table 3: upper lip to the subnasale vertical 4.7 +- 1.6 mm; `detectorFuse.run.test.ts`, front only, real detector output, mm)

| Prior | vertex | nose | lower lip | chin |
|---|---|---|---|---|
| generic | 4.45 | 4.21 | 4.98 | 4.77 |
| Thai nose + lower lip (shipped) | 4.28 | 2.91 | 2.38 | 3.98 |
| Thai nose + both lips | 4.67 | 2.84 | 2.33 | 5.60 |

The upper-lip figure changes nothing at the nose or lower lip and makes the chin worse (3.98 -> 5.60), so it is not used.

#### Prior weight, with turned views (`detectorFuse.run.test.ts`, frontal + yaw +-35, real detector output, 97 faces, mm; priorDepth is divided by the number of views)

| Prior | vertex | nose | lower lip | chin | mouth width |
|---|---|---|---|---|---|
| generic (shipped for wide scans) | 4.09 | 1.69 | 2.42 | 3.28 | 3.77 |
| Thai, priorDepth 1 | 3.92 | 1.76 | 1.97 | 2.99 | 4.16 |
| Thai, priorDepth 3 | 3.89 | 1.72 | 2.37 | 3.19 | 4.37 |
| Thai, priorDepth 10 | 3.92 | 1.69 | 3.07 | 3.76 | 4.53 |

With three views at +-35 degrees the Thai prior at weight 1 helps the lower lip (2.42 -> 1.97), the chin (3.28 -> 2.99) and the mean vertex error (4.09 -> 3.92) and costs a little at the nose (1.69 -> 1.76) and the mouth width (3.77 -> 4.16): mixed but net slightly positive. Not applied to wide scans in the app: the +-35 data say nothing about a full +-55 degree arc, where the fusion already lowers its depth trust and its prior weight by itself.

#### A wide scan (frontal, +-35 and +-60 degrees: 5 views, real detector output, faces with all five views, mm)

| Prior | vertex | nose | lower lip | chin | mouth width | face width |
|---|---|---|---|---|---|---|
| generic (shipped for wide scans) | 3.87 | 1.76 | 2.21 | 3.05 | 2.74 | 2.31 |
| Thai, default weight | 3.87 | 1.90 | 2.17 | 3.09 | 2.81 | 2.39 |
| Thai, priorDepth 1 | 3.82 | 1.87 | 2.13 | 2.98 | 2.82 | 2.86 |
| Thai, priorDepth 3 | 3.77 | 1.82 | 2.16 | 2.94 | 2.89 | 3.41 |

With five views up to 60 degrees the Thai prior does not help (nose 1.76 -> 1.82-1.90, everything else within 0.1 mm, face width worse with a heavier weight), which confirms keeping the generic prior for wide scans. The wide scan is only slightly better than the three-view one (3.87 against 4.09 mm), so extra turned views add little with this tracker.

### A textured real scan: Lee Perry-Smith head (`research-detector.html?lee=1`, `leePerry.run.test.ts`)

Source and credit: "Infinite, 3D Head Scan" by Lee Perry-Smith, licensed under Creative Commons Attribution 3.0 Unported, based on a work at www.triplegangers.com (permissions beyond the licence at http://www.ir-ltd.net/); the 9,279-vertex mesh, colour map and tangent-space normal map come from the three.js examples (`examples/models/gltf/LeePerrySmith/`, 0.4 MB + 0.3 MB, public GitHub). It is the first commercially usable textured real scan used here (a bald Caucasian male bust, eyes closed).

The app's own MediaPipe on a frontal render of it (camera 35 cm, 45 deg, textured and lit, head about 23 cm tall) detects the face and gives these ratios (depth and widths over the outer eye-corner distance): nose depth 0.317, chin -0.138, lower lip -0.028, nose width 0.443, mouth width 0.551, face width 1.518. The 40 shaded Asian shapes gave nose 0.340 +- 0.004, chin -0.220, lip -0.113; the two photographs gave nose 0.334 / 0.330, chin -0.136 / -0.265, lip -0.146 / -0.113. So with a real texture the nose depth is still close to the same value (0.317 against 0.33 to 0.34, within 6%), while the lower-lip and chin values move by more than their spread on the shaded meshes (lip -0.028 against -0.11 to -0.15), i.e. the detector is not strictly constant on a textured face. Whether those values follow this scan's true shape cannot be said: registering the generic face onto the full head (hair-free skull, ears, neck, shoulders) with the similarity ICP converged to implausible proportions (face width ratio 0.985 against 1.5 to 1.7 on the face scans), so no truth is available for it; one scan is also not a sample.

- [Paper-style draft](RESEARCH_PAPER_DRAFT.md)

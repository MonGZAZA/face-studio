# Branch `research/accuracy-noncommercial`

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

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

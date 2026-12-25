# External benchmark access checklist

The current branch has executable preparation and scoring paths, but the
largest real-photo/metric-scan benchmarks are access-controlled. This file
records the minimum request and file requirements so that data can be added
without changing the evaluation protocol.

## Priority order

1. **3D Wide Faces (3DWF)** — public CC-BY-NC-SA-4.0 dataset with 92 subjects,
   ten controlled marker poses, RGB-D source images and 88 high-definition E57
   scans. The 2K archive is staged and audited; its annotated images contain
   visible landmark overlays and its sparse clouds are too coarse for fine
   facial morphometry. The 92 clean Camera1 images are staged; 2D detector and
   three-anchor 3D landmark-shape diagnostics are documented in
   `docs/EXTERNAL_DATASET_AUDIT.md`. The depth-scale sweep selected no change.
   Next verify raw RGB to E57 scan registration on a small subject subset, then
   use subject-held-out point-to-surface and five-landmark geometry metrics.
   Published labels do not include alar width, so this cohort cannot directly
   validate the target ratio.
2. **Florence Superface** — 20 subjects with Kinect RGB-D sequences and
   independent 3dMD scans. The [official dataset page](https://micc.unifi.it/resources/datasets/florence-superface/)
   states non-profit research use is allowed, but its “Download Dataset” link
   opens a Google request form rather than a direct archive. No archive is
   staged, so access is not yet verified. This is a good next request for
   independent geometry evaluation, although capture is Kinect video rather
   than casual phone photos.
3. **UEA 3D Face Database** — closest match to the target protocol: about 100
   people, five neutral orientations and Artec Eva scan OBJ files.
4. **FaceScape multi-view release** — largest multi-view option, with camera
   parameters and corresponding meshes, but controlled capture and a signed
   non-commercial agreement.
5. **NoW validation** — strongest established metric single-view protocol, but
   only 20 subjects have public validation scans/landmarks and the download is
   registration-gated.
6. **H3DS v2 / NeRSemble SVFR** — calibrated RGB plus scan/point-cloud
   benchmarks, but token/form access and studio capture.
7. **FRAV3D** — cataloged as 106 subjects with paired scanner texture and
   3D meshes across 16 controlled captures. The historical catalog lists
   research-only use, but the host page was inaccessible and older sources
   disagree about current distribution. Treat this as an access lead only;
   confirm current availability and terms before planning an experiment.
8. **Texas 3DFRD** — excluded at the user's direction. Do not request, download,
   or use this dataset in this project.

## Confirmed dataset boundary

The user explicitly declined Texas 3DFRD; it is not part of the research plan.
I rechecked the official Pixel-Face repository on 2026-12-23: the repository
contains a small public three-view example, while the 8,483-sample full release
(about 50 GB) requires emailing a signed agreement to obtain the download link
and password. Do not treat that full release as openly downloadable or start
the large transfer without the required access. The local one-subject sample
remains the only Pixel-Face evidence in this worktree. [Official Pixel-Face
access instructions](https://github.com/zyg11/Pixel-Face)

## Available FaceGrabber preview

## Available independent scan benchmark

The public iBUG 3dMDLab_real archive is now downloaded and evaluated locally.
It adds four independent subjects with two controlled images and registered
LSFM scans per subject. The transfer experiment and its limitations are in
`docs/3DMDLAB_EXTERNAL_SCAN_RESULTS.md`; outputs are under ignored
`research-data/dense-benchmark/`. This does not resolve the need for a larger
phone-photo/metric-scan cohort. Florence Superface and UEA remain high-value
next data sources because they add independent scans and more varied captures.

## Available 3DWF archive audit

The public 3DWF MarkerDataset-2K archive is staged at
`research-data/3dwf-2k.zip`. Pairing and point-cloud checks are reproducible
with `python research/audit_3dwf_dataset.py`; the JSON output is ignored under
`research-data/3dwf-2k-audit.json`. A single high-definition E57 scan was also
range-fetched to confirm the format can be parsed. Clean frontal RGB to the
published 2D landmarks and a bounded three-anchor 3D shape diagnostic have
been run; see the external dataset audit. Raw RGB-to-E57 registration still
needs a small-subset check before any dense surface model is scored.

## Available FaceGrabber preview

The official TUM FaceGrabber preview is downloaded to
`research-data/facegrabber-preview.zip` and its encrypted ZIP contents have
been inspected without exporting face images. It contains one subject and
paired Kinect color, depth, full point-cloud and registered face-point files.
Use it only to prototype the reader and check synchronized modality keys. Do
not use the one-person preview to fit a correction, choose a model or report
an accuracy estimate. The full database page lists separate archives by
modality; request only the archives needed for a predeclared sensor-domain
robustness study. Kinect-registered geometry is not an independent scan.

## UEA request

The official UEA page requires an accepted data-use agreement and PI/faculty
endorsement. Request the **Facial Images Control or Natural Set** and the
**Scanning Set**, preserving the original subject IDs and file names. The
branch's importer expects a CSV with exactly:

```text
subject,frontal,left_profile,right_profile,left_threequarter,right_threequarter,scan
```

Each image path and scan path must exist under the supplied root; scans must be
Wavefront OBJ files. Run:

```powershell
python research/test_prepare_uea_benchmark.py
python research/prepare_uea_benchmark.py `
  --root <UEA_ARCHIVE> `
  --manifest <UEA_ARCHIVE>\subjects.csv `
  --output research-data\uea-five-view\manifest.json
```

The scan remains reference-only and is never passed to inference.

## NeRSemble SVFR request / preparation

NeRSemble v2 is a surface-geometry benchmark rather than an anatomical-ratio
benchmark. After the official archive and toolkit are approved, the existing
toolkit-aware preparer can enumerate the official image keys:

```powershell
python research/prepare_nersemble_svfr_manifest.py <NERSemble_ARCHIVE>
```

For an extracted archive whose point clouds and optional alignment landmarks
are available, the stricter explicit CSV validator can be used to prevent
silent pairing errors:

```powershell
python research/test_prepare_nersemble_benchmark.py
python research/prepare_nersemble_benchmark.py `
  --root <NERSemble_ARCHIVE> `
  --manifest <NERSemble_ARCHIVE>\svfr.csv `
  --output research-data\nersemble-svfr\manifest.json
```

Its required columns are `subject,image,pointcloud,track`; `track` is `posed`
or `neutral`, and the output explicitly requires subject-level splitting.
NeRSemble point clouds should be scored as surface geometry and must not be
substituted for scan-defined nasal/inner-eye endpoint labels.

## Fairness requirements after access

- Freeze the five views before running any method.
- Keep all views of one subject in one fold.
- Define scan-side alar and endocanthion points independently of predictions.
- Use the same crop, detector, view ordering policy and ratio definition for
  Face Studio, UVFaceFusion, VGGTFace and the endpoint correction.
- Report fixed-frame endpoint/ratio error separately from any ICP-normalized
  surface diagnostic.
- Do not pool UEA with AST-Face, Pan Shot or RealDenseFace into one headline
  number; report each capture domain separately.

## Current status

No approved UEA, FaceScape, NoW, H3DS, NeRSemble or Florence Superface archive
is present in this worktree. The one-subject FaceGrabber preview is available
for parser prototyping only. Therefore no new independent-scan result is
claimed from these sources.

## Official phone-scan access recheck (24 Dec 2026)

I rechecked the primary pages for the best phone-capture candidates. 3DFAW-Video is the closest capture match: its official challenge page says it pairs mobile-phone video with high-resolution DI4D ground-truth scans, but requires a signed EULA returned by email. The EULA limits recipients to full-time faculty, researchers, or organization employees (not students), permits internal non-profit research only, and prohibits use in developing a commercial product without a separate commercial license. It is video-arc data rather than five independent still photos, and the scan-side nasal endpoint protocol is not established here. It is not currently an accessible cohort for this worktree.

UEA remains the strongest five-direction photo plus physical-scan lead, with the official page describing Artec Eva scanning-set meshes as 3D ground truth. Access requires a non-commercial academic data-use agreement initiated and endorsed by a PI or faculty supervisor. No signed agreement or archive is staged. NoW has scan and landmark ground truth for its 20-person validation split, but its official download route redirects to account sign-in and the license is personal, non-transferable, and non-commercial. Neither can be counted as locally accessible until access and permitted research use are established.

Official sources: [3DFAW challenge access and dataset description](https://3dfaw.github.io/), [3DFAW EULA](https://3dfaw.github.io/3DFAW-Video_EULA-ICCV2019.pdf), [UEA database and agreement](https://uea3dfaces.wordpress.com/), and [NoW dataset page](https://now.is.tue.mpg.de/dataset.html). Agreement routes require an eligible institutional recipient. Do not submit agreements or contact dataset owners as part of an automated run. This recheck found no new anonymous phone-photo/physical-scan cohort; continue method development on staged data while treating external real-phone superiority as unproven.

## Access check from official pages

- [Florence Superface](https://micc.unifi.it/resources/datasets/florence-superface/): the page describes 20 paired Kinect RGB-D sequences and 3dMD meshes (about 40,000 vertices; reported RMS accuracy about 0.2 mm or better) and allows non-profit research use. The download control leads to a form; direct archive access is unverified.
- [UEA 3D Face Database](https://uea3dfaces.wordpress.com/): its Artec Eva scanning set is described as ground-truth face geometry, paired with five-direction photographs. Access requires a signed data-use agreement initiated and endorsed by a PI or faculty supervisor; no archive is staged.
- [NoW dataset](https://now.is.tue.mpg.de/dataset.html): 20 validation subjects have public scan/landmark evaluation data after registration. The official protocol is for single-image reconstruction and scan distance, so it is a geometry benchmark rather than direct validation of the five-view nasal ratio.


## NoW access recheck (24 Dec 2026)

The official NoW dataset page confirms 2,054 iPhone X images from 100 people, a separate 3D head scan per subject, and public ground-truth scans plus landmarks for the 20-subject validation split. Its Downloads link redirects to a sign-in/register page, so the archive is not anonymously downloadable. The official license grants a personal, non-transferable, noncommercial research right and explicitly bars training methods for commercial use and redistributing data without written permission. Therefore NoW is a strong external benchmark candidate for a research-only, frozen evaluation, but not a training source for any product-intended model without additional written permission. No files are staged locally. Do not treat it as an available cohort until the authorized account/download step and terms are resolved. Sources: [official NoW dataset and split](https://now.is.tue.mpg.de/dataset.html), [official license](https://now.is.tue.mpg.de/license.html), [official downloads login redirect](https://now.is.tue.mpg.de/download.php).

## NeRSemble v2 access and evaluation fit

A current official alternative to NoW was verified against the NeRSemble benchmark page and its public toolkit. The 2026 single-view 3D face reconstruction track contains 391 cropped 512x512 images from 20 people and evaluates submitted meshes against held-out multiview-stereo point clouds, with posed and neutral reconstruction tracks. The official toolkit says access is requested through a form; the benchmark page says approval is typically within a day. The terms still must be accepted/reviewed, and no NeRSemble archive is staged here. This is therefore a strong candidate, not currently available ground truth.

The existing worktree already has `research/prepare_nersemble_svfr_manifest.py` and `research/prepare_nersemble_benchmark.py`. After access, use the official v2 images and held-out point clouds, lock all 20 identities, export meshes, and report official geometric distance plus separately defined mesh-derived nasal dimensions/ratios. Because this is single-view, keep it separate from the five-view Face Studio/UVFaceFusion comparison. Do not mix its score with RealDenseFace ratios or label it a multi-view benchmark.

Recent method screening found PercHead (CVPR 2026), which uses DINOv2/SAM 2.1 perceptual supervision and reports PSNR, SSIM, LPIPS, DreamSim and ArcFace on novel/extreme-view rendering. It is relevant for appearance and view consistency, but the inspected paper does not report scan-to-mesh geometric distance; treat it as a visual-quality claim limiter, not proof of geometric accuracy. `High-Fidelity Single-Image Head Modeling with Industry-Grade Topology` (arXiv:2605.04524) adds normal, curvature and conformal regularization and reports a technical-artist study, but the accessible abstract likewise does not provide matched scan-distance evidence. Neither supersedes the scan-based metric comparison in this project.

Sources: [NeRSemble SVFR benchmark](https://kaldir.vc.in.tum.de/nersemble_benchmark/benchmark/svfr), [official NeRSemble benchmark toolkit and access instructions](https://github.com/tobias-kirschstein/nersemble-benchmark), [PercHead CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Oroz_PercHead_Perceptual_Head_Model_for_Single-Image_3D_Head_Reconstruction__CVPR_2026_paper.pdf), [high-fidelity head modeling paper](https://arxiv.org/abs/2605.04524).

## Additional scan-backed dataset leads (24 Dec 2026)

Pixel-Face is a strong **multi-view** lead: its official repository describes
655 training and 200 validation subjects, 8,483 synchronized samples, three
RGB views per sample, and registered 3D scans. The full archive is about
50 GB, and access requires sending a signed agreement to the dataset owners
to receive a link and password. No archive or permission is staged, so it is
not currently an accessible benchmark and no agreement or email was sent.

FaceScape is another substantial source: the current project page describes
847 identities with 20 expression models each, plus multi-view RGB and camera
parameters for 359 identities across 20 expressions. Its 120 GB model set
and multi-view data are distributed only after a license request; the stated
license is non-commercial and limits which subjects may appear in a paper or
presentation. It also is not currently accessible here. If access is later
approved, its subject-level split and publication-eligible subset must be
checked before any final benchmark is locked.

These checks do not change the current dataset decision: continue only with
the already-staged data for experiments now. Pixel-Face is the best newly
identified multi-view scan-backed target to investigate if authorized access
becomes available; NeRSemble remains the clearer standardized single-view
leaderboard. Neither can support a result until the terms and data are
actually available.

Sources: [official Pixel-Face repository and access terms](https://github.com/zyg11/Pixel-Face), [official FaceScape dataset description and access terms](https://nju-3dv.github.io/projects/FaceScape/).

## NoW OpenDataLab recheck (24 Dec 2026)

I also tested the public mirror named `OpenDataLab/NoW_Benchmark` with the
official `openxlab` client. The service returned: **“Direct download is
currently not available. To download, please visit the dataset homepage”**
(`now.is.tue.mpg.de/index.html`). No archive, image, or scan was downloaded.
This independently confirms that the mirror does not bypass the NoW account /
license gate; the current branch therefore contains no external NoW benchmark
numbers.

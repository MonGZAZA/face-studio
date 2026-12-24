# Face-photo and 3D-scan data options

## What the reconstruction experiment needs

For a useful external test, the same people need ordinary RGB photos and an
independent, high-resolution 3D scan. For this project, the closest match is a
dataset with multiple casual phone views, neutral identity scans, known
subject splits, and scan correspondence or landmarks. Facial data access is
often permission-gated even when research use is free; "publicly described"
does not mean an unrestricted open-data license.

## Candidates

| Dataset | Photo and scan content | Fit for Face Studio | Access terms and limits |
| --- | --- | --- | --- |
| [NoW](https://now.is.tue.mpg.de/dataset.html) | 2,054 iPhone X images of 100 people and one independent 3D head scan per person. Scans and landmarks are provided for the 20-person validation split; the 80-person test scans are kept by the organizers. Images include neutral, expression, occlusion, and selfie conditions. | **Best immediate external check.** Use the validation split to compare phone-photo geometry and the four measurement endpoints against the scan. The neutral multi-view images can also support a small multi-view stress test. | Account registration required. Free personal license for noncommercial research/education only; it prohibits use to train methods for commercial use and redistribution without written permission. The training collection may not fit this project's product-facing research goal. |
| [Pixel-Face](https://github.com/zyg11/Pixel-Face) | Official repository lists 655 training and 200 validation identities, synchronized three-view RGB, 3D scan/registration output, and 8,483 released samples; depth is marked not yet released. | **Best newly found multi-view scan benchmark candidate** for controlled reconstruction and subject-held-out testing. It is not casual phone capture, and the repository's sample count differs from the larger count in the paper abstract. | About 50 GB. Noncommercial research only; a signed agreement must be emailed to obtain download credentials. It is not an unrestricted open download. |
| [UEA 3D Face Database](https://uea3dfaces.wordpress.com/) | About 100 people, 300 high-resolution scanned face meshes, and about 1,000 photographs across five view directions. The database describes its scanner set as ground truth. | Useful identity-matched scan plus photo transfer cohort with broader view directions. Photos and scans are paired by person; synchronized capture is not stated. | Data-use agreement required; noncommercial academic use at an accredited university/research institution, with student requests endorsed by a PI or faculty supervisor. |
| [Stirling/ESRC 3D Face Database](https://pics.stir.ac.uk/ESRC/) | Around 99 available identities across the 3D sets, with Di3D scans, varied photographs, and four simultaneous camera views in some sessions. The 2018 reconstruction challenge has a 153 MB test set with scans as ground truth. | Useful for a second controlled multi-view capture test and a different scanner/population. It is not ordinary phone capture, and image availability varies by person. | Must sign and return the database license. Research use only; access is limited to the signatory's immediate research group. Value-added data (for example, edited or annotated data) must be offered back to the database. |
| [Florence Superface](https://www.micc.unifi.it/resources/datasets/florence-superface/) | 20 subjects; Kinect RGB-D frame sequences with head yaw up to about 60–70 degrees, paired with high-resolution 3dMD scans (about 40k vertices; reported average RMS error about 0.2 mm or better). | Useful for a dense-surface stress test across changing views and a consumer depth sensor. It is not an ordinary RGB-phone dataset, and the RGB-D depth could make the task easier than Face Studio's input. | Available through the research download form; use is limited to research/non-profit purposes. |
| [Florence 3DMRE](https://micc.unifi.it/resources/datasets/florence-multi-resolution-3d-facial-expression-dataset/) | 14 subjects performing 19 complex/asymmetric expressions, with synchronized Kinect RGB-D sequences and corresponding high-resolution scans. | Expression-rich paired data could test whether Face Studio's photo fusion confuses identity shape with expression and could provide dense scan surface checks. Small identity count and Kinect input limit phone-domain claims. | Official page links a request form; research purposes only. No dataset was downloaded or request submitted. |
| [EURECOM Kinect Face Dataset](https://rgb-d.eurecom.fr/) | 52 subjects, two capture sessions, nine expression/illumination/occlusion states per session, RGB, Kinect depth and 3D object files, with six manually marked facial landmarks. | Possible independent low-resolution RGB-D transfer check with repeated sessions and expression variation. It is not a high-resolution scan benchmark and its six sparse landmarks cannot validate dense 468-point error. | Request form and usage agreement; the official page says a representative for an organization is required and students are not accepted as requesters. |
| [FaceScape](https://nju-3dv.github.io/projects/FaceScape/) | 847 subjects with 20 expressions each, high-resolution 3D face models, multi-view images, and camera parameters. | Strong for controlled multi-view method development and shape diversity. It is not a casual-phone benchmark, and expression-specific details complicate neutral identity comparisons. | Noncommercial research agreement required. The license restricts publishing portraits and rendered models except for a listed subset. |
| Texas 3DFRD | Previously considered as an independent 3D face scan source. | Excluded from this project at the user's direction. | Do not use. |

NoW's [official evaluation](https://now.is.tue.mpg.de/) aligns a reconstructed
mesh to the scan and reports scan-to-mesh distance, with scale-invariant and
metrical leaderboards. It does not score Face Studio's alar-width / inner-eye
ratio, so the project should report scan-distance and its own scan-anchored
ratio together; published leaderboard values are not directly comparable to
the latter.

The official Pixel-Face repository is the strongest newly found controlled
multi-view match, but it requires a signed agreement and email-provided
credentials for a roughly 50 GB noncommercial research release. UEA has a
useful identity-matched scan/photo cohort, but its agreement requires
noncommercial academic use and PI endorsement. Neither dataset can be used
from this worktree without the required agreement and institutional
authorization.

## Recommended sequence

1. Keep RealDenseFace-Ava256 as the calibrated training and ablation source;
   it is already staged locally and gives five synchronized studio views for
   243 training and 13 validation identities.
2. If an external dataset is acceptable, use the NoW validation split first.
   Its 20 registered validation scan targets give a manageable subject-disjoint evaluation
   without requiring a large training download. Report single-image and
   multi-view results separately, since NoW's official reconstruction task is
   single-image and its test scans are hidden.
3. For a controlled three-view benchmark, request Pixel-Face access only if
   the signed noncommercial terms fit the project. Its RGB-plus-scan setup is
   more aligned with multi-view reconstruction than NoW, but the 50 GB payload
   needs author-provided credentials and is not a public direct download.
4. Use Florence Superface as a small dense-surface check if its no-profit
   research terms are acceptable; its RGB-D input differs from the phone-RGB
   target. Use Stirling as another controlled capture check if the signed
   terms and data-return condition are acceptable. FaceScape is better suited
   to a larger controlled multi-view training study than to phone-domain
   transfer.

No dataset was downloaded, licensed, or registered for this comparison. The
NoW license specifically disallows training methods for commercial use, so it
cannot establish a product-ready model unless the method is later re-trained
and validated under suitable rights.

## Follow-up access audit: HSRD-100 and UNISS-MDF

I checked two candidates against their current official listings. HSRD-100 is
now explicitly listed under CC BY 4.0 and includes both source photographs and
photogrammetry meshes, but it is a full-body studio dataset with only 10
independent people. The Hugging Face repository reports 246 GB overall. A
directory-level file listing for one pose showed an 18.4 MB LOD2 scan, a 232.6
MB LOD0 scan, and a 1.038 GB source-photo archive. I verified HTTP byte-range
access to the archive and extracted one 8.2 MB JPEG without downloading the
archive. Five source JPEGs would likely transfer about 40–55 MB per person,
though this estimate is from one pose and is not a validated multi-person
manifest. The JPEG is 3712×5568, but the official cover shows a full-body
capture with a small face; the face occupies only a small part of that image.
Sparse extraction could make staging affordable, but it would not solve the
primary mismatch: this is a full-body studio rig, not close-up casual phone
input, and only 10 people are available. It remains a possible exploratory
robustness check, not a strong phone-photo accuracy benchmark. Do not download
the full repository. Sources: [dataset card and license]
(https://huggingface.co/datasets/digitalrealitylab/HSRD-100), [official dataset
description and stated limits](https://www.digitalrealitylab.com/blog/hsrd-100/).

UNISS-MDF is described as over 76,000 synchronized mobile depth/image/video
samples from more than 100 people, which is attractive for phone-domain
coverage. The paper's data-availability statement says the data will be made
available on request; it does not give an unrestricted download link or an
explicit reuse license. The public GitHub repository exposes only a short
README and an example image, not the data. Its README distinguishes phone depth
and a mobile "3D selfie" from a "3D frontal" reconstruction, but the sources
checked here do not establish that the latter is an independent, metric scanner
reference. So UNISS-MDF is a promising request-based mobile capture cohort, not
yet verified open scan ground truth. If access is later pursued, first confirm
the terms, which 3D output is available per subject, and the provenance and
metric calibration of that reference before designing an accuracy test.
Sources: [project repository](https://github.com/CVLab-Uniss/Uniss-MDF),
[paper and data-availability statement]
(https://www.sciencedirect.com/science/article/pii/S1077314225001079),
[university publication record]
(https://iris.uniss.it/handle/11388/363629?mode=complete).

This does not change the next-step decision: keep the two-view candidate frozen
and rejected for joint external accuracy, and do not train or tune on the
four-person 3dMDLab pilot. For an independent phone-photo geometry test, NoW
validation remains the best match if its account and noncommercial terms can be
accepted. For legally unrestricted data, HSRD-100 is available but mismatched
and expensive to stage at useful subject count. Texas 3DFRD remains excluded.

## Primary-source access recheck (2026-12-23)

I rechecked the closest dataset options against their current official pages. No newly found set gives unrestricted, ready-to-download ordinary phone photos paired with metric facial scans:

- **NoW** is still the closest capture match: 2,054 iPhone X images from 100 people; the released validation has 20 subjects with scans and landmarks, while the test scans are not released. Its task is single-image neutral-face reconstruction, so it can support a frozen phone-photo geometry check but not train or evaluate a native five-view method without a separately declared view aggregation. [Official dataset page](https://now.is.tue.mpg.de/dataset.html).
- **UEA 3D Face Database** is the closest five-direction photo-plus-scan option: about 100 people, five neutral photo directions and Artec Eva scan meshes. Access is restricted to non-commercial academic research and requires a signed agreement initiated and endorsed by a PI or faculty supervisor. [Official database page](https://uea3dfaces.wordpress.com/).
- **FaceScape** has much larger controlled multi-view RGB and registered high-resolution geometry, but the project requires a license request, limits use to internal non-commercial research, and restricts publication of most portraits and rendered models. It is not an ordinary-phone transfer cohort. [Current project access page](https://nju-3dv.github.io/projects/FaceScape/).
- **Florence Superface** is a smaller research-use route with 20 Kinect RGB-D sequences and independent 3dMD scans; the official page offers a download form and says use is free for non-profit research. Its capture is controlled RGB-D, not phone RGB. [Official dataset page](https://micc.unifi.it/resources/datasets/florence-superface/).
- **Florence 3DMRE** is a distinct expression dataset with 14 subjects, 19 asymmetric expressions, synchronized Kinect RGB-D and corresponding high-resolution scans. It is attractive for expression-versus-identity reconstruction checks, but access uses a request form and the page limits use to research purposes. It is not direct ordinary-phone validation. [Official dataset page](https://micc.unifi.it/resources/datasets/florence-multi-resolution-3d-facial-expression-dataset/).
- **UoY 3D Face Dataset** is a possible geometry-prior source, not a direct photo-to-scan benchmark: it describes about 5,000 textured 3D face models from about 350 people, with research access by request and a non-commercial restriction. Its page does not establish matched ordinary photographs or metric scan calibration. [Official dataset page](https://www-users.york.ac.uk/~np7/research/UoYfaces/).

For current method work, the staged 3DWF cohort remains the most usable multi-subject external source under its research license, but it is a controlled Kinect setup, its sparse labels do not define alar width, and the high-resolution Faro scan registration is still unresolved. No data were newly requested or downloaded during this recheck. Texas 3DFRD remains excluded.

## Fresh dataset screening (28 Dec 2026)

I checked newly surfaced RGB-plus-mesh listings against the need for
independent metric ground truth. The Hugging Face
[Face-3D-Unified-Preferences](https://huggingface.co/datasets/prithivMLmods/Face-3D-Unified-Preferences)
card claims Apache-2.0 and paired RGB/depth/GLB, but tags the content as
synthetic and does not document metrical scan acquisition or validation. It
is not admissible as an independent scan-accuracy cohort without provenance
that resolves those concerns. [TopoRig](https://huggingface.co/datasets/SoroushMehraban/TopoRig_Dataset)
contains useful RGB and rigged meshes but uses a custom academic-use license
and describes animation/rigging assets, not metric face scans; it may support
training diagnostics, not scan-ground-truth evaluation. The strongest
additional physical-scan lead remains Florence Superface: its official page
describes 20 RGB-D sequences paired with high-resolution 3dMD meshes and
permits research/non-profit use, but access goes through a download form and
the capture includes Kinect depth. It could provide a surface-transfer check
if project access and terms are confirmed; it would not establish ordinary
RGB phone accuracy. No new payload was downloaded or access form submitted.
[Florence Superface official page](https://www.micc.unifi.it/resources/datasets/florence-superface/).

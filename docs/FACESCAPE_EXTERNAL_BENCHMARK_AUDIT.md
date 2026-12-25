# FaceScape external benchmark audit

## Decision

FaceScape is the best next external benchmark for this project **if access can
be obtained through the user's supervisor**. The official release provides
multi-view RGB images, camera parameters, and corresponding 3D face meshes for
359 identities, 20 expressions, and approximately 60 views per capture. The
neutral expression therefore supports a controlled five-photo evaluation with
many alternative views per identity.

Official sources:

- [FaceScape project and data access](https://nju-3dv.github.io/projects/FaceScape/)
- [FaceScape repository](https://github.com/zhuhao-nju/facescape)
- [FaceScape license](https://nju-3dv.github.io/projects/FaceScape/static/license/LicenseAgreement_FaceScape.pdf)

## Ground truth and suitability

The corresponding reconstructed 3D shape is available with the multi-view
capture. The models are topologically uniform, so vertex-level and local
surface measurements can be compared across subjects. The released camera
parameters allow the existing five-photo pipeline to use calibrated projection
instead of estimating camera geometry from the images.

The dataset is not an unrestricted open dataset. The license limits use to
non-commercial research, requires an application by a researcher or faculty
member, and restricts publication of non-authorized portraits. A student must
request access through a supervisor. It must not be treated as available for
this project until that authorization is obtained.

## What was verified locally

The public Google Drive folder exposes separate ZIP archives for image and
shape data. The first image archive is approximately 29.6 GB and contains
neutral-view members such as:

```text
fsmview_trainset/1/1_neutral/0.jpg ... 56.jpg
fsmview_trainset/1/1_neutral/params.json
```

The matching shape archive contains:

```text
fsmview_trainset/1/1_neutral.ply
```

The archives are ZIP64 files. I implemented range-based extraction so that a
future authorized run can retrieve only the neutral JPEGs, camera parameters,
and neutral PLY for selected identities rather than downloading the full
archives:

`research/extract_facescape_neutral_subset.py`

The public Drive endpoint returned a quota-exceeded response while attempting
to retrieve the archive central directory, so no FaceScape images or meshes
were copied into this repository. This is an access/quota limitation, not a
benchmark result.

## Planned benchmark once authorized

1. Select at least 30 neutral identities, stratified by the released metadata.
2. Hold out identities, never views, between train and test.
3. Use five calibrated RGB views as the fixed input and construct alternative
   five-view sets from the remaining neutral cameras.
4. Derive the four ratio landmarks from the uniform ground-truth mesh and
   document the vertex indices before looking at predictions.
5. Train the selector only on training identities; freeze it before evaluating
   the held-out identities.
6. Compare fixed Face Studio, residual-only selection, raw mixed-domain
   selection, robust selection, UVFaceFusion, and VGGTFace on identical five
   image sets.
7. Report ratio APE, each physical width error, regional surface error, failure
   rate, and runtime. Keep the FaceScape license restrictions in the paper's
   data statement.

FaceScape should be the primary next dataset. NoW remains useful for a
single-image sanity check, but its official task is single-image reconstruction
and it does not provide synchronized calibrated multi-view camera parameters.
3DFAW-Video contains iPhone profile-to-profile video and high-resolution ground
truth scans, but access requires signing its EULA; it is a secondary option for
video-frame sampling rather than the cleanest five-independent-photo test.

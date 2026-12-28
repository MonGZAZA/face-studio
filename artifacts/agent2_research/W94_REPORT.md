# W94 report: external benchmark rights and fit scout

## Question

Does a newly surfaced public face/head dataset close W93's gap in multiview inputs, registered triangle surfaces, subject-level evaluation, and access that can be used without a separate request?

## Results

| Candidate | Useful properties | Limitation for this campaign | Decision |
|---|---|---|---|
| FaceScape | Project page lists 359 identities × 20 expressions with more than 400,000 multiview images, camera parameters, and reconstructed 3D shapes. | Data download requires completing and emailing a license agreement. Terms specify noncommercial use and restrict publication to a listed subset. It is request-controlled and not eligible for unattended staging. | Do not access or stage without the required authorization. |
| TopoRig | Hugging Face metadata describes 3,497 identity meshes in two topologies and MediaPipe-to-mesh landmark mappings. | Its 121 GB release contains neutral and expression images with identity meshes, not synchronized multi-angle RGB capture. It cannot test a five-view capture selector and is excessive for that nonmatching use. | Reject for this benchmark question; no download. |
| 3dMDLab | Existing controlled scan benchmark provides registered ground-truth face meshes. | The official benchmark page describes eight real high-resolution images drawn from the scanner camera setup, not a new large identity-diverse mobile sweep cohort. It is already tracked in the campaign and does not replace the external handheld gap. | Keep existing use and limitations; no new staging. |

This focused scout did not identify a newly accessible benchmark that satisfies the five-view RGB and independent surface requirements. No data or weights were downloaded.

## Consequence for the campaign

W93 remains blocked for continuous-surface evaluation on the newly staged RealDenseFace subset because its validation registrations omit triangle faces and the standard FLAME topology is separately licensed. W94 does not change that result. Model exploration should continue on already authorized RDF and existing external cohorts; any result from RealDenseFace-Ava256 must remain explicitly limited to coverage or registered fitted-FLAME proxy analysis unless an authorized topology asset is supplied.

## Sources

- FaceScape project data and terms: [project page](https://nju-3dv.github.io/projects/FaceScape/), including the multiview inventory and request-based license agreement.
- TopoRig dataset contents, license, and release size: [Hugging Face dataset card](https://huggingface.co/datasets/SoroushMehraban/TopoRig_Dataset).
- 3dMDLab and 4DMaja benchmark descriptions: [iBUG ITWMM data page](https://ibug.doc.ic.ac.uk/resources/itwmm/).

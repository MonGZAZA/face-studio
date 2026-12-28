# Agent 2 Wave 32: Zenodo Face Dataset Audit

**Date:** 2026-12-28
**Branch:** `research/accuracy-noncommercial`
**Goal status:** active
**Colab job:** `20261228_023433_agent2_wave32_zenodo_public_catalog_audit_r3`

## Question and criteria

Can Zenodo provide a newly available source for an identity-disjoint, five-view, uncalibrated RGB face reconstruction benchmark with registered 3D ground truth and terms that permit the intended research? This was a metadata-only search. Archives were not downloaded. A broad hit is only a lead; it must prove face identity, paired RGB and scan truth, compatible source rights, and enough independent identities before it can be staged.

## L4 execution and search result

The script `research/agent2_wave32_zenodo_public_catalog_audit_l4.py` ran on the Colab NVIDIA L4 after `colab_bridge.py status` confirmed a recent heartbeat, 22.03 GB VRAM, and an idle worker. Two initial attempts did not support a conclusion: the first used API parameters rejected by the current Zenodo endpoint; the second used overly long exact phrases and returned no records. The final request uses the current query-string resource type filter, shorter phrases, and the anonymous 25-result page limit. The final job exited 0 in 26.04 seconds (22.27 seconds measured script runtime).

Fourteen focused queries returned **39 unique records**, all inspected. The initial filename/description heuristic surfaced **15 broad leads**. Manual source-level review found **zero eligible five-view datasets**. No query errors or payload downloads occurred in the successful run.

Full metadata and inventories: `artifacts/agent2_colab_explorer/agent2_wave32_zenodo_public_catalog_audit_result.json`.

## Manual review of broad leads

- **VGGFace2 MediaPipe preprocessing:** the record describes MediaPipe-extracted face landmarks and an 11.5 GB archive. These are detector-derived annotations, not registered scan ground truth; the original face-image rights are also not established by the record’s CC BY metadata.
- **RealDigiFace:** synthetic/generated face-recognition images and reconstruction outputs, not independent captured 3D scan ground truth. Its own description points to a separate non-commercial license.
- **Synthetic multi-view gaze landmark data:** 29 virtual characters and 25 virtual cameras, but numeric labels only; the record explicitly contains no images or 3D assets.
- **Chewing detection and Physio-HRC:** temporal MediaPipe or physiological research data, not paired RGB and registered scan truth. The chewing record explicitly excludes raw face video.
- **4D 3dMD face sequence:** the strongest open lead, with CC BY 4.0 metadata and 433 OBJ mesh frames plus 433 texture images at 48 fps. It is one speaker in one temporal sequence, not multiple camera views or an identity-diverse cohort. It cannot support the required identity-disjoint five-view accuracy comparison or subject-level uncertainty estimate. It was not downloaded or staged.
- **Seita:** scan of a gilded wooden sculpture, not a human face.
- **Other broad “face/head” hits:** eSIM registration rules, mole-rat and bat anatomy, an OPM tutorial head scan, MRI-derived CHARM head models, E-field simulation meshes, a coarse neonate EIT mesh, and fluid mechanics archives. They have no eligible paired facial RGB/registered facial scan protocol.

The result JSON retains all 39 records, including the 15 broad leads, so the screen can be reproduced and reclassified without relying on this prose summary.

## Provider-access cross-checks

- [NoW](https://now.is.tue.mpg.de/dataset.html) has 2,054 images from 100 subjects and validation ground-truth scans for 20 subjects, but its download route redirects to account sign-in. Its [license](https://now.is.tue.mpg.de/license.html) grants a personal non-commercial research right and prohibits making the data available to third parties. It was skipped without registration or download.
- [UEA 3D Face Database](https://uea3dfaces.wordpress.com/) describes five-direction images and scanned face models, but requires an accepted data-use agreement initiated by an accredited institution’s researcher or supervisor. It was skipped.
- [Florence 2D/3D](https://www.micc.unifi.it/vim/3dfaces-dataset/index.html) has consistent 3D scans and videos, but its download instructions require a completed and supervisor-signed license. It was skipped.
- [MICA](https://github.com/Zielon/MICA/blob/master/datasets/README.md) aggregates registered geometry for about 2,315 identities but says it is geometry-only; each source subset is obtained separately and inherits the original dataset license. It does not supply an open paired five-view RGB cohort through that repository.
- The Zenodo [4D sequence](https://zenodo.org/records/16621998) remains useful as a possible single-subject temporal mesh/texture diagnostic, but is explicitly not a qualifying external benchmark for this project’s five-view protocol.

## Decision and next wave

No source was staged, and no model accuracy result was produced. This wave establishes that the promising open Zenodo 4D record is a single-subject temporal sequence and that several established multi-view scan sources are agreement-gated. Continue discovery through public GitHub repository metadata and other registry APIs, applying the same rights and five-view checks before any download.

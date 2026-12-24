# Current external benchmark and nose-score research

## Current public single-view leaderboard

The NeRSemble single-view 3D reconstruction page currently lists RealDenseFace
at 1.610 mm Chamfer L1, 1.086 mm Chamfer L2, normal similarity 0.8857;
Pixel3DMM at 1.659 mm, 1.118 mm, 0.8847; and PartFusionMI at 1.700 mm,
1.145 mm, 0.8860. The benchmark is based on 391 images from 20 identities,
with posed and neutral tracks. Submitted topology-free meshes require seven
landmarks for alignment. Evaluation uses Kabsch-Umeyama initialized ICP, then
one-way ground-truth-point-cloud-to-mesh Chamfer distances in metric units.

These leaderboard scores are useful to identify serious competitors and
benchmark metric conventions. They are **not directly comparable** with Face
Studio's AST-Face registered-topology scores or its four-subject 3dMDLab scan
pilot: dataset identities, image capture, expression track, alignment and
surface sampling differ. Do not claim an improvement over the leaderboard
without running the same release, track, inputs and official evaluator.
NeRSemble is not presently an already-accessible local cohort: its benchmark
page requires an application, approval, and acceptance of the dataset terms
before download. No NeRSemble payload is staged in this worktree. It can be a
future authorized benchmark, but current experiments should continue on the
scan-backed data already available locally.

## What the nose complaint needs in addition

The official NeRSemble result is global; it does not by itself answer whether
the nose is reconstructed correctly. REALY argues that a global evaluation
can obscure region-level failures, and provides scan masks and region-wise
evaluation. For Face Studio, use a preregistered nasal mask and report the
nasal surface error after the same globally defined alignment used for the
whole face. Do not realign the nose independently for the primary nose score,
because that would remove a positional or protrusion error. Add at least:

1. Whole-face symmetric point-to-surface Chamfer L1 in mm, using the dataset's
   required global alignment.
2. Nose-region symmetric point-to-surface Chamfer L1 in mm, using that same
   alignment and a fixed scan-derived mask.
3. Mean and 95th-percentile absolute surface distance within the nose ROI.
4. Normal cosine similarity within whole face and nose ROI.
5. Scan-defined alar width, nose length, nasal height, and tip protrusion MAE
   in mm; include the nose-width / inner-eye-width ratio MAPE separately.

This keeps the overall benchmark score comparable while directly measuring
the failure that motivated the research. Freeze landmark conventions, nose
mask boundaries, scale, and camera input policy before final-test evaluation.

## Pixel3DMM checkpoint implication

The released normal predictor outputs normals in FLAME coordinates. The paper
uses both normal and UV predictions to optimize FLAME parameters. Therefore,
the newly verified normals checkpoint is not a drop-in normal constraint for
Face Studio's distinct 468-vertex MediaPipe topology. A valid hybrid needs an
explicit registered mapping and a camera/frame transform, then ablations on
held-out scans. The current local smoke run provides neither mapping nor
accuracy evidence.

## Next experiment decision

Do not tune against a public leaderboard score from a different benchmark.
First choose one accessible scan-backed primary cohort and freeze its exact
image/scan pairs and evaluation protocol. The existing iBUG 3dMDLab cohort has
real image/scan pairing but only four independent subjects, so it remains a
pilot and cannot support a broad SOTA claim. A larger access-controlled cohort
or a benchmark-access agreement is needed for a robust external claim.
REALY is also agreement-gated: its official repository instructs users to
sign the Headspace agreement to obtain the 100-scan benchmark. It is not
counted as immediately accessible. Its evaluation design remains useful for
the nasal-region protocol, but it cannot supply data for this run without
authorization.

## Follow-up benchmark review (2026-12-24)

I rechecked the live NeRSemble v2 single-view track and the official
Pixel3DMM implementation. The current posed-track ordering shown by the
benchmark is RealDenseFace (Chamfer L1 1.610 mm; L2 1.086 mm; normal
similarity 0.8857), Pixel3DMM (1.659; 1.118; 0.8847), PartFusionMI (1.700;
1.145; 0.8860), then PartFusion (1.868; 1.256; 0.8828). The evaluator uses
ground-truth-point-cloud-to-mesh one-way Chamfer after seven-landmark
Kabsch-Umeyama initialization and ICP. These results are the right reference
for choosing a serious **single-view** comparison, but still cannot rank the
five-view Face Studio system: different inputs, data, expression protocol,
alignment, and sampling. Add a separate nose-region score to any project
evaluation because this leaderboard's reported geometry scores are global.

Pixel3DMM is a credible executable comparison target, not just a paper result:
its official repository documents both single-image and discontinuous
multi-image fitting and exports FLAME meshes. Its official license is CC
BY-NC 4.0, while it depends on separately licensed FLAME/MICA assets and
bundled preprocessing weights. The repository's existence therefore does not
mean exact inference is ready in this workspace; the local reproduction audit
still reports missing assets. NeRSemble v2 supplies 391 single-view images
from 20 people and posed/neutral multiview-stereo ground-truth point clouds,
but downloading inputs requires an access application and acceptance of its
terms. It is not currently an accessible local test cohort.

The practical research path is now:

1. Keep the strongest locally supported candidate frozen: the five-view
   surface-aware area-guard corrector, optionally paired with the
   UVFaceFusion-predicted alar ratio. On the reused 11-person RealDenseFace
   validation cohort, its geometry is better than UVFaceFusion, but the ratio
   hybrid copies UVFaceFusion's ratio by construction. This is a Pareto
   result, not a demonstrated joint win or independent final test.
2. For an immediately runnable experiment, use the already staged
   scan-backed cohorts and compare the frozen candidate against the exact
   same-input baseline, reporting mesh geometry and the nose-specific
   dimensions separately. Do not tune further on the four-person 3dMDLab
   pilot.
3. For a paper-grade external claim, request NeRSemble or Stirling access;
   if approved, lock identities and compare identical single-view inputs with
   the official evaluator. Report posed and neutral tasks separately, and
   add a pre-registered nasal surface mask and scan-derived width/length/
   height/protrusion measurements. Keep the five-view method in its own
   matched-input track.
4. Continue the model-improvement experiment on training folds only. The next
   plausible improvement is image/view-conditioned nasal geometry confidence,
   since coordinate-only corrections and ratio-only warps trade off nose
   surface against individual dimensions. Accept it only if held-out scan
   geometry and nasal measurements improve together; otherwise keep the
   current candidate and record a negative result.

The live leaderboard's current leading methods do not by themselves tell us
how to beat them. A defensible win requires access to the same data and
evaluator, plus a model change selected without using test identities. Until
then, the current claim remains improvement over selected local baselines on
specific reused cohorts, not superiority over other research models.

## Sources checked 2026-12-24

- NeRSemble's [single-view reconstruction benchmark and live results](https://kaldir.vc.cit.tum.de/nersemble_benchmark/benchmark/svfr)
- NeRSemble's [v2 benchmark description and access steps](https://kaldir.vc.cit.tum.de/nersemble_benchmark/)
- NeRSemble's [single-view submission and evaluation instructions](https://kaldir.vc.cit.tum.de/nersemble_benchmark/benchmark/docs)
- Pixel3DMM's [official implementation and license](https://github.com/SimonGiebenhain/pixel3dmm)
- Pixel3DMM paper: [arXiv:2505.00615](https://arxiv.org/abs/2505.00615)
- REALY paper: [arXiv:2203.09729](https://arxiv.org/abs/2203.09729)


# W96 report: DenseMarks stereo path and input-contract fit

## Audit question

Does the released DenseMarks implementation contain a supported stereo reconstruction path that can be evaluated under Face Studio's five-uncalibrated-RGB input contract?

## Evidence

The official GitHub repository tree contains the model/training modules, preprocessing tools, and `dense_marks_model.py`, but no stereo triangulation or reconstruction module. Its README documents the network's 512×512 RGB input and canonical UVW output. The project page describes stereo triangulation from two or more images **with known camera poses and intrinsics**. The paper appendix describes a DLT-based point reconstruction over downsampled UVW maps, but that is not present as a runnable official implementation in the public repository.

The campaign's RDF-232 and production input contract does not provide calibrated camera poses as model input. Reimplementing the appendix's DLT from its prose would be a new method, and evaluating with rig calibration would be a calibrated upper-bound study rather than a five-uncalibrated-RGB result. Neither can be called a reproduction of the production input path.

## Decision

Do not start an RDF-232 stereo job from the available repository and do not treat W95's anchor-label agreement as 3D geometry evidence. DenseMarks remains a viable teacher/model research lead for dense correspondence, but a faithful stereo benchmark needs either an authorized implementation plus a declared camera-pose source, or a separately prespecified uncalibrated pose-estimation stage. The next exploration should return to the campaign's untested photometric refinement hypothesis and first establish its exact inputs, independent target, baseline, and null before any L4 run.

## Sources

- [Official DenseMarks source repository](https://github.com/diddone/densemarks)
- [DenseMarks project page, stereo reconstruction section](https://diddone.github.io/densemarks/)
- [ICLR 2026 paper](https://openreview.net/forum?id=KOvRxAMBzV)

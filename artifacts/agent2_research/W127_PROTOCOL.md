# W127 protocol: one-ring diffusion of the post-fusion anchor correction

## Question and hypothesis

W125's direct post-fusion 3D anchor transfer improved exact scan RMS and `refRatio`, but only 87.47% mean displacement was retained by the topology guard and the `baryRef` CI crossed zero. W127 tests whether spreading half of each anchor correction to its one-ring neighbors reduces the local deformation while retaining the same four exact anchor positions and the scan/ratio benefits.

## Frozen intervention

Start from each subject's W77 local fused mesh and the same subject's raw fused mesh from the W124 cache. For anchors [129, 358, 133, 362], compute each 3D delta `raw - local`. Set each anchor to its raw 3D position. For each non-anchor vertex sharing a triangle with one or more anchors, add 0.5 times the mean delta of its adjacent anchors. Leave all other vertices at the W77 local position. Apply the same B0-relative local-Jacobian topology guard. Do not use any scan or target data in the intervention, and do not tune the diffusion weight.

## Evaluation

Compare with raw, W77 local, W125 direct 3D anchor transfer, W124 blend/full-anchor arms, and the subject-deranged residual null. Report whole/nose RMSE, exact registered 5,023-triangle scan RMS, `refRatio` APE, `baryRef` APE, `tgtRatio`, local support, topology retention, and flips. Use 10,000 paired subject-bootstrap resamples over all 232 RDF-232 subjects. RDF-11 and established external scan cohorts stay unopened.

## Gate and limits

Use the same frozen W125 gate: scan gain over raw, scan noninferiority to local within +0.05 mm, whole/nose noninferiority to raw within +0.05 mm, no ratio APE regression versus raw, scan gain over shuffled null, >=90% support, and zero retained flips. This is an RDF-232 synthetic fixed-photo development result only; no promotion follows.

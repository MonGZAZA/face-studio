# W119 protocol — face-specific detector support on frozen RGB crops

## Question

Is W118's 18/45 MediaPipe Pose detection rate specific to applying a body-pose task to tight face crops? Measure support from Google's MediaPipe Face Landmarker on exactly the same RGB crops.

## Fixed procedure

- Verify all 45 W115 crop hashes. Do not alter crops or masks.
- Download the official MediaPipe Face Landmarker float16 v1 task asset to Colab scratch; record its byte count and SHA-256. Keep the asset on Colab.
- Run Face Landmarker in image mode on each RGB crop only. Store all image-only detection boxes/counts for all 45 views before reading any XMP or scan.
- Then compare the frozen detector boxes with the same fixed-XMP top-six-percent LOD2 head proxy used in W118. Report support and box metrics; do not adjust boxes or W115 scores.

## Boundary

W119 tests detector support on already selected crops. It is not a new view-selection policy, model-accuracy experiment, alignment correction, or CGF 5,023-point result. Low or absent detection must remain visible in the output.

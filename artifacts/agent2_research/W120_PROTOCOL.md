# W120 protocol — face detection on the original selected source photos

## Question

Does Face Landmarker detection support improve when it sees the original source image, rather than the frozen tight crop? This tests crop-context loss without changing the selected cameras or the W115 model inputs.

## Fixed procedure

- Use only the 45 camera filenames already frozen in W115. Verify each extracted JPEG's SHA-256 against its W115 source-image hash and each archive's byte count against W109 metadata.
- Download one paired HSRD photo archive at a time to Colab scratch. Run the W119 official Face Landmarker in image mode on each selected original JPEG after resizing so its longest dimension is at most 1,600 px; map detector boxes back into original image coordinates.
- Process all 45 RGB images and write/freeze the compact source-only detection table before opening any XMP or mesh. Delete each downloaded source archive after processing.
- Then compare original-image detections with the fixed W115 crop rectangle, saved W119 crop detector boxes, and fixed-XMP projected top-six-percent LOD2 head proxy. No crop or score changes.

## Boundary

W120 measures detector/context behavior on already selected images. It cannot choose new views, recenter crops, fit registration, or change W115 metric-depth results. All archives and model assets stay on Colab; collect compact JSON only.

# Third-Party Notices

This repository references and optionally executes the following open-source models and libraries under the Apache License, Version 2.0:

## Google GLR-v4 (`google/glr-v4`)
- **Copyright:** Copyright 2026 Google LLC
- **License:** Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
- **Assets referenced:** `v4_0/tflite/glr_head_small/model.tflite` (`SHA-256: 3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174`), `v4_0/tflite/glr_head_large/model.tflite` (`SHA-256: 78a9d416fa61f290d0c1a22be8a60626e0b6ce4befab048b8f8ba0e5039459cc`), `metadata.json`.
- **Modifications:** Unmodified inference weights; wrapped with Face Studio's modular ROI cropping and inverse-affine unmapping adapter (`src/reconstruct/glrLiteRtBrowser.ts`).

## Google GNM-v4 (`google/gnm-v4`)
- **Copyright:** Copyright 2026 Google LLC
- **License:** Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
- **Assets referenced:** `v4_0/gnm_head.npz` (`SHA-256: 89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44`).
- **Modifications:** Neutral 663-vertex facial subset aligned offline to the canonical 468-vertex millimeter frame for research evaluation.

## LiteRT.js (`@litertjs/core`)
- **Copyright:** Copyright 2026 Google LLC
- **License:** Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
- **Package:** `@litertjs/core@2.6.0` (WebGPU / WebNN / XNNPACK WASM browser runtime).
- **Modifications:** None; imported dynamically inside `src/reconstruct/glrLiteRtBrowser.ts`.

## MediaPipe Tasks Vision (`@mediapipe/tasks-vision`)
- **Copyright:** Copyright The MediaPipe Authors / Google LLC
- **License:** Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
- **Role:** Live 60 fps camera preview & face detection box scout.

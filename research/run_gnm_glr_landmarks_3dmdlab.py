"""Predict scan-blind GNM GLR iBUG-68 landmarks on local 3dMDLab photos."""
from __future__ import annotations

import hashlib
import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from gnm.prediction.models import catalog
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_landmarks, gnm_numpy


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
COHORT = DATA / "3dmdlab-real"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["edge_xxs", "vit_large"], default="edge_xxs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ["GNM_PREDICTION_CACHE_DIR"] = str((DATA / "gnm-cache").resolve())
    model = landmarks.LandmarkModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset(args.preset),
    )
    glr_vertex_ids = np.asarray(model.decoder.metadata.landmark_indices, dtype=np.int64)
    if glr_vertex_ids.shape != (729,):
        raise ValueError(f"Expected 729 GLR landmark vertices, got {glr_vertex_ids.shape}")

    shape = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
    )
    neutral_vertices = shape(
        identity=np.zeros(shape.identity_dim, dtype=np.float32),
        expression=np.zeros(shape.expression_dim, dtype=np.float32),
        rotations=np.zeros((shape.num_joints, 3), dtype=np.float32),
        translation=np.zeros(3, dtype=np.float32),
    )
    sparse = gnm_landmarks.load_landmarks(gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68)
    sparse_points = np.einsum(
        "ij,ijk->ik", sparse.weights, neutral_vertices[sparse.indices]
    )
    mapping_distance, sparse_to_glr = cKDTree(neutral_vertices[glr_vertex_ids]).query(sparse_points)
    if len(set(sparse_to_glr.tolist())) != 68:
        raise ValueError("Sparse iBUG-68 landmarks did not map uniquely to GLR points")

    detector = iterative_detector.IterativeDetector(model=model)
    rows = []
    for image_path in sorted((COHORT / "captures").glob("*/*.png")):
        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        boxes = detector.predict_from_image(image)
        if len(boxes) != 1:
            raise RuntimeError(f"Expected one face for {image_path}, got {len(boxes)}")
        roi = model.roi_from_box(boxes[0])
        prediction = model.predict_from_image(image, roi=roi)
        coordinates = np.asarray(prediction.image_coordinates[0], dtype=np.float64)
        sigmas = np.asarray(prediction.image_sigmas[0], dtype=np.float64)
        rows.append({
            "subject": int(image_path.parent.name),
            "view": int(image_path.stem),
            "input": str(image_path.resolve()),
            "imageSha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "landmarks": coordinates[sparse_to_glr].tolist(),
            "sigmas": sigmas[sparse_to_glr].tolist(),
        })

    output = {
        "detector": f"Google GNM Head Prediction GLR v4 {args.preset}",
        "preset": args.preset,
        "sourceCommit": "69a73d4",
        "landmarkDefinition": "GNM HEAD_SPARSE_68 mapped by nearest canonical GNM vertex to GLR's 729 landmark vertices",
        "mappingGlrIndices": sparse_to_glr.tolist(),
        "mappingDistanceMm": (mapping_distance * 1000).tolist(),
        "mappingMedianDistanceMm": float(np.median(mapping_distance) * 1000),
        "mappingMaxDistanceMm": float(np.max(mapping_distance) * 1000),
        "scanUsedAtInference": False,
        "rows": rows,
    }
    out = args.output or (DATA / "gnm-3dmdlab" / f"glr-{args.preset}-ibug68-predictions.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "images": len(rows),
        "mappingMedianDistanceMm": output["mappingMedianDistanceMm"],
        "mappingMaxDistanceMm": output["mappingMaxDistanceMm"],
        "scanUsedAtInference": False,
        "output": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()

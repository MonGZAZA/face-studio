"""Run Google's released GNM GMR inference on one local image.

This is a reproducible smoke baseline for the GNM Head Prediction release.
The official ViT-L GMR checkpoint is downloaded on first use (about 1.87 GB).
The lightweight GLR edge_xxs model supplies the face ROI. No scan data enters
inference. This script writes the native GNM mesh and parameter predictions;
it does not perform scan alignment or score accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("research-data/gnm-cache"))
    args = parser.parse_args()

    image_path = args.input.resolve()
    output_path = args.output.resolve()
    cache_path = args.cache.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    cache_path.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["GNM_PREDICTION_CACHE_DIR"] = str(cache_path)

    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    height, width = image.shape[:2]
    shape = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
    )
    glr = landmarks.LandmarkModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset.EDGE_XXS,
    )
    gmr_model = gmr.GMRModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.GMRModelPreset.VIT_LARGE,
        signature="inference_with_camera_to_image",
    )

    boxes = iterative_detector.IterativeDetector(model=glr).predict_from_image(image)
    if len(boxes) != 1:
        raise RuntimeError(f"Expected one detected face, found {len(boxes)}")
    roi = gmr_model.roi_from_box(boxes[0])
    image_intrinsics = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
    prediction = gmr_model.predict_from_rois(
        [image], [roi], camera_to_image=image_intrinsics.crop([roi])
    )
    vertices = shape(
        identity=prediction.identity[0],
        expression=prediction.expression[0],
        rotations=prediction.rotations[0],
        translation=prediction.translation[0],
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=shape.triangles, process=False)
    mesh.export(output_path)
    metadata = {
        "model": "Google GNM Head Prediction GMR ViT-L, GNM Shape v4 Head",
        "sourceCommit": "69a73d4",
        "input": str(image_path),
        "inputShape": list(image.shape),
        "roi": {
            "sourceTopLeft": np.asarray(roi.source_rectangle.top_left).tolist(),
            "sourceSize": np.asarray(roi.source_rectangle.size).tolist(),
            "destinationTopLeft": np.asarray(roi.destination_rectangle.top_left).tolist(),
            "destinationSize": np.asarray(roi.destination_rectangle.size).tolist(),
        },
        "vertices": int(len(vertices)),
        "faces": int(len(shape.triangles)),
        "identity": prediction.identity[0].tolist(),
        "expression": prediction.expression[0].tolist(),
        "rotations": prediction.rotations[0].tolist(),
        "translationMeters": prediction.translation[0].tolist(),
        "mesh": str(output_path),
        "scanUsedAtInference": False,
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in metadata.items() if k not in {"identity", "expression", "rotations"}}, indent=2))


if __name__ == "__main__":
    main()

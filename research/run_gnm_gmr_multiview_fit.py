"""Fit one shared GNM identity to a directory of same-person images.

This is the official GNM Prediction same-person multi-image fitting pipeline
with the released GLR EdgeXXS and GMR ViT-L models. Outputs remain in the
ignored research-data directory; scan files are never loaded here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import trimesh

from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter import forward
from gnm.prediction.fitter import parameters as parameters_module
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box as box_processor
from gnm.prediction.fitter.processors import gmr as gmr_processor
from gnm.prediction.fitter.processors import intrinsics
from gnm.prediction.fitter.processors import landmark_weights
from gnm.prediction.fitter.processors import landmarks as landmarks_processor
from gnm.prediction.fitter.processors import pipeline as pipeline_module
from gnm.prediction.fitter.processors import pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_jax, gnm_numpy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("research-data/gnm-cache"))
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    cache_dir = args.cache.resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    os.environ["GNM_PREDICTION_CACHE_DIR"] = str(cache_dir)
    sample = sample_data_loader.load_sample(input_dir)
    if sample.scenario is not scenario.Scenario.SINGLE_PERSON_IMAGES:
        raise ValueError(f"Expected a multi-image set, got {sample.scenario.value}")

    landmark_model = landmarks.LandmarkModel.from_remote(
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
    gnm_np = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM,
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
    )
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)

    detector = iterative_detector.IterativeDetector(model=landmark_model)
    builder = collection_builder.CollectionBuilder.from_scenario(
        sample.scenario, gnm_np=gnm_np, image_processor=sample.image_processor
    )
    stages = presets.same_person_preset()
    if args.steps != 2000:
        from dataclasses import replace
        stages = (replace(stages[0], num_steps=args.steps),)
    fitter = first_order_fitter.FirstOrderFitter(
        stages=stages,
        forward_fn=lambda parameters, collection: forward.landmark_fitting_forward(
            gnm_jnp=gnm_jnp, parameters=parameters, collection=collection
        ),
        losses=face_losses.build_face_loss(gnm_np=gnm_np),
        verbose=True,
    )
    pipeline = pipeline_module.ProcessorPipeline(
        processors=(
            builder.processors[0],
            box_processor.IndependentImageBoxProcessor(detector=detector),
            landmarks_processor.DenseLandmarksProcessor(
                model=landmark_model, refinement_steps=0
            ),
            *builder.processors[1:],
            landmark_weights.OutOfFrameWeightsProcessor(),
            intrinsics.IntrinsicsFromImageSizeProcessor(),
            gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
            pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
            fitter,
        )
    )
    observations, fitted = pipeline.process(
        collection_module.Collection(), parameters_module.FittingParameters()
    )
    del observations

    params = fitted.gnm
    identity = np.asarray(params.identity.value)[0, 0, 0]
    expressions = np.asarray(params.expression.value)
    rotations = np.asarray(params.rotations.value)
    translations = np.asarray(params.translation.value)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index, image_path in enumerate(sample.media_paths):
        expr = expressions[0, index, 0]
        rotation = rotations[0, index, 0]
        translation = translations[0, index, 0]
        vertices = gnm_np(
            identity=identity,
            expression=expr,
            rotations=rotation,
            translation=translation,
        )
        mesh_path = output_dir / f"view{index}.ply"
        trimesh.Trimesh(
            vertices=np.asarray(vertices), faces=gnm_np.triangles, process=False
        ).export(mesh_path)
        outputs.append({
            "view": index,
            "input": str(image_path),
            "inputSha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "mesh": str(mesh_path),
            "vertices": int(len(vertices)),
            "faces": int(len(gnm_np.triangles)),
            "expression": expr.tolist(),
            "rotations": rotation.tolist(),
            "translation": translation.tolist(),
        })
    metadata = {
        "model": "Google GNM Head Prediction shared identity same-person fitting",
        "sourceCommit": "69a73d4",
        "scenario": sample.scenario.value,
        "steps": args.steps,
        "identity": identity.tolist(),
        "scanUsedAtInference": False,
        "outputs": outputs,
    }
    (output_dir / "fit.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in metadata.items() if k != "identity"}, indent=2))


if __name__ == "__main__":
    main()

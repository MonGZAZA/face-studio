"""Run GNM same-person fitting with subject-held-out GLR 2D bias correction."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import trimesh

from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter import forward
from gnm.prediction.fitter import parameters as parameters_module
from gnm.prediction.fitter import pytree
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import base as base_module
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


@pytree.pytree_dataclass
class Sparse68BiasProcessor(base_module.Processor):
    """Apply a fixed normalized bias to the 68 iBUG points inside GLR output."""

    glr_indices: np.ndarray = pytree.field(pytree_node=False)
    bias: np.ndarray = pytree.field(pytree_node=False)

    def process(self, collection, parameters):
        landmarks_obj = collection.landmarks
        points = np.asarray(landmarks_obj.points, dtype=np.float32)
        selected = points[..., self.glr_indices, :]
        left = selected[..., 39, :]
        right = selected[..., 42, :]
        center = (left + right) * 0.5
        iod = np.linalg.norm(left - right, axis=-1)
        if not np.isfinite(iod).all() or np.any(iod <= 1e-6):
            raise ValueError("Degenerate GLR inner-canthal distance")
        normalized = (selected - center[..., None, :]) / iod[..., None, None]
        corrected = center[..., None, :] + (
            normalized + self.bias[None, None, None, :, :]
        ) * iod[..., None, None]
        updated = points.copy()
        updated[..., self.glr_indices, :] = corrected
        return collection.replace(
            landmarks=landmarks_obj.replace(points=jnp.asarray(updated))
        ), parameters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--bias-file", type=Path,
        default=Path("research-data/gnm-3dmdlab/glr-vit_large-2d-comparison.json"),
    )
    parser.add_argument("--cache", type=Path, default=Path("research-data/gnm-cache"))
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    subject = int(input_dir.name)
    bias_metadata = json.loads(args.bias_file.read_text(encoding="utf-8"))
    fold = bias_metadata["foldCorrections"][str(subject)]
    training_subjects = [int(value) for value in fold["trainingSubjects"]]
    if subject in training_subjects:
        raise ValueError("Bias training fold contains the held-out subject")
    bias = np.asarray(fold["gnm68NormalizedBias"], dtype=np.float32)
    glr_indices = np.asarray(bias_metadata["glrIndicesForIbug68"], dtype=np.int32)
    if bias.shape != (68, 2) or glr_indices.shape != (68,) or len(set(glr_indices.tolist())) != 68:
        raise ValueError("Expected unique GLR indices and a 68x2 bias")
    if args.steps < 1:
        raise ValueError("--steps must be positive")

    os.environ["GNM_PREDICTION_CACHE_DIR"] = str(args.cache.resolve())
    sample = sample_data_loader.load_sample(input_dir)
    if sample.scenario is not scenario.Scenario.SINGLE_PERSON_IMAGES:
        raise ValueError(f"Expected same-person images, got {sample.scenario.value}")
    landmark_model = landmarks.LandmarkModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset.VIT_LARGE,
    )
    gmr_model = gmr.GMRModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.GMRModelPreset.VIT_LARGE,
        signature="inference_with_camera_to_image",
    )
    gnm_np = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM, version=gnm_numpy.GNMMajorVersion.V4,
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
            Sparse68BiasProcessor(glr_indices=glr_indices, bias=bias),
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
        expression = expressions[0, index, 0]
        rotation = rotations[0, index, 0]
        translation = translations[0, index, 0]
        vertices = gnm_np(
            identity=identity, expression=expression,
            rotations=rotation, translation=translation,
        )
        mesh_path = output_dir / f"view{index}.ply"
        trimesh.Trimesh(
            vertices=np.asarray(vertices), faces=gnm_np.triangles, process=False
        ).export(mesh_path)
        outputs.append({
            "view": index,
            "input": str(image_path),
            "mesh": str(mesh_path),
            "vertices": int(len(vertices)),
            "faces": int(len(gnm_np.triangles)),
        })
    metadata = {
        "model": "Google GNM Head Prediction shared identity fit with held-out GLR landmark bias correction",
        "sourceCommit": "69a73d4",
        "scenario": sample.scenario.value,
        "steps": args.steps,
        "biasCorrection": "Mean normalized iBUG-68 GLR residual learned on other three 3dMDLab subjects; all images of held-out subject excluded.",
        "biasTrainingSubjects": training_subjects,
        "scanUsedAtInference": False,
        "identity": identity.tolist(),
        "outputs": outputs,
    }
    (output_dir / "fit.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in metadata.items() if key != "identity"}, indent=2))


if __name__ == "__main__":
    main()

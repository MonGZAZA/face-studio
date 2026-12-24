"""Subject-held-out image-conditioned sparse endpoint correction on 3DWF.

This is a research-only probe using the 3DWF Kinect-derived 3D landmarks.
Each outer fold holds out identities. For each subject, the mesh is aligned
with the two eye centers and left mouth corner; nose tip and right mouth
corner are the held-out endpoints. A ridge model predicts the residuals from
the three RGB views' frozen DINOv2 features. It tests whether the existing
surface-trained corrector can be improved by small-domain endpoint adaptation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.transform import Rotation

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
from score_3dwf_dense_pilot import similarity, transform
from train_global_image_shape_corrector import GlobalFeatureCorrector
from train_realdenseface_topology_regularized_corrector import SCALE_MM

DATA = ROOT / "research-data"
MESH_FILE = DATA / "3dwf-full-fusion-meshes.json"
LABEL_FILE = DATA / "3dwf-mark1-mediapipe-landmarks.json"
MANIFEST_FILE = DATA / "3dwf-dense-capture" / "input-manifest.json"
SURFACE_CHECKPOINT = DATA / "skullptor-normal-estimator" / "global-image-surface-shape-weight0p05-best.pt"
OUTPUT = DATA / "3dwf-endpoint-residual-ridge-cv.json"
MESH_OUTPUT = DATA / "3dwf-endpoint-residual-ridge-cv-meshes.json"
STABLE_IDS = np.asarray((33, 133, 362, 263, 61, 291, 1), dtype=np.int64)
ANCHOR_SOURCE_IDS = np.asarray((0, 1, 2), dtype=np.int64)
ANCHOR_TARGET_IDS = np.asarray((0, 1, 3), dtype=np.int64)
TARGET_SOURCE_IDS = np.asarray((4, 3), dtype=np.int64)  # nose tip, right mouth corner
TARGET_GT_IDS = np.asarray((2, 4), dtype=np.int64)
RIDGE_ALPHAS = (1., 10., 100., 1000., 10000.)
MESH_FIELD_SIGMA_MM = 12.


def stable_points(vertices: np.ndarray) -> np.ndarray:
    selected = vertices[STABLE_IDS]
    return np.stack((selected[0:2].mean(0), selected[2:4].mean(0),
                     selected[4], selected[5], selected[6]))


def fold_id(subject: int, folds: int, namespace: str) -> int:
    digest = hashlib.sha256(f"{namespace}:{subject}".encode()).hexdigest()
    return int(digest[:12], 16) % folds


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float):
    mean_x = x.mean(axis=0)
    std_x = x.std(axis=0)
    std_x[std_x < 1e-5] = 1.
    z = (x - mean_x) / std_x
    mean_y = y.mean(axis=0)
    centered_y = y - mean_y
    kernel = z @ z.T
    dual = np.linalg.solve(kernel + alpha * np.eye(len(x)), centered_y)
    return mean_x, std_x, mean_y, z.T @ dual


def predict_ridge(model, x: np.ndarray) -> np.ndarray:
    mean_x, std_x, mean_y, coef = model
    return mean_y + ((x - mean_x) / std_x) @ coef


def mean_error(deltas: np.ndarray, residual: np.ndarray, iod: np.ndarray,
               indices: np.ndarray) -> float:
    # `deltas` is local to `indices` during inner-fold selection.
    adjusted = residual[indices] - deltas
    return float(np.mean(np.linalg.norm(adjusted.reshape(-1, 2, 3), axis=2) /
                         iod[indices, None] * 100.))


def paired_summary(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = candidate - baseline
    rng = np.random.default_rng(seed)
    draws = delta[rng.integers(0, len(delta), size=(50_000, len(delta)))].mean(axis=1)
    return {
        "baselineMeanPercentIod": float(baseline.mean()),
        "candidateMeanPercentIod": float(candidate.mean()),
        "candidateMinusBaseline": float(delta.mean()),
        "subjectBootstrap95": [float(v) for v in np.quantile(draws, (.025, .975))],
        "subjectsImproved": int((delta < 0).sum()),
        "subjectsWorsened": int((delta > 0).sum()),
    }


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("This DINOv2 evaluation requires CUDA")
    import timm

    encoder = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                                dynamic_img_size=True, num_classes=0).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    surface_model = GlobalFeatureCorrector().to(device).eval()
    surface_model.load_state_dict(torch.load(SURFACE_CHECKPOINT, map_location=device, weights_only=True))

    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    mesh_rows = {int(row["subject"]): row for row in json.loads(MESH_FILE.read_text(encoding="utf-8"))["rows"]}
    label_rows = {int(row["subject"]): row for row in json.loads(LABEL_FILE.read_text(encoding="utf-8"))["rows"]}
    manifest_rows = {int(row["subject"]): row for row in manifest["rows"]}
    subject_ids = sorted(set(mesh_rows) & set(label_rows) & set(manifest_rows))
    mean = torch.tensor((.485, .456, .406), device=device)[None, :, None, None]
    std = torch.tensor((.229, .224, .225), device=device)[None, :, None, None]

    pooled_features, raw_residuals, surface_residuals, iods = [], [], [], []
    surface_meshes, surface_alignment_scales, surface_alignment_rotations = [], [], []
    baseline_errors, surface_errors = [], []
    base_rows = []
    with torch.inference_mode():
        for subject in subject_ids:
            row = manifest_rows[subject]
            crops = []
            for photo in row["photos"]:
                path = DATA / "3dwf-dense-capture" / "captures" / str(subject) / photo["input_png"]
                with Image.open(path) as image:
                    image = image.convert("RGB")
                    width, height = image.size
                    side = min(width, height)
                    left, top = (width - side) // 2, (height - side) // 2
                    image = image.crop((left, top, left + side, top + side)).resize(
                        (256, 256), Image.Resampling.LANCZOS)
                    rgb = np.asarray(image, dtype=np.float32) / 255.
                crops.append(torch.from_numpy(rgb).permute(2, 0, 1))
            rgb = torch.stack(crops).to(device)
            rgb = F.interpolate(rgb, size=(252, 252), mode="bicubic", align_corners=False)
            tokens = encoder.forward_features((rgb - mean) / std)
            maps = tokens[:, 1:, :].reshape(3, 18, 18, 768).permute(0, 3, 1, 2)[None].contiguous()
            per_view = maps.mean(dim=(-1, -2))[0].cpu().numpy()
            pooled_features.append(np.concatenate((per_view.mean(axis=0), per_view.max(axis=0))))

            base_mm = np.asarray(mesh_rows[subject]["positionsCm"], dtype=np.float64).reshape(-1, 3) * 10.
            center = base_mm[[129, 358, 133, 362]].mean(axis=0)
            position = torch.as_tensor(((base_mm - center) / SCALE_MM).astype(np.float32),
                                       dtype=torch.float32, device=device)[None]
            predicted = base_mm + surface_model(maps, position)[0].cpu().numpy() * SCALE_MM
            truth = np.asarray(label_rows[subject]["ground_truth_landmarks_3d"], dtype=np.float64)
            iod = float(np.linalg.norm(truth[0] - truth[1]))
            base_points = stable_points(base_mm)
            scale, rotation, translation = similarity(base_points[ANCHOR_SOURCE_IDS], truth[ANCHOR_TARGET_IDS])
            aligned_base = scale * base_points @ rotation + translation
            baseline_residual = truth[TARGET_GT_IDS] - aligned_base[TARGET_SOURCE_IDS]
            iods.append(iod)
            baseline_errors.append(np.linalg.norm(baseline_residual, axis=1) / iod * 100.)

            corrected_points = stable_points(predicted)
            surface_scale, surface_rotation, surface_translation = similarity(
                corrected_points[ANCHOR_SOURCE_IDS], truth[ANCHOR_TARGET_IDS])
            aligned_corrected = surface_scale * corrected_points @ surface_rotation + surface_translation
            surface_residual = truth[TARGET_GT_IDS] - aligned_corrected[TARGET_SOURCE_IDS]
            raw_residuals.append(baseline_residual.reshape(6))
            surface_residuals.append(surface_residual.reshape(6))
            surface_meshes.append(predicted)
            surface_alignment_scales.append(surface_scale)
            surface_alignment_rotations.append(surface_rotation)
            surface_errors.append(np.linalg.norm(surface_residual, axis=1) / iod * 100.)
            base_rows.append({"subject": subject, "baselineTargetResidual": baseline_residual.tolist(),
                              "surfaceCorrectorTargetResidual": surface_residual.tolist()})
            if len(pooled_features) % 15 == 0:
                print(f"extracted DINO features for {len(pooled_features)}/{len(subject_ids)} subjects", flush=True)

    x = np.asarray(pooled_features, dtype=np.float64)
    raw_y = np.asarray(raw_residuals, dtype=np.float64)
    surface_y = np.asarray(surface_residuals, dtype=np.float64)
    iod_array = np.asarray(iods, dtype=np.float64)
    base_error = np.asarray(baseline_errors, dtype=np.float64)
    surface_error = np.asarray(surface_errors, dtype=np.float64)
    subject_array = np.asarray(subject_ids, dtype=np.int64)
    fold_ids = np.asarray([fold_id(subject, 5, "3dwf-endpoint-residual-ridge-v1") for subject in subject_ids])
    deltas_by_base = {}
    selections_by_base = {}
    for base_name, targets in (("FaceStudio", raw_y),
                               ("RealDenseFaceSurfaceCorrector", surface_y)):
        cv_delta = np.zeros_like(targets)
        selected_alpha_by_fold = []
        for outer_fold in range(5):
            outer_train = np.flatnonzero(fold_ids != outer_fold)
            outer_test = np.flatnonzero(fold_ids == outer_fold)
            inner_assign = np.asarray([fold_id(int(subject_array[i]), 4,
                                               f"3dwf-endpoint-inner-{base_name}-{outer_fold}") for i in outer_train])
            scores = []
            for alpha in RIDGE_ALPHAS:
                predictions = np.zeros((len(outer_train), 6), dtype=np.float64)
                for inner_fold in range(4):
                    fit = outer_train[inner_assign != inner_fold]
                    valid_local = np.flatnonzero(inner_assign == inner_fold)
                    valid = outer_train[inner_assign == inner_fold]
                    model = fit_ridge(x[fit], targets[fit], alpha)
                    predictions[valid_local] = predict_ridge(model, x[valid])
                scores.append((mean_error(predictions, targets, iod_array, outer_train), alpha))
            best_score, best_alpha = min(scores)
            model = fit_ridge(x[outer_train], targets[outer_train], best_alpha)
            cv_delta[outer_test] = predict_ridge(model, x[outer_test])
            selected_alpha_by_fold.append({"outerFold": outer_fold, "trainingSubjects": len(outer_train),
                                           "heldoutSubjects": len(outer_test), "selectedAlpha": best_alpha,
                                           "innerMeanEndpointErrorPercentIod": best_score})
            print(f"{base_name} outer fold {outer_fold + 1}/5 selected alpha={best_alpha:g}; "
                  f"train={len(outer_train)} heldout={len(outer_test)}", flush=True)
        deltas_by_base[base_name] = cv_delta
        selections_by_base[base_name] = selected_alpha_by_fold

    raw_ridge_delta = deltas_by_base["FaceStudio"]
    surface_ridge_delta = deltas_by_base["RealDenseFaceSurfaceCorrector"]
    raw_ridge_error = np.linalg.norm((raw_y - raw_ridge_delta).reshape(-1, 2, 3), axis=2) / iod_array[:, None] * 100.
    surface_ridge_error = np.linalg.norm((surface_y - surface_ridge_delta).reshape(-1, 2, 3), axis=2) / iod_array[:, None] * 100.
    pilot_mesh_data = json.loads((DATA / "3dwf-dense-pilot-meshes.json").read_text(encoding="utf-8"))
    faces = np.asarray(pilot_mesh_data["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    edge_array = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                                   faces[:, [2, 0]]), axis=0), axis=1), axis=0)
    anchor_vertex_ids = np.asarray((33, 133, 362, 263, 61), dtype=np.int64)
    triangle_i = np.arange(len(faces))
    corrected_meshes = []
    field_errors = []
    displacement_rows = []
    for index, subject in enumerate(subject_ids):
        vertices = surface_meshes[index].copy()
        rotation = surface_alignment_rotations[index]
        scale = surface_alignment_scales[index]
        endpoint_delta_local = surface_ridge_delta[index].reshape(2, 3) @ rotation.T / scale
        gaussian_fields = []
        for vertex_id, displacement in ((1, endpoint_delta_local[0]), (291, endpoint_delta_local[1])):
            distance = np.linalg.norm(vertices - vertices[vertex_id], axis=1)
            weights = np.exp(-.5 * (distance / MESH_FIELD_SIGMA_MM) ** 2)
            weights[anchor_vertex_ids] = 0.
            weights[vertex_id] = 1.
            gaussian_fields.append(weights[:, None] * displacement[None, :])
        corrected = vertices + gaussian_fields[0] + gaussian_fields[1]
        truth = np.asarray(label_rows[subject]["ground_truth_landmarks_3d"], dtype=np.float64)
        corrected_points = stable_points(corrected)
        corr_scale, corr_rotation, corr_translation = similarity(
            corrected_points[ANCHOR_SOURCE_IDS], truth[ANCHOR_TARGET_IDS])
        aligned = corr_scale * corrected_points @ corr_rotation + corr_translation
        residual = truth[TARGET_GT_IDS] - aligned[TARGET_SOURCE_IDS]
        field_errors.append(np.linalg.norm(residual, axis=1) / iod_array[index] * 100.)
        face_before = surface_meshes[index][faces]
        face_after = corrected[faces]
        normals_before = np.cross(face_before[:, 1] - face_before[:, 0],
                                  face_before[:, 2] - face_before[:, 0])
        normals_after = np.cross(face_after[:, 1] - face_after[:, 0],
                                 face_after[:, 2] - face_after[:, 0])
        orientation = np.einsum("ij,ij->i", normals_before, normals_after)
        before_edge = np.linalg.norm(surface_meshes[index][edge_array[:, 0]] -
                                     surface_meshes[index][edge_array[:, 1]], axis=1)
        after_edge = np.linalg.norm(corrected[edge_array[:, 0]] - corrected[edge_array[:, 1]], axis=1)
        displacement = np.linalg.norm(corrected - surface_meshes[index], axis=1)
        displacement_rows.append({
            "subject": int(subject),
            "maxVertexDisplacementMm": float(displacement.max()),
            "meanVertexDisplacementMm": float(displacement.mean()),
            "verticesOver1mm": int((displacement > 1.).sum()),
            "relativeTriangleOrientationReversals": int((orientation < 0).sum()),
            "edgeLengthChangeMm": {"medianAbsolute": float(np.median(np.abs(after_edge - before_edge))),
                                   "p95Absolute": float(np.quantile(np.abs(after_edge - before_edge), .95))},
        })
        corrected_meshes.append({"subject": int(subject), "positionsCm": (corrected / 10.).reshape(-1).tolist()})
    field_error = np.asarray(field_errors, dtype=np.float64)
    final_alpha = float(np.median([item["selectedAlpha"]
                                  for values in selections_by_base.values()
                                  for item in values]))
    final_surface_model = fit_ridge(x, surface_y, final_alpha)
    mean_alignment_rotation = Rotation.from_matrix(
        np.asarray(surface_alignment_rotations, dtype=np.float64)).mean().as_matrix()
    mean_alignment_scale = float(np.mean(surface_alignment_scales))
    result = {
        "dataset": "3DWF Marker1; paired Kinect RGB-D sparse 3D landmarks",
        "subjects": len(subject_ids),
        "protocol": "five-fold subject-held-out nested ridge selection; frozen DINOv2 features from three centered RGB crops; alignment on both eye centers and left mouth corner; score nose tip and right mouth corner",
        "features": "per-view spatially averaged DINOv2 tokens, aggregated by cross-view mean and max (1536 values)",
        "correction": "predict six residual coordinates for nose tip and right mouth corner; corresponding output can be applied as a local mesh endpoint field, but this report scores sparse landmarks only",
        "selection": {"outerFoldResultsByBase": selections_by_base, "candidateAlphas": list(RIDGE_ALPHAS)},
        "researchOnlyFullFit": {
            "baseModel": "RealDenseFaceSurfaceCorrector",
            "trainingSubjects": len(subject_ids),
            "ridgeAlpha": final_alpha,
            "featureMean": final_surface_model[0].tolist(),
            "featureStd": final_surface_model[1].tolist(),
            "targetMean": final_surface_model[2].tolist(),
            "coefficients": final_surface_model[3].tolist(),
            "meanAlignmentScale": mean_alignment_scale,
            "meanAlignmentRotation": mean_alignment_rotation.tolist(),
            "intendedUse": "research transfer diagnostic only; never deploy these 3DWF-derived coefficients",
        },
        "metrics": {
            "FaceStudio": {"nose": {"meanPercentIod": float(base_error[:, 0].mean()),
                                      "medianPercentIod": float(np.median(base_error[:, 0]))},
                           "rightMouth": {"meanPercentIod": float(base_error[:, 1].mean()),
                                          "medianPercentIod": float(np.median(base_error[:, 1]))}},
            "RealDenseFaceSurfaceCorrector": {"nose": {"meanPercentIod": float(surface_error[:, 0].mean()),
                                                        "medianPercentIod": float(np.median(surface_error[:, 0]))},
                                              "rightMouth": {"meanPercentIod": float(surface_error[:, 1].mean()),
                                                             "medianPercentIod": float(np.median(surface_error[:, 1]))}},
            "CrossValidatedDinoRidgeOnFaceStudio": {
                "nose": paired_summary(raw_ridge_error[:, 0], base_error[:, 0], 20301231),
                "rightMouth": paired_summary(raw_ridge_error[:, 1], base_error[:, 1], 20310101),
                "meanOfTwoEndpointsPercentIod": paired_summary(
                    raw_ridge_error.mean(axis=1), base_error.mean(axis=1), 20310102)},
            "CrossValidatedDinoRidgeOnSurfaceCorrector": {
                "nose": paired_summary(surface_ridge_error[:, 0], surface_error[:, 0], 20310103),
                "rightMouth": paired_summary(surface_ridge_error[:, 1], surface_error[:, 1], 20310104),
                "meanOfTwoEndpointsPercentIod": paired_summary(
                    surface_ridge_error.mean(axis=1), surface_error.mean(axis=1), 20310105)},
            "AppliedGaussianMeshFieldOnSurfaceCorrector": {
                "nose": paired_summary(field_error[:, 0], surface_error[:, 0], 20310106),
                "rightMouth": paired_summary(field_error[:, 1], surface_error[:, 1], 20310107),
                "meanOfTwoEndpointsPercentIod": paired_summary(
                    field_error.mean(axis=1), surface_error.mean(axis=1), 20310108)},
        },
        "limitations": [
            "3DWF references are sparse Kinect-derived landmarks, not dense Faro surface annotations.",
            "The experiment measures only held-out nose tip and right mouth corner after three-anchor alignment.",
            "The data are a controlled three-camera Kinect capture, not ordinary phone photos.",
            "No alar-width points are present, so the nasal-width / IOD ratio is not evaluated.",
        ],
        "rows": [{"subject": int(subject), "outerFold": int(fold),
                  "baselineErrorsPercentIod": base_error[i].tolist(),
                  "surfaceCorrectorErrorsPercentIod": surface_error[i].tolist(),
                  "rawRidgeErrorsPercentIod": raw_ridge_error[i].tolist(),
                  "surfaceRidgeErrorsPercentIod": surface_ridge_error[i].tolist(),
                  "rawRidgePredictedResidual": raw_ridge_delta[i].reshape(2, 3).tolist(),
                  "surfaceRidgePredictedResidual": surface_ridge_delta[i].reshape(2, 3).tolist(),
                  "meshFieldEndpointErrorsPercentIod": field_error[i].tolist(),
                  "meshDisplacementAudit": displacement_rows[i]}
                 for i, (subject, fold) in enumerate(zip(subject_ids, fold_ids, strict=True))],
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    MESH_OUTPUT.write_text(json.dumps({
        "dataset": "3DWF Marker1 three-view FaceStudio mesh corrected by nested-CV ridge endpoint fields",
        "subjects": len(corrected_meshes),
        "field": {"type": "Gaussian local displacement around MediaPipe vertex 1 (nose) and 291 (right mouth)",
                  "sigmaMm": MESH_FIELD_SIGMA_MM, "anchorsHeldFixed": anchor_vertex_ids.tolist(),
                  "crossValidation": "per-subject out-of-fold predictions; each model trained without the subject"},
        "rows": corrected_meshes,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "subjects": len(subject_ids),
                      "metrics": result["metrics"], "folds": selections_by_base}, indent=2))


if __name__ == "__main__":
    main()

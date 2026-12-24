"""Train a domain-balanced endpoint residual model on scan and Kinect labels.

This combines dense RealDenseFace training scans with sparse 3DWF Kinect
landmarks. It uses the existing RealDenseFace surface corrector as the base,
predicts normalized nose-tip/right-mouth residuals from frozen DINOv2 image
features, and validates by holding out identities independently in both
source domains. The full fit is research-only and is later checked on 3dMDLab.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
from score_3dwf_dense_pilot import similarity
from train_global_image_shape_corrector import GlobalFeatureCorrector
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES
from train_realdenseface_topology_regularized_corrector import SCALE_MM, load_records

DATA = ROOT / "research-data"
CHECKPOINT = DATA / "skullptor-normal-estimator" / "global-image-surface-shape-weight0p05-best.pt"
MODEL_OUTPUT = DATA / "multidomain-endpoint-residual-ridge-model.json"
REPORT_OUTPUT = DATA / "multidomain-endpoint-residual-ridge-cv.json"
MESH_FILE = DATA / "3dwf-full-fusion-meshes.json"
LABEL_FILE = DATA / "3dwf-mark1-mediapipe-landmarks.json"
MANIFEST_FILE = DATA / "3dwf-dense-capture" / "input-manifest.json"
ANCHOR_IDS = np.asarray((33, 133, 362, 263, 61, 291, 1), dtype=np.int64)
SOURCE_ANCHORS = np.asarray((0, 1, 2), dtype=np.int64)  # both eyes and left mouth corner
TARGET_ANCHORS = np.asarray((0, 1, 3), dtype=np.int64)
SOURCE_ENDPOINTS = np.asarray((4, 3), dtype=np.int64)  # nose tip and right mouth corner
TARGET_ENDPOINTS = np.asarray((2, 4), dtype=np.int64)
ALPHAS = (.01, .1, 1., 10., 100.)


def stable_points(vertices: np.ndarray) -> np.ndarray:
    selected = vertices[ANCHOR_IDS]
    return np.stack((selected[:2].mean(axis=0), selected[2:4].mean(axis=0),
                     selected[4], selected[5], selected[6]))


def aggregate_features(maps: np.ndarray) -> np.ndarray:
    per_view = np.asarray(maps, dtype=np.float32).mean(axis=(-1, -2))
    return np.concatenate((per_view.mean(axis=0), per_view.max(axis=0))).astype(np.float64)


def identity_fold(domain: str, subject: int, folds: int, namespace: str) -> int:
    digest = hashlib.sha256(f"{namespace}:{domain}:{subject}".encode()).hexdigest()
    return int(digest[:12], 16) % folds


def weighted_ridge(x: np.ndarray, y: np.ndarray, domains: np.ndarray, alpha: float):
    unique = np.unique(domains)
    weights = np.zeros(len(domains), dtype=np.float64)
    for domain in unique:
        indices = domains == domain
        weights[indices] = .5 / int(indices.sum())
    mean_x = np.average(x, axis=0, weights=weights)
    var_x = np.average((x - mean_x) ** 2, axis=0, weights=weights)
    std_x = np.sqrt(var_x)
    std_x[std_x < 1e-5] = 1.
    z = (x - mean_x) / std_x
    mean_y = np.average(y, axis=0, weights=weights)
    root_weight = np.sqrt(weights)[:, None]
    z_weighted = z * root_weight
    y_weighted = (y - mean_y) * root_weight
    kernel = z_weighted @ z_weighted.T
    dual = np.linalg.solve(kernel + alpha * np.eye(len(x)), y_weighted)
    coefficients = z_weighted.T @ dual
    return mean_x, std_x, mean_y, coefficients


def predict(model, x: np.ndarray) -> np.ndarray:
    mean_x, std_x, mean_y, coefficients = model
    return mean_y + ((x - mean_x) / std_x) @ coefficients


def metric_errors(prediction: np.ndarray, target_residual: np.ndarray,
                  base_iod: np.ndarray, reference_iod: np.ndarray,
                  alignment_scale: np.ndarray, alignment_rotation: np.ndarray,
                  indices: np.ndarray) -> np.ndarray:
    local_delta = prediction.reshape(-1, 2, 3) * base_iod[indices, None, None]
    target_delta = np.asarray([
        alignment_scale[i] * local_delta[j] @ alignment_rotation[i]
        for j, i in enumerate(indices)
    ])
    return np.linalg.norm(target_residual[indices] - target_delta, axis=2) / \
        reference_iod[indices, None] * 100.


def balanced_score(prediction: np.ndarray, target_residual: np.ndarray,
                   base_iod: np.ndarray, reference_iod: np.ndarray,
                   alignment_scale: np.ndarray, alignment_rotation: np.ndarray,
                   domains: np.ndarray, indices: np.ndarray) -> float:
    errors = metric_errors(prediction, target_residual, base_iod, reference_iod,
                           alignment_scale, alignment_rotation, indices).mean(axis=1)
    return float(np.mean([errors[domains[indices] == domain].mean()
                          for domain in np.unique(domains[indices])]))


def paired_summary(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = candidate - baseline
    rng = np.random.default_rng(seed)
    draws = delta[rng.integers(0, len(delta), size=(50_000, len(delta)))].mean(axis=1)
    return {"baselineMeanPercentIod": float(baseline.mean()),
            "candidateMeanPercentIod": float(candidate.mean()),
            "candidateMinusBaseline": float(delta.mean()),
            "subjectBootstrap95": [float(v) for v in np.quantile(draws, (.025, .975))],
            "subjectsImproved": int((delta < 0).sum()), "subjectsWorsened": int((delta > 0).sum())}


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("DINOv2 endpoint training requires CUDA")
    import timm

    model = GlobalFeatureCorrector().to(device).eval()
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    encoder = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                                dynamic_img_size=True, num_classes=0).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)

    all_x, all_y, all_domains, all_subjects = [], [], [], []
    metric_residuals, base_iods, reference_iods = [], [], []
    alignment_scales, alignment_rotations = [], []
    dense_mesh_bases, dense_mesh_targets = {}, {}
    records, _, _, _ = load_records()
    dense_features = np.load(FEATURES, mmap_mode="r")
    real_records = [record for record in records if record["split"] == "train"]
    with torch.inference_mode():
        for record in real_records:
            feature_maps = np.asarray(dense_features[record["feature_indices"]], dtype=np.float32)[[0, 4]]
            feature = aggregate_features(feature_maps)
            base_mm = np.asarray(record["base_mm"], dtype=np.float64)
            center = (base_mm[129] + base_mm[358] + base_mm[133] + base_mm[362]) / 4.
            position = ((base_mm - center) / SCALE_MM).astype(np.float32)
            tensor_maps = torch.from_numpy(feature_maps).to(device)[None]
            tensor_position = torch.from_numpy(position).to(device)[None]
            corrected = base_mm + model(tensor_maps, tensor_position)[0].cpu().numpy() * SCALE_MM
            target_mm = np.asarray(record["target_mm"], dtype=np.float64)
            corrected_stable = stable_points(corrected)
            iod = float(np.linalg.norm(corrected_stable[0] - corrected_stable[1]))
            target_stable = stable_points(target_mm)
            reference_iod = float(np.linalg.norm(target_stable[0] - target_stable[1]))
            residual_metric = target_mm[[1, 291]] - corrected[[1, 291]]
            dense_mesh_bases[int(record["subject"])] = corrected
            dense_mesh_targets[int(record["subject"])] = target_mm
            residual = residual_metric / iod
            all_x.append(feature); all_y.append(residual.reshape(6)); all_domains.append("RealDenseFace")
            all_subjects.append(int(record["subject"]))
            metric_residuals.append(residual_metric)
            base_iods.append(iod); reference_iods.append(reference_iod)
            alignment_scales.append(1.); alignment_rotations.append(np.eye(3))
            if len(all_x) % 60 == 0:
                print(f"prepared {len(all_x)} RealDenseFace identities", flush=True)

    # Encode 3DWF three-view RGB and transform endpoint residuals back into the
    # FaceStudio mesh frame before normalization by that mesh's IOD.
    mesh_rows = {int(row["subject"]): row for row in json.loads(MESH_FILE.read_text(encoding="utf-8"))["rows"]}
    label_rows = {int(row["subject"]): row for row in json.loads(LABEL_FILE.read_text(encoding="utf-8"))["rows"]}
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    manifest_rows = {int(row["subject"]): row for row in manifest["rows"]}
    mean = torch.tensor((.485, .456, .406), device=device)[None, :, None, None]
    std = torch.tensor((.229, .224, .225), device=device)[None, :, None, None]
    dwf_details = []
    with torch.inference_mode():
        for subject in sorted(set(mesh_rows) & set(label_rows) & set(manifest_rows)):
            crops = []
            for photo in manifest_rows[subject]["photos"]:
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
            maps = tokens[:, 1:, :].reshape(3, 18, 18, 768).permute(0, 3, 1, 2).contiguous()
            feature = aggregate_features(maps.cpu().numpy())
            base_mm = np.asarray(mesh_rows[subject]["positionsCm"], dtype=np.float64).reshape(-1, 3) * 10.
            center = base_mm[[129, 358, 133, 362]].mean(axis=0)
            position = ((base_mm - center) / SCALE_MM).astype(np.float32)
            corrected = base_mm + model(maps[None], torch.from_numpy(position).to(device)[None])[0].cpu().numpy() * SCALE_MM
            truth = np.asarray(label_rows[subject]["ground_truth_landmarks_3d"], dtype=np.float64)
            stable = stable_points(corrected)
            scale, rotation, translation = similarity(stable[SOURCE_ANCHORS], truth[TARGET_ANCHORS])
            residual_target = truth[TARGET_ENDPOINTS] - (
                scale * stable @ rotation + translation)[SOURCE_ENDPOINTS]
            residual_local = residual_target @ rotation.T / scale
            iod = float(np.linalg.norm(stable[0] - stable[1]))
            reference_iod = float(np.linalg.norm(truth[0] - truth[1]))
            normalized = residual_local / iod
            all_x.append(feature); all_y.append(normalized.reshape(6)); all_domains.append("3DWF")
            all_subjects.append(subject)
            metric_residuals.append(residual_target)
            base_iods.append(iod); reference_iods.append(reference_iod)
            alignment_scales.append(scale); alignment_rotations.append(rotation)
            dwf_details.append({"subject": subject, "iodMm": iod,
                                "localResidualMm": residual_local.tolist()})
            if len(dwf_details) % 15 == 0:
                print(f"prepared {len(dwf_details)} 3DWF identities", flush=True)

    x = np.asarray(all_x, dtype=np.float64)
    y = np.asarray(all_y, dtype=np.float64)
    domains = np.asarray(all_domains)
    subjects = np.asarray(all_subjects, dtype=np.int64)
    metric_residuals_array = np.asarray(metric_residuals, dtype=np.float64)
    base_iod_array = np.asarray(base_iods, dtype=np.float64)
    reference_iod_array = np.asarray(reference_iods, dtype=np.float64)
    alignment_scale_array = np.asarray(alignment_scales, dtype=np.float64)
    alignment_rotation_array = np.asarray(alignment_rotations, dtype=np.float64)
    if int(np.count_nonzero(domains == "RealDenseFace")) != 232 or int(np.count_nonzero(domains == "3DWF")) != 90:
        raise RuntimeError(f"Unexpected paired training cohort size: "
                           f"RealDenseFace={int(np.count_nonzero(domains == 'RealDenseFace'))}, "
                           f"3DWF={int(np.count_nonzero(domains == '3DWF'))}")
    outer_folds = np.asarray([identity_fold(str(domain), int(subject), 5, "multidomain-endpoint-ridge-v1")
                              for domain, subject in zip(domains, subjects, strict=True)])
    out_of_fold = np.zeros_like(y)
    selections = []
    for outer in range(5):
        train = np.flatnonzero(outer_folds != outer)
        test = np.flatnonzero(outer_folds == outer)
        inner = np.asarray([identity_fold(str(domains[i]), int(subjects[i]), 4,
                                          f"multidomain-endpoint-inner-{outer}") for i in train])
        results = []
        for alpha in ALPHAS:
            pred = np.zeros((len(train), 6), dtype=np.float64)
            for fold in range(4):
                fit_indices = train[inner != fold]
                valid_local = np.flatnonzero(inner == fold)
                valid_indices = train[inner == fold]
                fitted = weighted_ridge(x[fit_indices], y[fit_indices], domains[fit_indices], alpha)
                pred[valid_local] = predict(fitted, x[valid_indices])
            results.append((balanced_score(pred, metric_residuals_array, base_iod_array,
                                           reference_iod_array, alignment_scale_array,
                                           alignment_rotation_array, domains, train), alpha))
        selection_score, alpha = min(results)
        fitted = weighted_ridge(x[train], y[train], domains[train], alpha)
        out_of_fold[test] = predict(fitted, x[test])
        selections.append({"outerFold": outer, "trainingSubjects": {
                               "RealDenseFace": int(np.count_nonzero(domains[train] == "RealDenseFace")),
                               "3DWF": int(np.count_nonzero(domains[train] == "3DWF"))},
                           "heldoutSubjects": {
                               "RealDenseFace": int(np.count_nonzero(domains[test] == "RealDenseFace")),
                               "3DWF": int(np.count_nonzero(domains[test] == "3DWF"))},
                           "alpha": alpha, "innerDomainBalancedErrorPercentIod": selection_score})
        print(f"outer fold {outer + 1}/5 selected alpha={alpha:g}; CV score={selection_score:.3f}% IOD", flush=True)

    baseline_prediction = np.zeros_like(y)
    baseline_error = metric_errors(baseline_prediction, metric_residuals_array, base_iod_array,
                                   reference_iod_array, alignment_scale_array,
                                   alignment_rotation_array, np.arange(len(y)))
    pred_error = metric_errors(out_of_fold, metric_residuals_array, base_iod_array,
                               reference_iod_array, alignment_scale_array,
                               alignment_rotation_array, np.arange(len(y)))
    source_metrics = {}
    for domain in ("RealDenseFace", "3DWF"):
        indices = np.flatnonzero(domains == domain)
        source_metrics[domain] = {
            "subjects": len(indices),
            "nose": paired_summary(pred_error[indices, 0], baseline_error[indices, 0], 20320101 + len(indices)),
            "rightMouth": paired_summary(pred_error[indices, 1], baseline_error[indices, 1], 20320201 + len(indices)),
            "meanOfTwoEndpoints": paired_summary(pred_error[indices].mean(axis=1),
                                                   baseline_error[indices].mean(axis=1), 20320301 + len(indices)),
        }
    # Calibrate only the spatial support of the sparse endpoint correction on
    # identity-held-out RealDenseFace predictions, using its dense scans.
    sigma_sweep = []
    dense_indices = np.flatnonzero(domains == "RealDenseFace")
    for sigma_fraction in (.04, .06, .08, .10, .14, .18, .22, .30, .40):
        errors, baseline_errors, nasal_errors, nasal_baselines = [], [], [], []
        mouth_errors, mouth_baselines = [], []
        for i in dense_indices:
            subject = int(subjects[i])
            base = dense_mesh_bases[subject]
            target = dense_mesh_targets[subject]
            iod = base_iod_array[i]
            sigma = sigma_fraction * iod
            pred_delta = out_of_fold[i].reshape(2, 3) * iod
            corrected_mesh = base.copy()
            for vertex, delta in ((1, pred_delta[0]), (291, pred_delta[1])):
                distances = np.linalg.norm(base - base[vertex], axis=1)
                weights = np.exp(-.5 * (distances / sigma) ** 2)
                weights[ANCHOR_IDS] = 0.
                weights[vertex] = 1.
                corrected_mesh += weights[:, None] * delta[None, :]
            base_dist = np.linalg.norm(base - target, axis=1) / reference_iod_array[i] * 100.
            cand_dist = np.linalg.norm(corrected_mesh - target, axis=1) / reference_iod_array[i] * 100.
            errors.append(cand_dist.mean()); baseline_errors.append(base_dist.mean())
            # Evaluate local neighborhoods around the supervised nose and mouth endpoints.
            for vertex, c_list, b_list in ((1, nasal_errors, nasal_baselines),
                                           (291, mouth_errors, mouth_baselines)):
                region = np.linalg.norm(base - base[vertex], axis=1) <= .12 * iod
                c_list.append(cand_dist[region].mean()); b_list.append(base_dist[region].mean())
        sigma_sweep.append({"sigmaFractionIod": sigma_fraction,
            "wholeMeshBaselinePercentIod": float(np.mean(baseline_errors)),
            "wholeMeshCandidatePercentIod": float(np.mean(errors)),
            "nasalNeighborhoodBaselinePercentIod": float(np.mean(nasal_baselines)),
            "nasalNeighborhoodCandidatePercentIod": float(np.mean(nasal_errors)),
            "mouthNeighborhoodBaselinePercentIod": float(np.mean(mouth_baselines)),
            "mouthNeighborhoodCandidatePercentIod": float(np.mean(mouth_errors))})
    final_alpha = float(np.median([entry["alpha"] for entry in selections]))
    full_fit = weighted_ridge(x, y, domains, final_alpha)
    model_result = {
        "method": "domain-balanced DINOv2 endpoint residual ridge, trained on RealDenseFace scan supervision and 3DWF Kinect landmarks",
        "baseCorrector": "RealDenseFace global-image surface-loss 0.05 corrector",
        "trainingSubjects": {"RealDenseFace": 232, "3DWF": 90},
        "featureProtocol": "per-view spatial token mean, aggregated by cross-view mean and max; RealDenseFace uses views 0 and 4; 3DWF uses all three views",
        "targetProtocol": "normalized local-frame residuals at MediaPipe nose tip vertex 1 and right mouth corner vertex 291; RealDenseFace uses registered dense scans; 3DWF uses sparse Kinect points with three-anchor alignment",
        "alpha": final_alpha,
        "featureMean": full_fit[0].tolist(), "featureStd": full_fit[1].tolist(),
        "targetMean": full_fit[2].tolist(), "coefficients": full_fit[3].tolist(),
        "meshFieldSigmaIod": .22,
        "researchOnly": True,
    }
    report = {
        "protocol": "five-fold identity-held-out evaluation in both source domains; nested four-fold subject CV selects ridge alpha; training loss weights each domain equally",
        "selection": selections, "candidateAlphas": ALPHAS,
        "sourceMetrics": source_metrics,
        "realDenseFaceSpatialFieldSweep": sigma_sweep,
        "limitations": [
            "RealDenseFace is controlled studio capture; 3DWF is controlled Kinect capture, not casual-phone capture.",
            "3DWF supervision has only nose-tip and mouth-corner points; RealDenseFace supplies dense scan correspondences.",
            "This experiment does not directly score the nasal-width / IOD ratio.",
            "3dMDLab remains a four-subject external diagnostic and was not used for training or selection.",
        ],
    }
    MODEL_OUTPUT.write_text(json.dumps(model_result, indent=2) + "\n", encoding="utf-8")
    REPORT_OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"model": str(MODEL_OUTPUT), "report": str(REPORT_OUTPUT),
                      "sourceMetrics": source_metrics, "selection": selections}, indent=2))


if __name__ == "__main__":
    main()

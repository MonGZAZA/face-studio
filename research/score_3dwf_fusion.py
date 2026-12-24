"""Score production fusion output on held-out 3DWF semantic landmarks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "research-data" / "3dwf-fusion-predictions.json"
OUTPUT = ROOT / "research-data" / "3dwf-fusion-results.json"


def similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    a, b = source.mean(axis=0), target.mean(axis=0)
    ac, bc = source - a, target - b
    u, singular, vt = np.linalg.svd(ac.T @ bc)
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(sign) @ vt
    scale = float(np.sum(singular * sign) / max(np.sum(ac * ac), 1e-12))
    return scale, rotation, b - scale * a @ rotation


def main() -> None:
    rows = [r for r in json.loads(INPUT.read_text()).get("rows", []) if "error" not in r]
    ids = [int(r["subject"]) for r in rows]
    ordered = sorted(ids, key=lambda sid: hashlib.sha256(f"3dwf-landmark-depth-v1:{sid}".encode()).hexdigest())
    held = set(ordered[:max(1, round(.25 * len(ordered)))])
    result = {"subjects": len(rows), "heldout_subjects": len(held),
              "protocol": "per-subject similarity alignment on two eye centers and nose tip; score two mouth corners; 25% hash-held-out IDs",
              "alignment_anchors": ["left_eye_center", "right_eye_center", "nose_tip"], "methods": {}}
    metrics: dict[str, dict[int, tuple[float, float, float]]] = {"single": {}, "three_view": {}, "three_view_perspective": {}}
    grid_metrics: dict[tuple[float, float], dict[int, tuple[float, float, float]]] = {}
    endpoint_metrics: dict[float, dict[int, tuple[float, float, float]]] = {}
    view_metrics: dict[tuple[str, float], dict[int, tuple[float, float, float]]] = {}
    for row in rows:
        sid = int(row["subject"])
        gt = np.asarray(row["ground_truth_landmarks_3d"], dtype=float)
        eye = max(float(np.linalg.norm(gt[0] - gt[1])), 1e-12)
        mouth_width_gt = max(float(np.linalg.norm(gt[3] - gt[4])), 1e-12)
        candidates = [("single", np.asarray(row["single_view_landmarks_3d"], dtype=float)), ("three_view", np.asarray(row["three_view_landmarks_3d"], dtype=float)), ("three_view_perspective", np.asarray(row["three_view_perspective_landmarks_3d"], dtype=float))]
        candidates.extend((f"grid:{c['depthWeight']}:{c['smoothing']}", np.asarray(c["landmarks_3d"], dtype=float)) for c in row.get("grid_landmarks_3d", []))
        candidates.extend((f"endpoint:{c['endpointWeight']}", np.asarray(c["landmarks_3d"], dtype=float)) for c in row.get("endpoint_weight_landmarks_3d", []))
        candidates.extend((f"views:{','.join(map(str, c['cameras']))}:{c['sideWeight']}", np.asarray(c["landmarks_3d"], dtype=float)) for c in row.get("view_weight_landmarks_3d", []))
        for method, pred in candidates:
            scale, rotation, translation = similarity(pred[:3], gt[:3])
            aligned = scale * pred @ rotation + translation
            errors = np.linalg.norm(aligned[3:5] - gt[3:5], axis=1) / eye * 100
            width = np.linalg.norm(aligned[3] - aligned[4])
            width_error = abs(width / mouth_width_gt - 1) * 100
            value = (float(errors.mean()), float(np.median(errors)), float(width_error))
            if method.startswith("grid:"):
                _, depth_weight, smoothing = method.split(":")
                grid_metrics.setdefault((float(depth_weight), float(smoothing)), {})[sid] = value
            elif method.startswith("endpoint:"):
                endpoint_metrics.setdefault(float(method.split(":")[1]), {})[sid] = value
            elif method.startswith("views:"):
                _, cameras, side_weight = method.split(":")
                view_metrics.setdefault((cameras, float(side_weight)), {})[sid] = value
            else:
                metrics[method][sid] = value

    rng = np.random.default_rng(20261222)
    split = {"all": ids, "heldout": sorted(held)}
    for method, by_id in metrics.items():
        result["methods"][method] = {}
        for part, part_ids in split.items():
            vals = np.asarray([by_id[sid] for sid in part_ids])
            result["methods"][method][part] = {
                "subjects": len(part_ids),
                "mean_mouth_corner_error_percent_eye_distance": float(vals[:, 0].mean()),
                "median_mouth_corner_error_percent_eye_distance": float(np.median(vals[:, 0])),
                "mean_mouth_width_relative_error_percent": float(vals[:, 2].mean()),
            }
    held_ids = sorted(held)
    result["paired_heldout_differences_percent_eye_distance"] = {}
    for method in ("three_view", "three_view_perspective"):
        delta = np.asarray([metrics[method][sid][0] - metrics["single"][sid][0] for sid in held_ids])
        draws = delta[rng.integers(0, len(delta), size=(20_000, len(delta)))].mean(axis=1)
        result["paired_heldout_differences_percent_eye_distance"][f"{method}_minus_single"] = {
            "mean": float(delta.mean()), "bootstrap_95_percent_ci": [float(x) for x in np.quantile(draws, [.025, .975])],
            "subjects_improved": int((delta < 0).sum()), "subjects_worse": int((delta > 0).sum()),
        }
    train_ids = [sid for sid in ids if sid not in held]
    grid_scores = [(float(np.mean([grid_metrics[params][sid][0] for sid in train_ids])), params) for params in grid_metrics]
    best_train_error, best_params = min(grid_scores)
    tuned_delta = np.asarray([grid_metrics[best_params][sid][0] - metrics["single"][sid][0] for sid in sorted(held)])
    draws = tuned_delta[rng.integers(0, len(tuned_delta), size=(20_000, len(tuned_delta)))].mean(axis=1)
    result["training_selected_grid_candidate"] = {"depthWeight": best_params[0], "smoothing": best_params[1], "training_mean_mouth_corner_error_percent_eye_distance": best_train_error,
        "heldout_mean_mouth_corner_error_percent_eye_distance": float(np.mean([grid_metrics[best_params][sid][0] for sid in sorted(held)])),
        "heldout_mean_mouth_width_relative_error_percent": float(np.mean([grid_metrics[best_params][sid][2] for sid in sorted(held)])),
        "paired_heldout_difference_vs_single_percent_eye_distance": float(tuned_delta.mean()),
        "paired_95_percent_ci": [float(x) for x in np.quantile(draws, [.025, .975])],
        "subjects_improved": int((tuned_delta < 0).sum()), "subjects_worse": int((tuned_delta > 0).sum())}
    result["grid_training_ranking"] = [{"depthWeight": p[0], "smoothing": p[1], "mean_error_percent_eye_distance": e} for e, p in sorted(grid_scores)]
    endpoint_scores = [(float(np.mean([endpoint_metrics[weight][sid][0] for sid in train_ids])), weight) for weight in endpoint_metrics]
    endpoint_train_error, endpoint_weight = min(endpoint_scores)
    endpoint_delta = np.asarray([endpoint_metrics[endpoint_weight][sid][0] - metrics["single"][sid][0] for sid in sorted(held)])
    endpoint_draws = endpoint_delta[rng.integers(0, len(endpoint_delta), size=(20_000, len(endpoint_delta)))].mean(axis=1)
    result["training_selected_endpoint_weight"] = {"mouth_corner_vertex_weight": endpoint_weight,
        "training_mean_mouth_corner_error_percent_eye_distance": endpoint_train_error,
        "heldout_mean_mouth_corner_error_percent_eye_distance": float(np.mean([endpoint_metrics[endpoint_weight][sid][0] for sid in sorted(held)])),
        "heldout_mean_mouth_width_relative_error_percent": float(np.mean([endpoint_metrics[endpoint_weight][sid][2] for sid in sorted(held)])),
        "paired_heldout_difference_vs_single_percent_eye_distance": float(endpoint_delta.mean()),
        "paired_95_percent_ci": [float(x) for x in np.quantile(endpoint_draws, [.025, .975])],
        "subjects_improved": int((endpoint_delta < 0).sum()), "subjects_worse": int((endpoint_delta > 0).sum())}
    result["endpoint_weight_training_ranking"] = [{"mouth_corner_vertex_weight": w, "mean_error_percent_eye_distance": e} for e, w in sorted(endpoint_scores)]
    view_scores = [(float(np.mean([view_metrics[config][sid][0] for sid in train_ids])), config) for config in view_metrics]
    view_train_error, view_config = min(view_scores)
    view_delta = np.asarray([view_metrics[view_config][sid][0] - metrics["single"][sid][0] for sid in sorted(held)])
    view_draws = view_delta[rng.integers(0, len(view_delta), size=(20_000, len(view_delta)))].mean(axis=1)
    result["training_selected_view_config"] = {"cameras": [int(x) for x in view_config[0].split(",")], "side_camera_weight": view_config[1],
        "training_mean_mouth_corner_error_percent_eye_distance": view_train_error,
        "heldout_mean_mouth_corner_error_percent_eye_distance": float(np.mean([view_metrics[view_config][sid][0] for sid in sorted(held)])),
        "heldout_mean_mouth_width_relative_error_percent": float(np.mean([view_metrics[view_config][sid][2] for sid in sorted(held)])),
        "paired_heldout_difference_vs_single_percent_eye_distance": float(view_delta.mean()),
        "paired_95_percent_ci": [float(x) for x in np.quantile(view_draws, [.025, .975])],
        "subjects_improved": int((view_delta < 0).sum()), "subjects_worse": int((view_delta > 0).sum())}
    result["view_config_training_ranking"] = [{"cameras": [int(x) for x in config[0].split(",")], "side_camera_weight": config[1], "mean_error_percent_eye_distance": error} for error, config in sorted(view_scores)]
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

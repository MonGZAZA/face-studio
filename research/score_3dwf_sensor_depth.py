"""Compare MediaPipe and measured Kinect depth for sparse 3DWF face shape."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LANDMARKS = ROOT / "research-data" / "3dwf-mark1-mediapipe-landmarks.json"
DEPTH_DIR = ROOT / "research-data" / "3dwf-raw" / "marker1" / "camera1"
OUTPUT = ROOT / "research-data" / "3dwf-sensor-depth-results.json"
SCALES = (0.0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25)


def align(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    a, b = source.mean(axis=0), target.mean(axis=0)
    ac, bc = source - a, target - b
    u, singular, vt = np.linalg.svd(ac.T @ bc)
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(sign) @ vt
    scale = float(np.sum(singular * sign) / max(np.sum(ac * ac), 1e-12))
    return scale * source @ rotation + (b - scale * a @ rotation)


def sensor_depth(path: Path, points: np.ndarray) -> tuple[np.ndarray, int]:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    depth = fs.getNode("depthData").mat()
    fs.release()
    values = []
    for x, y in points:
        ix, iy = int(np.clip(round(x), 0, depth.shape[1] - 1)), int(np.clip(round(y), 0, depth.shape[0] - 1))
        patch = depth[max(0, iy - 6):iy + 7, max(0, ix - 6):ix + 7]
        valid = patch[(patch > 0) & (patch < 60000)]
        values.append(float(np.median(valid)) if len(valid) else np.nan)
    arr = np.asarray(values)
    return arr, int(np.isfinite(arr).sum())


def main() -> None:
    rows = json.loads(LANDMARKS.read_text())["rows"]
    ids = [int(r["subject"]) for r in rows]
    ranked = sorted(ids, key=lambda sid: hashlib.sha256(f"3dwf-landmark-depth-v1:{sid}".encode()).hexdigest())
    held = set(ranked[:max(1, round(.25 * len(ranked)))])
    measurements: dict[int, dict[str, object]] = {}
    for row in rows:
        sid = int(row["subject"])
        view = row["views"][0]
        lm = np.asarray(view["landmarks"], dtype=float)
        w, h = float(view["width"]), float(view["height"])
        indices = ((33, 133), (362, 263), (1,), (61,), (291,))
        semantic = np.asarray([np.mean(lm[list(group)], axis=0) for group in indices])
        xy = np.column_stack((semantic[:, 0] * w, -semantic[:, 1] * h))
        pixels = np.asarray([[lm[i, 0] * w, lm[i, 1] * h] for group in indices for i in group])
        raw_depth, valid_count = sensor_depth(DEPTH_DIR / f"{sid}.yml", pixels)
        cursor = 0
        depth_semantic = []
        for group in indices:
            group_depth = raw_depth[cursor:cursor + len(group)]
            cursor += len(group)
            depth_semantic.append(float(np.nanmedian(group_depth)) if np.isfinite(group_depth).any() else float("nan"))
        gt = np.asarray(row["ground_truth_landmarks_3d"], dtype=float)
        order = np.argsort(xy[:2, 0]).tolist() + [2] + (np.argsort(xy[3:, 0]) + 3).tolist()
        measurements[sid] = {"xy": xy[order], "mp_z": -semantic[order, 2] * w,
                             "depth": np.asarray(depth_semantic)[order], "gt": gt,
                             "valid": valid_count, "order": order}

    def score(sid: int, modality: str, alpha: float) -> tuple[float, float]:
        item = measurements[sid]
        gt = item["gt"]
        z = item["mp_z"] if modality == "mediapipe" else -item["depth"] * alpha
        pred = np.column_stack((item["xy"], z))
        # Align all five using the three fixed anchors, preserving predicted mouth geometry.
        a = pred[:3].mean(axis=0); b = gt[:3].mean(axis=0)
        ac, bc = pred[:3] - a, gt[:3] - b
        u, singular, vt = np.linalg.svd(ac.T @ bc)
        sign = np.ones(3); sign[-1] = np.linalg.det(u @ vt)
        rotation = u @ np.diag(sign) @ vt
        scale = float(np.sum(singular * sign) / max(np.sum(ac * ac), 1e-12))
        aligned = scale * pred @ rotation + b - scale * a @ rotation
        eye = max(float(np.linalg.norm(gt[0] - gt[1])), 1e-12)
        corners = np.linalg.norm(aligned[3:5] - gt[3:5], axis=1) / eye * 100
        width = float(np.linalg.norm(aligned[3] - aligned[4]))
        width_error = abs(width / max(float(np.linalg.norm(gt[3] - gt[4])), 1e-12) - 1) * 100
        return float(corners.mean()), width_error

    train = [sid for sid in ids if sid not in held]
    selected = min(SCALES, key=lambda alpha: np.mean([score(sid, "sensor", alpha)[0] for sid in train]))
    result = {"dataset": "3DWF Marker1 Camera1 RGB plus registered Kinect depth raster",
              "protocol": "per-subject similarity alignment on two eye centers and nose tip; evaluate mouth corners; train-selected depth scale; same hash-held-out split as RGB ablation",
              "train_subjects": len(train), "heldout_subjects": len(held), "sensor_depth_valid_all_five_points": int(sum(measurements[sid]["valid"] == 7 for sid in ids)),
              "selected_sensor_depth_scale_in_pixel_coordinate_units": selected, "methods": {}}
    for name, modality, alpha in (("mediapipe_z", "mediapipe", 1.0), ("kinect_depth", "sensor", selected)):
        all_scores = [score(sid, modality, alpha) for sid in ids]
        held_scores = [score(sid, modality, alpha) for sid in sorted(held)]
        result["methods"][name] = {"all_mean_mouth_corner_error_percent_eye_distance": float(np.mean([x[0] for x in all_scores])),
            "heldout_mean_mouth_corner_error_percent_eye_distance": float(np.mean([x[0] for x in held_scores])),
            "heldout_mean_mouth_width_relative_error_percent": float(np.mean([x[1] for x in held_scores]))}
    delta = np.asarray([score(sid, "sensor", selected)[0] - score(sid, "mediapipe", 1.0)[0] for sid in sorted(held)])
    rng = np.random.default_rng(20261222)
    draws = delta[rng.integers(0, len(delta), size=(20_000, len(delta)))].mean(axis=1)
    result["paired_heldout_sensor_minus_mediapipe"] = {"mean_percent_eye_distance": float(delta.mean()),
        "bootstrap_95_percent_ci": [float(x) for x in np.quantile(draws, [.025, .975])],
        "subjects_improved": int((delta < 0).sum()), "subjects_worse": int((delta > 0).sum())}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

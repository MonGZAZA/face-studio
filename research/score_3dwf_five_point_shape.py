"""Test whether MediaPipe depth improves 3D mouth shape on the 3DWF pilot.

For each subject, align predicted five-point face geometry to the dataset's
three 3D anchors (two eye centers and nose tip), then score the two mouth
corners that were not used by the alignment. Compare MediaPipe's predicted
depth with a flat z=0 ablation. This is a small 3D landmark-shape diagnostic,
not an alar/inner-eye ratio or full-surface accuracy benchmark.
"""
from __future__ import annotations

import json
import hashlib
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "research-data" / "3dwf-raw" / "marker1" / "camera1"
ARCHIVE = ROOT / "research-data" / "3dwf-2k.zip"
MODEL = ROOT / "public" / "models" / "face_landmarker.task"
OUTPUT = ROOT / "research-data" / "3dwf-five-point-shape-results.json"
PREFIX = "3DWFMarkersDataset-2K/Marker1/"
DEPTH_SCALES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


def similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit row-vector similarity source @ R * scale + t -> target."""
    a, b = source.mean(axis=0), target.mean(axis=0)
    ac, bc = source - a, target - b
    u, singular, vt = np.linalg.svd(ac.T @ bc)
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(sign) @ vt
    scale = float(np.sum(singular * sign) / max(np.sum(ac * ac), 1e-12))
    translation = b - scale * a @ rotation
    return scale, rotation, translation


def main() -> None:
    paths = sorted(RAW.glob("*.jpg"), key=lambda p: int(p.stem))
    with zipfile.ZipFile(ARCHIVE) as zf:
        truth = {}
        for path in paths:
            sid = int(path.stem)
            values = np.asarray([float(x) for x in zf.read(f"{PREFIX}{sid}-3DLandmarks.txt").decode("ascii").replace(",", " ").split()])
            if values.size != 15:
                raise ValueError(f"Expected five 3D landmarks for subject {sid}")
            truth[sid] = values.reshape(5, 3)

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
    )
    rows = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for path in paths:
            sid = int(path.stem)
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                rows.append({"subject": sid, "detected": False, "reason": "image_read_failure"})
                continue
            h, w = image.shape[:2]
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            if not result.face_landmarks:
                rows.append({"subject": sid, "detected": False, "reason": "face_not_detected"})
                continue
            lm = result.face_landmarks[0]
            # App coordinate convention: x*W, -y*H, -z*W. Eye centers are the
            # midpoint of inner/outer eye corners, not iris centers.
            predicted = np.asarray([
                [(lm[33].x + lm[133].x) * w / 2, -(lm[33].y + lm[133].y) * h / 2, -(lm[33].z + lm[133].z) * w / 2],
                [(lm[362].x + lm[263].x) * w / 2, -(lm[362].y + lm[263].y) * h / 2, -(lm[362].z + lm[263].z) * w / 2],
                [lm[1].x * w, -lm[1].y * h, -lm[1].z * w],
                [lm[61].x * w, -lm[61].y * h, -lm[61].z * w],
                [lm[291].x * w, -lm[291].y * h, -lm[291].z * w],
            ], dtype=float)
            # Ensure semantic left/right agree with the image annotation.
            pred_eye_order = np.argsort(predicted[:2, 0])
            pred_mouth_order = np.argsort(predicted[3:, 0]) + 3
            pred_order = np.asarray([pred_eye_order[0], pred_eye_order[1], 2, pred_mouth_order[0], pred_mouth_order[1]])
            gt = truth[sid].copy()
            # In Marker1 annotation, first/second eyes and mouth corners are image-left to image-right.
            # Dataset order is left eye, right eye, nose, left mouth, right mouth;
            # use the supplied ordering, verified against subject 1's marked JPG.
            anchors = np.asarray([0, 1, 2])
            target_eye_distance = float(np.linalg.norm(gt[0] - gt[1]))
            method_results = {}
            for alpha in DEPTH_SCALES:
                candidate = predicted.copy()
                candidate[:, 2] *= alpha
                p = candidate[pred_order]
                scale, rotation, translation = similarity(p[anchors], gt[anchors])
                aligned = scale * p @ rotation + translation
                mouth_errors = np.linalg.norm(aligned[3:5] - gt[3:5], axis=1) / max(target_eye_distance, 1e-9) * 100
                mouth_width_pred = float(np.linalg.norm(aligned[3] - aligned[4]))
                mouth_width_gt = float(np.linalg.norm(gt[3] - gt[4]))
                width_error = abs(mouth_width_pred / max(mouth_width_gt, 1e-9) - 1) * 100
                method_results[str(alpha)] = {
                    "subject_mean_mouth_corner_error_percent_eye_distance": float(np.mean(mouth_errors)),
                    "mouth_corner_errors_percent_eye_distance": mouth_errors.tolist(),
                    "mouth_width_relative_error_percent": width_error,
                }
            rows.append({"subject": sid, "detected": True, "methods": method_results})

    valid_rows = [row for row in rows if row["detected"]]
    if len(valid_rows) != len(paths):
        raise RuntimeError(f"The frozen 3DWF probe expects a detection on each image; got {len(valid_rows)}/{len(paths)}")
    ids = [int(row["subject"]) for row in valid_rows]
    ranked = sorted(ids, key=lambda sid: hashlib.sha256(f"3dwf-landmark-depth-v1:{sid}".encode()).hexdigest())
    heldout_ids = set(ranked[:max(1, round(.25 * len(ranked)))])
    train_ids = set(ids) - heldout_ids

    def subject_metric(sid: int, alpha: float, key: str) -> float:
        row = next(row for row in valid_rows if row["subject"] == sid)
        return float(row["methods"][str(alpha)][key])

    selected_alpha = min(
        DEPTH_SCALES,
        key=lambda alpha: float(np.mean([subject_metric(sid, alpha, "subject_mean_mouth_corner_error_percent_eye_distance") for sid in train_ids])),
    )

    def paired_ci(a: list[float], b: list[float]) -> list[float]:
        delta = np.asarray(a) - np.asarray(b)
        rng = np.random.default_rng(20261222)
        draws = delta[rng.integers(0, len(delta), size=(20_000, len(delta)))].mean(axis=1)
        return [float(x) for x in np.quantile(draws, [.025, .975])]

    evaluation = {}
    for alpha in DEPTH_SCALES:
        for label, split_ids in (("training", train_ids), ("heldout", heldout_ids)):
            point_scores = [subject_metric(sid, alpha, "subject_mean_mouth_corner_error_percent_eye_distance") for sid in split_ids]
            width_scores = [subject_metric(sid, alpha, "mouth_width_relative_error_percent") for sid in split_ids]
            evaluation.setdefault(str(alpha), {})[label] = {
                "subjects": len(split_ids),
                "mean_mouth_corner_error_percent_eye_distance": float(np.mean(point_scores)),
                "median_mouth_corner_error_percent_eye_distance": float(np.median(point_scores)),
                "mean_mouth_width_relative_error_percent": float(np.mean(width_scores)),
            }
    held_ids = sorted(heldout_ids)
    unscaled_held = [subject_metric(sid, 1.0, "subject_mean_mouth_corner_error_percent_eye_distance") for sid in held_ids]
    flat_held = [subject_metric(sid, 0.0, "subject_mean_mouth_corner_error_percent_eye_distance") for sid in held_ids]

    output = {
        "dataset": "3DWF Marker1 Camera1 raw RGB and paired 3D landmarks",
        "protocol": "per-subject similarity alignment on two eye centers and nose tip; evaluate two unaligned mouth corners",
        "alignment_anchors": ["left_eye_center", "right_eye_center", "nose_tip"],
        "held_out_metrics": ["3D mouth-corner distance as percent of GT eye-center distance", "mouth-width relative error"],
        "depth_scale_ablation": {
            "grid": list(DEPTH_SCALES),
            "selection": "choose one global MediaPipe z multiplier on 75% of subjects, hold out 25% by deterministic subject hash",
            "selected_depth_scale": selected_alpha,
            "split_seed": "sha256(3dwf-landmark-depth-v1:<subject>)",
            "metrics_by_scale": evaluation,
            "heldout_unscaled_minus_flat_mean_pp": float(np.mean(unscaled_held) - np.mean(flat_held)),
            "heldout_unscaled_minus_flat_subject_bootstrap_95_ci_pp": paired_ci(unscaled_held, flat_held),
        },
        "detected_subjects": sum(bool(row["detected"]) for row in rows),
        "subjects_total": len(paths),
        "rows": rows,
        "limitations": [
            "This is a three-anchor aligned landmark-shape diagnostic, not a standalone reconstruction score.",
            "3DWF references are sparse Kinect-derived labels, not dense high-accuracy scans.",
            "The labels do not include the nasal-alar width / inner-eye distance target ratio.",
        ],
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("depth_scale_ablation", "detected_subjects", "subjects_total")}, indent=2))
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()

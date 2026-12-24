"""Check transferred scan endpoints against independent RTMPose proxies on all train views."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from ratio_rtmpose import FaceLandmarks


def audit(data: Path = Path("research-data")) -> dict:
    capture = data / "realdenseface-av256-train"
    manifest_bytes = (capture / "input-manifest.json").read_bytes()
    reference_bytes = (capture / "reference-ratios.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    references = json.loads(reference_bytes)["subjects"]
    detector_path = data / "rtmpose-wflw.onnx"
    detector = FaceLandmarks(detector_path)
    endpoint_errors = []
    width_errors = {"alar": [], "inner_eye": []}
    by_view = {}
    rows = []
    for record in manifest["rows"]:
        subject = int(record["subject"])
        points = np.asarray(references[str(subject)]["reference_points_world"], dtype=float)
        for view_index, view in enumerate(record["photos"]):
            frame_path = capture / "captures" / str(subject) / f"{view_index}.png"
            frame_bytes = frame_path.read_bytes()
            frame = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Could not decode {frame_path}")
            x1, y1, x2, y2 = map(float, view["bbox_xyxy"])
            bounds = np.asarray([[x1, y1], [x2, y2]], dtype=float)
            observed = detector.detect(frame, bounds)
            extrinsics = np.asarray(view["extrinsics"], dtype=float)
            intrinsics = np.asarray(view["intrinsics"], dtype=float)
            camera_points = points @ extrinsics[:, :3].T + extrinsics[:, 3]
            if np.any(camera_points[:, 2] <= 0):
                raise ValueError(f"Endpoint behind camera for subject {subject}, view {view_index}")
            target = camera_points[:, :2] / camera_points[:, 2, None]
            target = target * np.asarray([intrinsics[0, 0], intrinsics[1, 1]]) + np.asarray([intrinsics[0, 2], intrinsics[1, 2]])
            errors = np.linalg.norm(observed - target, axis=1)
            target_widths = [np.linalg.norm(target[0] - target[1]), np.linalg.norm(target[2] - target[3])]
            observed_widths = [np.linalg.norm(observed[0] - observed[1]), np.linalg.norm(observed[2] - observed[3])]
            for label, observed_width, target_width in zip(width_errors, observed_widths, target_widths, strict=True):
                width_errors[label].append(float(abs(observed_width / target_width - 1) * 100))
            endpoint_errors.extend(errors.tolist())
            group = by_view.setdefault(str(view_index), {"endpoint_errors": [], "alar_width_errors": [], "eye_width_errors": []})
            group["endpoint_errors"].extend(errors.tolist())
            group["alar_width_errors"].append(float(abs(observed_widths[0] / target_widths[0] - 1) * 100))
            group["eye_width_errors"].append(float(abs(observed_widths[1] / target_widths[1] - 1) * 100))
            rows.append({"subject": subject, "view": view_index, "yaw_offset_degrees": manifest["yaw_offsets_degrees"][view_index],
                         "camera_id": str(view["camera_id"]), "endpoint_errors_px": errors.tolist(),
                         "mean_endpoint_error_px": float(errors.mean()),
                         "scan_widths_px": target_widths, "rtmpose_proxy_widths_px": observed_widths})
    values = np.asarray(endpoint_errors, dtype=float)
    summary = {
        "dataset": "RealDenseFace-Ava256 official train split",
        "subjects": len(manifest["rows"]), "views": len(rows), "independent_detector": "RTMPose WFLW, proxy points [55,59,64,68]",
        "mean_endpoint_distance_px": float(values.mean()),
        "median_endpoint_distance_px": float(np.median(values)),
        "p90_endpoint_distance_px": float(np.quantile(values, .9)),
        "alar_width_proxy_mape_percent": float(np.mean(width_errors["alar"])),
        "inner_eye_width_proxy_mape_percent": float(np.mean(width_errors["inner_eye"])),
        "by_view_index": {
            key: {"yaw_offset_degrees": manifest["yaw_offsets_degrees"][int(key)],
                  "mean_endpoint_distance_px": float(np.mean(value["endpoint_errors"])),
                  "median_endpoint_distance_px": float(np.median(value["endpoint_errors"])),
                  "alar_width_proxy_mape_percent": float(np.mean(value["alar_width_errors"])),
                  "inner_eye_width_proxy_mape_percent": float(np.mean(value["eye_width_errors"]))}
            for key, value in by_view.items()
        },
        "input_sha256": {
            "input-manifest.json": hashlib.sha256(manifest_bytes).hexdigest(),
            "reference-ratios.json": hashlib.sha256(reference_bytes).hexdigest(),
            "rtmpose-wflw.onnx": hashlib.sha256(detector_path.read_bytes()).hexdigest(),
        },
        "rows": rows,
        "interpretation": "Independent detector proxies test gross endpoint-image alignment, not clinical landmark truth or exact scan correspondence.",
    }
    output = capture / "rtmpose-endpoint-alignment-audit.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))
    return summary


if __name__ == "__main__":
    audit()

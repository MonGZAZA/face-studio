"""Prepare a five-view H3DS manifest without hiding access failures.

H3DS requires an approved access token/archive. This script never downloads
data implicitly. Once available, it chooses five calibrated views nearest the
fixed azimuth targets (-60, -30, 0, 30, 60 degrees) and writes image, camera
and scan paths. The scan is recorded only as an evaluation reference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TARGET_YAWS = np.deg2rad(np.array([-60.0, -30.0, 0.0, 30.0, 60.0]))


def choose_views(cameras, target_yaws=TARGET_YAWS):
    """Return unique camera indices nearest requested azimuths."""
    azimuths = []
    for _, extrinsic in cameras:
        extrinsic = np.asarray(extrinsic, dtype=np.float64)
        rotation, translation = extrinsic[:3, :3], extrinsic[:3, 3]
        center = -rotation.T @ translation
        azimuths.append(np.arctan2(center[0], center[2]))
    azimuths = np.asarray(azimuths)
    chosen, remaining = [], set(range(len(azimuths)))
    for target in np.asarray(target_yaws):
        if not remaining:
            break
        index = min(remaining, key=lambda i: abs(np.arctan2(np.sin(azimuths[i] - target), np.cos(azimuths[i] - target))))
        chosen.append(index)
        remaining.remove(index)
    if len(chosen) != len(target_yaws):
        raise ValueError(f"Only {len(chosen)} unique views available for {len(target_yaws)} targets")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="Extracted H3DS root")
    parser.add_argument("--output", type=Path, default=Path("research-data/h3ds-five-view-manifest.json"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    try:
        from h3ds.dataset import H3DS
    except ImportError as error:
        raise RuntimeError("Install the official h3ds loader with: python -m pip install h3ds") from error
    dataset = H3DS(str(args.root), config_id="config_v2")
    if not dataset.is_available():
        raise RuntimeError(f"H3DS v2 is not complete at {args.root}; obtain the approved access token/archive first")
    scenes = dataset.scenes()
    if args.limit is not None:
        scenes = scenes[:args.limit]
    rows = []
    for scene_id in scenes:
        cameras = dataset.load_cameras(scene_id)
        photos = []
        for index in choose_views(cameras):
            intrinsics, extrinsics = cameras[index]
            extrinsics = np.asarray(extrinsics)
            center = -extrinsics[:3, :3].T @ extrinsics[:3, 3]
            photos.append({"view": int(index), "image": str(args.root / scene_id / "image" / f"img_{index:04}.jpg"),
                           "intrinsics": np.asarray(intrinsics).tolist(), "extrinsics": extrinsics.tolist(),
                           "camera_center": center.tolist(), "yaw_rad": float(np.arctan2(center[0], center[2]))})
        rows.append({"scene": scene_id, "photos": photos,
                     "reference_mesh": str(args.root / scene_id / "full_head.obj"),
                     "reference_source": "H3DS v2 scene scan"})
    output = {"dataset": "H3DS v2", "protocol": "five calibrated views nearest -60,-30,0,30,60 degree camera azimuth targets",
              "subjects": len(rows), "rows": rows,
              "note": "Preparation only; endpoint annotation is still required."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": output["dataset"], "subjects": output["subjects"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()

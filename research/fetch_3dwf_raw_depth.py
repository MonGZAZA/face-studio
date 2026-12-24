"""Range-fetch only the synchronized 3DWF Marker1 depth maps (no full archive)."""
from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path

import fetch_3dwf_raw_rgb as source

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    _, entries = source.remote_zip_directory()
    subjects = range(1, 93)
    cameras = (1, 2, 3)
    jobs = []
    missing = []
    for camera in cameras:
        for subject in subjects:
            name = f"3DWFMarkersSource/Marker1/Camera{camera}/Depth/{subject}.yml"
            if name not in entries:
                missing.append({"subject": subject, "camera": camera})
            else:
                jobs.append((name, entries[name], camera))
    if missing:
        raise RuntimeError(f"Missing depth members: {missing[:5]}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        fetched = list(pool.map(lambda item: source.fetch_member(*item), jobs))
    manifest = {
        "dataset": source.DATASET,
        "license": source.LICENSE,
        "source_archive": source.URL,
        "subset": "Marker1 / synchronized cameras 1-3 / raw depth maps only",
        "subjects": 92,
        "cameras": list(cameras),
        "bytes_fetched_uncompressed": sum(size for _, size, _ in fetched),
        "members": len(fetched),
        "limitations": [
            "Depth maps are Kinect sensor data, not RGB-only phone input.",
            "Depth raster-to-RGB registration is assumed from the paired 640x480 export and must be verified.",
            "No camera extrinsics are applied in this extraction step.",
        ],
    }
    target = ROOT / "research-data" / "3dwf-raw" / "marker1" / "depth-manifest.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("subjects", "cameras", "bytes_fetched_uncompressed", "members")}, indent=2))


if __name__ == "__main__":
    main()

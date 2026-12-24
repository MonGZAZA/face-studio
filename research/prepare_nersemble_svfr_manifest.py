"""Prepare a reproducible manifest for the official NeRSemble SVFR data.

This does not download the gated dataset. After access is approved and the
benchmark archive is downloaded, run:

    python research/prepare_nersemble_svfr_manifest.py <benchmark-folder>

The manifest records every provided RGB image and its participant/image key so
the same subject-level split can be reused by Face Studio and paper baselines.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("benchmark_folder", type=Path)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    root = args.benchmark_folder.resolve()
    if not (root / "svfr").is_dir():
        raise SystemExit(f"Expected {root / 'svfr'}; download the gated NeRSemble SVFR archive first.")

    # The official toolkit is deliberately imported from the checked-out
    # repository when installed locally, so image-key definitions cannot drift.
    try:
        from nersemble_benchmark.constants import BENCHMARK_SVFR_IMAGE_KEYS  # type: ignore
    except ImportError as exc:
        raise SystemExit("Install the official nersemble-benchmark toolkit before preparing the manifest.") from exc

    rows = []
    for participant, keys in BENCHMARK_SVFR_IMAGE_KEYS.items():
        folder = root / "svfr" / f"{participant:03d}"
        for sequence, timestep, serial in keys:
            key = f"{sequence}_{timestep}_{serial}"
            image = folder / key / "rgb.png"
            if not image.is_file():
                raise SystemExit(f"Missing RGB image for participant={participant}, key={key}: {image}")
            rows.append({"participant": int(participant), "image_key": key, "image": str(image.relative_to(root))})

    out = args.output or (root / "face_studio_svfr_manifest.json")
    out.write_text(json.dumps({"dataset": "NeRSemble SVFR", "subjects": sorted({r['participant'] for r in rows}), "images": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} images for {len(set(r['participant'] for r in rows))} subjects to {out}")


if __name__ == "__main__":
    main()

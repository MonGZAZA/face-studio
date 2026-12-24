"""Validate a local NoW validation checkout without fabricating missing data.

The NoW images/scans are access-controlled. This script only creates a stable
manifest when the user has supplied the official validation folder; otherwise
it exits with an explicit acquisition message.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_manifest(dataset: Path) -> dict:
    index = dataset / "imagepathsvalidation.txt"
    if not index.exists():
        raise FileNotFoundError(
            f"Missing {index}. Download/register for the official NoW validation set; "
            "this runner will not substitute another dataset."
        )
    rows = []
    for raw in index.read_text(encoding="utf-8").splitlines():
        rel = raw.strip()
        if not rel or rel.startswith("#"):
            continue
        image = dataset / rel
        rows.append({"relative_image": rel, "image_exists": image.exists()})
    if not rows:
        raise ValueError(f"No validation images listed in {index}")
    missing = [row["relative_image"] for row in rows if not row["image_exists"]]
    if missing:
        raise FileNotFoundError(f"{len(missing)} validation images are missing; first: {missing[0]}")
    scans = dataset / "scans"
    landmarks = dataset / "scans_lmks_onlypp"
    if not scans.exists() or not landmarks.exists():
        raise FileNotFoundError(
            "The official validation scans and scan landmarks are required under "
            "scans/ and scans_lmks_onlypp/."
        )
    return {
        "dataset": "NoW validation",
        "source": "official NoW download",
        "rows": rows,
        "image_count": len(rows),
        "evaluation_code": "research/external/now_evaluation",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("research-data/now-validation/manifest.json"))
    args = parser.parse_args()
    manifest = build_manifest(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()


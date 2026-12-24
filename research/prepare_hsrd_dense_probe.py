"""Stage the five already-fetched HSRD source photos for dense-model smoke scoring.

The output remains under ignored research-data. It uses NTFS hard links where
available, so staging does not duplicate the 4K photo payload. This one-subject
probe is a feasibility check, not an accuracy cohort.
"""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SOURCE = DATA / "hsrd100-subset-v5"
DESTINATION = DATA / "hsrd100-dense-probe"
TAGS = ("A01", "A02", "A03", "A04", "A05")


def main() -> None:
    capture = DESTINATION / "captures" / "1"
    capture.mkdir(parents=True, exist_ok=True)
    for view, tag in enumerate(TAGS):
        source = SOURCE / f"HSR0040-Body-004_{tag}.jpg"
        # Keep the benchmark runner's fixed numeric .png path. PIL/OpenCV
        # inspect the JPEG header, so no conversion or duplicate payload is needed.
        target = capture / f"{view}.png"
        if not source.is_file():
            raise FileNotFoundError(source)
        if target.exists():
            if source.read_bytes() != target.read_bytes():
                raise ValueError(f"Staged photo changed: {target}")
        else:
            try:
                target.hardlink_to(source)
            except OSError:
                target.write_bytes(source.read_bytes())
    manifest = {
        "dataset": "HSRD-100 one-pose source-photo probe",
        "subject_split": "single person feasibility diagnostic",
        "view_count": len(TAGS),
        "rows": [{"subject": 1, "photos": [f"{i}.png" for i in range(len(TAGS))]}],
        "source_pose": "HSR0040-Body-004",
        "source_camera_tags": list(TAGS),
        "scan_reference": "research-data/hsrd100-sample/HSR0040-Body-004_LOD2.obj",
        "license": "CC BY 4.0; cite Digital Reality Lab / HSRD-100",
        "limitations": [
            "One person and one pose only.",
            "Full-body 112-camera photogrammetry capture, not phone photos.",
            "Camera-to-scan registration is unresolved; no accuracy score is produced.",
        ],
    }
    (DESTINATION / "input-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Staged {len(TAGS)} source photos at {DESTINATION}")


if __name__ == "__main__":
    main()

"""Stage the 3DWF RGB, detector model, and exact 468-point mirror map for L4 TTA."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/external_bench/3dwf"
ARTIFACTS = ROOT / "artifacts/agent2_colab_explorer"
BRIDGE = Path(r"G:\My Drive\face-studio-colab")
NAME = "agent2_wave1_3dwf_tta_payload.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    manifest_path = DATA / "five_view_auxiliary_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("subjects") != 92 or manifest.get("selectedViewsPerSubject") != 5:
        raise ValueError("Unexpected 3DWF evaluation manifest")
    canonical = (ROOT / "src/data/canonicalFace.ts").read_text(encoding="utf-8")
    match = re.search(r"MIRROR_MAP = new Uint16Array\(\[(.*?)\]\);", canonical, re.S)
    if not match:
        raise ValueError("Could not read the generated MediaPipe canonical mirror map")
    mirror = [int(value) for value in re.findall(r"\d+", match.group(1))]
    if len(mirror) != 468 or any(mirror[mirror[i]] != i for i in range(468)):
        raise ValueError("Canonical 468-point mirror map is not an involutive permutation")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    payload = ARTIFACTS / NAME
    with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for path in (manifest_path, DATA / "five_view_auxiliary_478.npz", ROOT / "public/models/face_landmarker.task"):
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("data/external_bench/3dwf/mirror_map_468.json",
                         json.dumps({"source": "src/data/canonicalFace.ts MIRROR_MAP", "indices": mirror}))
        for row in manifest["rows"]:
            if len(row["views"]) != 5:
                raise ValueError(f"Expected five RGB views for {row['identity']}")
            for item in row["views"]:
                path = DATA / item["rgb"]
                if not path.is_file():
                    raise FileNotFoundError(path)
                archive.write(path, (Path("data/external_bench/3dwf") / item["rgb"]).as_posix())

    BRIDGE.joinpath("data").mkdir(parents=True, exist_ok=True)
    destination = BRIDGE / "data" / NAME
    shutil.copy2(payload, destination)
    if sha256(payload) != sha256(destination):
        raise IOError("Drive copy SHA-256 mismatch")
    record = {"name": NAME, "bytes": payload.stat().st_size, "sha256": sha256(payload),
              "localPath": str(payload), "drivePath": str(destination)}
    local_manifest = ARTIFACTS / "agent2_wave1_3dwf_tta_payload_manifest.json"
    local_manifest.write_text(json.dumps({"dataset": "3DWF", "subjects": 92, "viewsPerSubject": 5,
                                          "evaluationOnly": True, "packages": [record]}, indent=2) + "\n",
                              encoding="utf-8")
    remote_manifest = BRIDGE / "data" / "agent2_wave1_3dwf_tta_payload_manifest.json"
    shutil.copy2(local_manifest, remote_manifest)
    if sha256(local_manifest) != sha256(remote_manifest):
        raise IOError("Drive manifest SHA-256 mismatch")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

"""Stage L4 TTA landmarks and read-only production fusion sources for Colab."""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/agent2_colab_explorer"
LANDMARKS = ARTIFACTS / "agent2_wave1_flip_tta_3dwf_landmarks.npz"
BRIDGE = Path(r"G:\My Drive\face-studio-colab")
NAME = "agent2_wave1_fuseshape_payload.zip"
SOURCES = (
    "src/reconstruct/fusion.ts",
    "src/reconstruct/align.ts",
    "src/reconstruct/math.ts",
    "src/reconstruct/mesh.ts",
    "src/cameraModel.ts",
    "src/core/landmarks.ts",
    "src/data/canonicalFace.ts",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if not LANDMARKS.is_file():
        raise FileNotFoundError(LANDMARKS)
    destination = ARTIFACTS / NAME
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        archive.write(LANDMARKS, "artifacts/agent2_colab_explorer/agent2_wave1_flip_tta_3dwf_landmarks.npz")
        for rel in SOURCES:
            archive.write(ROOT / rel, rel)
    drive = BRIDGE / "data" / NAME
    drive.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(destination, drive)
    if sha256(destination) != sha256(drive):
        raise IOError("Wave 1 fuseShape payload Drive hash mismatch")
    record = {"name":NAME,"bytes":destination.stat().st_size,"sha256":sha256(destination),
              "localPath":str(destination),"drivePath":str(drive),"readonlyProductionSources":list(SOURCES)}
    local_manifest = ARTIFACTS / "agent2_wave1_fuseshape_payload_manifest.json"
    local_manifest.write_text(json.dumps({"experiment":"agent2_w1_flip_tta_3dwf","packages":[record]},indent=2)+"\n",
                              encoding="utf-8")
    remote_manifest = BRIDGE / "data" / "agent2_wave1_fuseshape_payload_manifest.json"
    shutil.copy2(local_manifest, remote_manifest)
    if sha256(local_manifest) != sha256(remote_manifest):
        raise IOError("Wave 1 fuseShape manifest Drive hash mismatch")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

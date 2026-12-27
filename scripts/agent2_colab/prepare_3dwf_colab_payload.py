"""Package verified 3DWF inputs and read-only research code for the L4 worker."""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/external_bench/3dwf"
ARTIFACTS = ROOT / "artifacts/agent2_colab_explorer"
BRIDGE = Path(r"G:\My Drive\face-studio-colab")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def add_file(archive: zipfile.ZipFile, path: Path, rel: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    archive.write(path, rel.as_posix())


def main() -> None:
    manifest_path = DATA / "five_view_auxiliary_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("subjects") != 92 or manifest.get("selectedViewsPerSubject") != 5:
        raise ValueError("Expected the final 92-subject, five-view 3DWF cohort")
    if manifest.get("clinicalAnchorsAvailable") is not False:
        raise ValueError("3DWF must remain explicitly nonclinical")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    code_zip = ARTIFACTS / "agent2_3dwf_code_bundle.zip"
    with zipfile.ZipFile(code_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for folder in (ROOT / "research", ROOT / "scripts"):
            for path in sorted(folder.glob("*.py")):
                add_file(archive, path, path.relative_to(ROOT))
        add_file(archive, ROOT / "scripts/agent2_colab/score_3dwf_l4.py",
                 Path("scripts/agent2_colab/score_3dwf_l4.py"))

    payload_zip = ARTIFACTS / "agent2_3dwf_payload.zip"
    with zipfile.ZipFile(payload_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        fixed = (
            DATA / "five_view_auxiliary_manifest.json",
            DATA / "five_view_auxiliary_478.json",
            DATA / "five_view_auxiliary_478.npz",
            ARTIFACTS / "agent2_3dwf_fuseshape_inputs.npz",
            DATA / "source/README_3DWF.txt",
        )
        for path in fixed:
            add_file(archive, path, path.relative_to(ROOT))
        for row in manifest["rows"]:
            for item in row["views"]:
                add_file(archive, DATA / item["rgb"], Path("data/external_bench/3dwf") / item["rgb"])
            for item in row["targets"]:
                for key in ("pcd", "landmarks3d"):
                    add_file(archive, DATA / item[key], Path("data/external_bench/3dwf") / item[key])
        for version in ("v6", "v8", "v9"):
            source = ROOT / f"artifacts/cgf_{version}_checkpoints/CGF-{version}-Full.pt"
            add_file(archive, source, source.relative_to(ROOT))

    BRIDGE.joinpath("code").mkdir(parents=True, exist_ok=True)
    BRIDGE.joinpath("data").mkdir(parents=True, exist_ok=True)
    destinations = {
        code_zip: BRIDGE / "code/agent2_3dwf_code_bundle.zip",
        payload_zip: BRIDGE / "data/agent2_3dwf_payload.zip",
    }
    records = []
    for source, destination in destinations.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        source_hash, drive_hash = sha256(source), sha256(destination)
        if source_hash != drive_hash:
            raise IOError(f"Drive copy hash mismatch: {destination}")
        records.append({"name": destination.name, "bytes": destination.stat().st_size,
                        "sha256": drive_hash, "localPath": str(source),
                        "drivePath": str(destination)})

    inventory = {"dataset": "3DWF", "evaluationOnly": True, "subjects": 92,
                 "viewsPerSubject": 5, "landmarksPerView": 478,
                 "license": "CC-BY-NC-SA-4.0", "calibrationPassedToInference": False,
                 "clinicalAnchorsAvailable": False, "registered5023VertexTopologyAvailable": False,
                 "packages": records}
    inventory_path = ARTIFACTS / "agent2_3dwf_colab_payload_manifest.json"
    inventory_path.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    drive_inventory = BRIDGE / "data/agent2_3dwf_payload_manifest.json"
    shutil.copy2(inventory_path, drive_inventory)
    if sha256(drive_inventory) != sha256(inventory_path):
        raise IOError(f"Drive inventory hash mismatch: {drive_inventory}")
    print(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    main()

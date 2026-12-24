"""Convert a prepared FaceScape manifest into Face Studio-style five captures."""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def materialize(manifest_path, output_root):
    manifest = json.loads(Path(manifest_path).read_text())
    output_root = Path(output_root)
    captures_root = output_root / "captures"
    rows = []
    for source_row in manifest["rows"]:
        subject = f"{source_row['identity']}_{source_row['expression']}"
        capture_dir = captures_root / subject
        capture_dir.mkdir(parents=True, exist_ok=True)
        materialized_views = []
        for index, view in enumerate(source_row["views"]):
            image_path = Path(view["image"])
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(image_path)
            k = np.asarray(view["K"], dtype=np.float64)
            distortion = np.asarray(view.get("distortion", []), dtype=np.float64)
            if distortion.size:
                image = cv2.undistort(image, k, distortion)
            destination = capture_dir / f"{index}.png"
            if not cv2.imwrite(str(destination), image):
                raise IOError(f"Could not write {destination}")
            materialized_views.append({"index": index, "source_view": view["view"],
                                      "source_image": str(image_path), "K": view["K"],
                                      "Rt": view["Rt"], "width": int(image.shape[1]),
                                      "height": int(image.shape[0])})
        mesh_destination = output_root / "meshes" / subject
        mesh_destination.mkdir(parents=True, exist_ok=True)
        mesh_path = Path(source_row["mesh"])
        copied_mesh = mesh_destination / mesh_path.name
        shutil.copy2(mesh_path, copied_mesh)
        rows.append({"subject": subject, "identity": source_row["identity"],
                     "expression": source_row["expression"], "captures": materialized_views,
                     "mesh": str(copied_mesh), "truth_ratio": float(source_row["truth_ratio"]),
                     "landmark_indices": source_row["landmark_indices"]})
    output_root.mkdir(parents=True, exist_ok=True)
    result = {"source_manifest": str(manifest_path), "protocol": manifest.get("protocol", {}), "rows": rows}
    (output_root / "input-manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = materialize(args.manifest, args.output)
    print(json.dumps({"rows": len(result["rows"]), "output": args.output}, indent=2))


if __name__ == "__main__":
    main()

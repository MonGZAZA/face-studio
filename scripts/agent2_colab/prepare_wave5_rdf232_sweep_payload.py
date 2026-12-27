"""Stage the 232-subject Wave 5 real-photo sweep inputs for Colab.

This only packages existing training photos and a stripped manifest. Calibrated
camera poses are used locally to create a source-photo trajectory map, then are
omitted from the Colab manifest and all selector inputs.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "research-data/realdenseface-av256-train-alt"
SCAN_CACHE = ROOT / "artifacts/v9_campaign/rdf_5023_scan_cache.npz"
OUT = ROOT / "artifacts/agent2_colab_explorer/stage"


def face_center(photos: list[dict]) -> np.ndarray:
    precision, rhs = np.zeros((3, 3)), np.zeros(3)
    for photo in photos:
        ext = np.asarray(photo["extrinsics"], dtype=np.float64)
        rotation, translation = ext[:, :3], ext[:, 3]
        origin = -rotation.T @ translation
        direction = rotation.T @ np.asarray([0., 0., 1.])
        direction /= np.linalg.norm(direction)
        projector = np.eye(3) - np.outer(direction, direction)
        precision += projector
        rhs += projector @ origin
    return np.linalg.solve(precision, rhs)


def main() -> None:
    source_manifest = json.loads((SOURCE / "input-manifest.json").read_text(encoding="utf-8"))
    scan_cache = np.load(SCAN_CACHE, allow_pickle=False)
    subject_ids = set(map(int, scan_cache["tr_sids"]))
    manifest_rows, paths, members = [], {}, []
    for row in source_manifest["rows"]:
        sid = int(row["subject"])
        if sid not in subject_ids:
            continue
        center = face_center(row["photos"])
        cam = []
        photos = []
        for photo in row["photos"]:
            ext = np.asarray(photo["extrinsics"], dtype=np.float64)
            camera = -ext[:, :3].T @ ext[:, 3]
            direction = center - camera
            direction /= np.linalg.norm(direction)
            yaw = float(np.degrees(np.arctan2(direction[0], direction[2])))
            view = int(photo["view"])
            cam.append((view, yaw))
            photos.append({"view": view, "width": int(photo["width"]), "height": int(photo["height"])})
        trajectory = []
        for t in range(30):
            target_yaw = 42. * np.sin(2. * np.pi * t / 29. - np.pi / 2.)
            trajectory.append(min(cam, key=lambda pair: abs(pair[1] - target_yaw))[0])
        paths[str(sid)] = trajectory
        used = set(trajectory)
        manifest_rows.append({"subject": sid, "photos": [p for p in photos if p["view"] in used]})
        for view in sorted(used):
            rel = f"captures/{sid}/{view}.png"
            members.append((SOURCE / rel, rel))
    if len(manifest_rows) != 232:
        raise RuntimeError(f"Expected 232 training subjects, found {len(manifest_rows)}")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "agent2_wave5_rdf232_manifest.json"
    paths_path = OUT / "agent2_wave5_rdf232_trajectory_paths.json"
    manifest_path.write_text(json.dumps({"rows": manifest_rows}, separators=(",", ":")), encoding="utf-8")
    paths_path.write_text(json.dumps(paths, separators=(",", ":")), encoding="utf-8")
    archive = OUT / "agent2_wave5_rdf232_sweep.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(manifest_path, arcname="manifest.json")
        tar.add(paths_path, arcname="trajectory_paths.json")
        for source, arcname in members:
            tar.add(source, arcname=arcname)
    digest = hashlib.sha256()
    with archive.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    print(json.dumps({"subjects": len(manifest_rows), "photos": len(members),
                      "archive": str(archive.resolve()), "bytes": archive.stat().st_size,
                      "sha256": digest.hexdigest()}, indent=2))


if __name__ == "__main__":
    main()

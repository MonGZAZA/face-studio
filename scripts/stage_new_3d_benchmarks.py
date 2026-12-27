"""Audit and download only the official DAD-3DHeads evaluation archives."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
HUB = "https://huggingface.co"
REPO = "t-martyniuk/DAD-3DHeadsDataset"
STAGING = ROOT / "data/external_bench/dad-3dheads"
AUDIT = ROOT / "artifacts/external_benchmarks/source_access.json"
DETECTOR = ROOT / "public/models/face_landmarker.task"


def credential():
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    token_path = Path(os.environ.get("HF_TOKEN_PATH", home / "token"))
    return (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            or (token_path.read_text().strip() if token_path.is_file() else None))


def download(url, destination, spec, headers):
    expected = spec["lfs"]["oid"].removeprefix("sha256:")
    def verify(path):
        with path.open("rb") as stream:
            return path.stat().st_size == spec["size"] and hashlib.file_digest(stream, "sha256").hexdigest() == expected

    if destination.exists():
        if not verify(destination):
            raise ValueError(f"Existing archive disagrees with the pinned revision: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".tar.partial")
    with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        with partial.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                stream.write(chunk)
    if not verify(partial):
        raise ValueError(f"Size or SHA-256 mismatch: {partial}")
    partial.replace(destination)


def stage_registered_manifest(manifest_path):
    """Stage verified input geometry and all iris landmarks from real or rendered views."""
    import mediapipe as mp
    import numpy as np

    manifest_path = manifest_path.resolve()
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset = doc["dataset"]
    if (not re.fullmatch(r"[a-zA-Z0-9_-]+", dataset) or "texas" in dataset.lower()
            or doc["split"] not in {"validation", "test"} or doc["evaluationOnly"] is not True):
        raise ValueError("Expected an allowed dataset and evaluation-only validation or test split")
    source_root = manifest_path.parent

    def source(path):
        candidate = (source_root / path).resolve()
        if not candidate.is_relative_to(source_root):
            raise ValueError(f"Manifest path escapes its dataset directory: {path}")
        return candidate

    def sha(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    rows = doc["rows"]
    identities = [str(row["identity"]) for row in rows]
    if len(set(identities)) != len(rows) or any(not identity.strip() for identity in identities):
        raise ValueError("Expected one five-view row per nonempty native identity")
    overlap = set(identities).intersection(map(str, doc["knownTrainingIdentities"]))
    if overlap:
        raise ValueError(f"Evaluation manifest overlaps {len(overlap)} known training identities")
    if doc["viewRegime"] not in {"real_same_identity", "synthetic_perspective"}:
        raise ValueError("Declare either real same-identity captures or synthetic perspective renders")
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(DETECTOR)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1)
    points, sizes, scans, landmarks_mm, retained, excluded = [], [], [], [], [], []
    all_faces = None
    all_photo_hashes = set()
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for row in rows:
            identity = str(row["identity"])
            view_hashes = row["rgbSha256"]
            distinct = set(view_hashes)
            if len(row["rgb"]) != 5 or len(view_hashes) != 5 or len(distinct) != 5 or all_photo_hashes & distinct:
                raise ValueError("Each row needs five distinct photos with no cross-row reuse")
            all_photo_hashes.update(distinct)
            mesh_path = source(row["scanNpz"])
            if sha(mesh_path) != row["scanSha256"]:
                raise ValueError(f"Scan hash mismatch for {identity}")
            with np.load(mesh_path, allow_pickle=False) as mesh:
                vertices = mesh["vertices_mm"].astype(np.float32)
                faces = mesh["faces"]
                anchors = mesh["clinical_anchors_mm"].astype(np.float32)
            if (vertices.shape != (5023, 3) or anchors.shape != (7, 3)
                    or not np.isfinite(vertices).all() or not np.isfinite(anchors).all()
                    or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
                    or not len(faces) or faces.min() < 0 or faces.max() >= 5023):
                raise ValueError(f"Invalid registered geometry or clinical anchor array for {identity}")
            edges = vertices[faces]
            if np.any(np.linalg.norm(np.cross(edges[:, 1]-edges[:, 0], edges[:, 2]-edges[:, 0]), axis=1) <= 1e-8):
                raise ValueError(f"Degenerate registered triangles for {identity}")
            if all_faces is None:
                all_faces = faces
            if not np.array_equal(all_faces, faces):
                raise ValueError("Registered runs require one shared triangle topology")
            obs, dims = [], []
            for photo, expected_hash in zip(row["rgb"], view_hashes, strict=True):
                path = source(photo)
                if sha(path) != expected_hash:
                    raise ValueError(f"Photo hash mismatch for {identity}")
                image = mp.Image.create_from_file(str(path))
                result = landmarker.detect(image)
                if not result.face_landmarks or len(result.face_landmarks[0]) != 478:
                    continue
                observation = np.array([(p.x, p.y, p.z) for p in result.face_landmarks[0]], dtype=np.float32)
                if not np.isfinite(observation).all():
                    continue
                obs.append(observation)
                dims.append((image.width, image.height))
            if len(obs) != 5:
                excluded.append({"identity": identity, "viewsDetected": len(obs)})
                continue
            retained.append(identity)
            points.append(obs)
            sizes.append(dims)
            scans.append(vertices)
            landmarks_mm.append(anchors)
    if not retained:
        raise ValueError(f"No complete five-view subjects ({len(excluded)} excluded)")
    endpoints = np.asarray(landmarks_mm)
    eye = endpoints[:, [2, 3, 5, 6]]
    center = eye.mean(axis=1)
    _, singular, vh = np.linalg.svd(eye-center[:, None], full_matrices=False)
    icd = np.linalg.norm(endpoints[:, 2]-endpoints[:, 3], axis=1)
    if np.any(icd <= 0) or np.any(singular[:, 1] <= 1e-6):
        raise ValueError("Degenerate ICD or eye plane in clinical anchors")
    alar = np.linalg.norm(endpoints[:, 0]-endpoints[:, 1], axis=1)
    tip = np.abs(np.sum((endpoints[:, 4]-center)*vh[:, -1], axis=1))
    output = ROOT / "data/external_bench" / dataset / f"{doc['split']}_{doc['viewRegime']}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, identity=retained, landmarks=np.asarray(points), image_wh=np.asarray(sizes),
                            vertices_mm=np.asarray(scans), faces=all_faces, clinical_anchors_mm=endpoints,
                            alar_mm=alar, icd_mm=icd, tip_projection_mm=tip, ratio=alar/icd)
    temporary.replace(output)
    output.with_suffix(".json").write_text(json.dumps({
        "dataset": dataset, "split": doc["split"], "viewRegime": doc["viewRegime"], "evaluationOnly": True,
        "manifestSha256": sha(manifest_path), "detectorSha256": sha(DETECTOR), "subjects": len(retained),
        "excludedIncomplete": excluded, "vertexCount": 5023, "landmarksPerView": 478,
        "groundTruthStatus": doc.get("groundTruthStatus", "registered source geometry; anchor provenance requires review"),
        "anchorProvenance": doc.get("anchorProvenance", "unspecified"),
        "anchorOrder": ["alar right", "alar left", "inner eye right", "inner eye left", "nose tip",
                        "outer eye right", "outer eye left"],
        "calibrationPassedToDetectorOrModel": False, "knownTrainingIdentityOverlap": 0,
    }, indent=2) + "\n", encoding="utf-8")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--registered-manifest", type=Path)
    args = parser.parse_args()
    if args.registered_manifest:
        if args.download:
            parser.error("Use separate calls for the official archive download and registered manifest staging")
        stage_registered_manifest(args.registered_manifest)
        return
    api = f"{HUB}/api/datasets/{REPO}"
    metadata = requests.get(api, timeout=30)
    metadata.raise_for_status()
    metadata = metadata.json()
    revision = metadata["sha"]
    tree = requests.get(f"{api}/tree/{revision}", timeout=30)
    tree.raise_for_status()
    files = {item["path"]: item for item in tree.json()}
    token = credential()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    archives = {}
    for name in ("val.tar", "test.tar"):
        url = f"{HUB}/datasets/{REPO}/resolve/{revision}/{name}"
        response = requests.head(url, headers=headers, timeout=30)
        archives[name] = {"url": url, "httpStatus": response.status_code, "bytes": files[name]["size"]}
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps({"repository": REPO, "revision": revision, "accessGate": metadata["gated"],
                                 "evaluationArchives": archives}, indent=2) + "\n", encoding="utf-8")
    print(AUDIT)
    if args.download:
        for name, record in archives.items():
            if record["httpStatus"] >= 400:
                raise SystemExit(f"Provider denied {name} (HTTP {record['httpStatus']}). Approved Hugging Face access is required.")
            download(record["url"], STAGING / revision / name, files[name], headers)


if __name__ == "__main__":
    main()

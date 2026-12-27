"""Stage an evaluation-only five-view subset of the public 3DWF RGB-D dataset.

3DWF supplies five 3D point annotations per capture, not the project's seven
clinical anchors or a 5,023-vertex registered mesh. This utility preserves the
native PCD targets and records that limitation in the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/external_bench/3dwf"
SOURCE = DATA / "source"
RAW_ZIP = SOURCE / "3DWFMarkersSource.zip"
PCD_ZIP = SOURCE / "3DWFMarkersDataset-2K.zip"
DETECTOR = ROOT / "public/models/face_landmarker.task"
MARKERS = tuple(range(1, 11))
CAMERAS = tuple((marker - 1) % 3 + 1 for marker in MARKERS)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_extract_member(archive: zipfile.ZipFile, member: str, destination: Path) -> None:
    if member not in archive.namelist():
        raise FileNotFoundError(f"Missing dataset member: {member}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    with archive.open(member) as source, temporary.open("wb") as output:
        shutil.copyfileobj(source, output)
    temporary.replace(destination)


def marker_subjects(archive: zipfile.ZipFile) -> dict[int, set[int]]:
    result = {marker: set() for marker in range(1, 11)}
    for name in archive.namelist():
        parts = name.split("/")
        if len(parts) == 3 and parts[0] == "3DWFMarkersDataset-2K":
            try:
                marker = int(parts[1].removeprefix("Marker"))
                subject = int(parts[2].removesuffix(".pcd"))
            except ValueError:
                continue
            if parts[2].endswith(".pcd") and marker in result:
                result[marker].add(subject)
    return result


def select_complete_subjects(pcd_archive: zipfile.ZipFile) -> list[int]:
    available = marker_subjects(pcd_archive)
    return sorted(subject for subject in set.union(*available.values())
                  if sum(subject in available[m] for m in MARKERS) >= 5)


def extract() -> Path:
    if not RAW_ZIP.is_file() or not PCD_ZIP.is_file():
        raise FileNotFoundError("The verified 3DWF source and 2K archives must be staged first")
    rows = []
    with zipfile.ZipFile(RAW_ZIP) as raw, zipfile.ZipFile(PCD_ZIP) as pcd:
        subjects = select_complete_subjects(pcd)
        raw_names = set(raw.namelist())
        for subject in subjects:
            views = []
            targets = []
            for marker, camera in zip(MARKERS, CAMERAS, strict=True):
                rgb_member = (f"3DWFMarkersSource/Marker{marker}/Camera{camera}/RGB/"
                              f"{subject}.jpg")
                pcd_member = f"3DWFMarkersDataset-2K/Marker{marker}/{subject}.pcd"
                landmarks_member = (f"3DWFMarkersDataset-2K/Marker{marker}/"
                                    f"{subject}-3DLandmarks.txt")
                if pcd_member not in pcd.namelist():
                    continue
                if rgb_member not in raw_names:
                    raise FileNotFoundError(rgb_member)
                rgb_rel = Path("rgb") / f"subject_{subject:03d}" / f"marker_{marker}.jpg"
                pcd_rel = Path("targets") / f"subject_{subject:03d}" / f"marker_{marker}.pcd"
                lm_rel = Path("targets") / f"subject_{subject:03d}" / f"marker_{marker}_landmarks3d.txt"
                safe_extract_member(raw, rgb_member, DATA / rgb_rel)
                safe_extract_member(pcd, pcd_member, DATA / pcd_rel)
                safe_extract_member(pcd, landmarks_member, DATA / lm_rel)
                views.append({"marker": marker, "camera": camera, "rgb": rgb_rel.as_posix(),
                              "rgbSha256": digest(DATA / rgb_rel)})
                targets.append({"marker": marker, "pcd": pcd_rel.as_posix(),
                                "pcdSha256": digest(DATA / pcd_rel),
                                "landmarks3d": lm_rel.as_posix(),
                                "landmarks3dSha256": digest(DATA / lm_rel)})
            rows.append({"identity": f"3dwf_{subject:03d}", "nativeSubjectId": subject,
                         "views": views, "targets": targets})
    doc = {
        "dataset": "3DWF",
        "source": "https://doi.org/10.21950/UBTZOR",
        "license": "CC-BY-NC-SA-4.0",
        "evaluationOnly": True,
        "split": "test",
        "viewRegime": "five distinct marker captures; five uncalibrated RGB images; camera metadata is not passed to inference",
        "candidateMarkers": list(MARKERS),
        "candidateCameras": list(CAMERAS),
        "subjects": len(rows),
        "excludedForFewerThanFiveNativeTargets": 92 - len(rows),
        "landmarksPerView": 478,
        "nativeGroundTruth": "per-marker registered 2K PCD with five projected 3D points",
        "clinicalAnchorsAvailable": False,
        "registered5023VertexTopologyAvailable": False,
        "crossDatasetTrainingIdentityOverlap": "not verifiable from native numeric IDs",
        "rows": rows,
    }
    manifest = DATA / "five_view_auxiliary_manifest.json"
    manifest.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(manifest)
    return manifest


def detect(manifest_path: Path) -> Path:
    import mediapipe as mp
    import numpy as np

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["evaluationOnly"] is not True or manifest["clinicalAnchorsAvailable"]:
        raise ValueError("Unexpected 3DWF manifest status")
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(DETECTOR)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
    )
    landmarks, wh, retained, selected_rows, excluded = [], [], [], [], []
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for row in manifest["rows"]:
            valid_views, failures = [], []
            for view in row["views"]:
                path = DATA / view["rgb"]
                if digest(path) != view["rgbSha256"]:
                    raise ValueError(f"RGB SHA-256 mismatch: {path}")
                image = mp.Image.create_from_file(str(path))
                result = detector.detect(image)
                if not result.face_landmarks or len(result.face_landmarks[0]) != 478:
                    failures.append({"marker": view["marker"],
                                     "landmarkCount": 0 if not result.face_landmarks else len(result.face_landmarks[0])})
                    continue
                points = np.asarray([(p.x, p.y, p.z) for p in result.face_landmarks[0]], dtype=np.float32)
                if not np.isfinite(points).all():
                    failures.append({"marker": view["marker"], "reason": "non-finite detector output"})
                    continue
                valid_views.append((view, points, (image.width, image.height)))
            if len(valid_views) >= 5:
                chosen = valid_views[:5]
                retained.append(row["identity"])
                landmarks.append([item[1] for item in chosen])
                wh.append([item[2] for item in chosen])
                selected_markers = {item[0]["marker"] for item in chosen}
                selected_rows.append({**row, "views": [item[0] for item in chosen],
                                      "targets": [target for target in row["targets"]
                                                  if target["marker"] in selected_markers],
                                      "detectorValidCandidateMarkers": [item[0]["marker"]
                                                                         for item in valid_views]})
            else:
                excluded.append({"identity": row["identity"], "validViews": len(valid_views),
                                 "detectorFailures": failures})
    output = DATA / "five_view_auxiliary_478.npz"
    with output.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, identity=np.asarray(retained), landmarks=np.asarray(landmarks),
                            image_wh=np.asarray(wh, dtype=np.int32))
    output.with_suffix(".partial").replace(output)
    metadata = {"subjectsDetected": len(retained), "subjectsExcluded": excluded,
                "viewsPerSubject": 5, "landmarksPerView": 478,
                "detectorSha256": digest(DETECTOR), "calibrationPassedToDetectorOrModel": False,
                "nativeGroundTruth": manifest["nativeGroundTruth"],
                "clinicalAnchorsAvailable": False, "evaluationOnly": True}
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    manifest["rows"] = selected_rows
    manifest["subjects"] = len(selected_rows)
    manifest["selectedViewsPerSubject"] = 5
    manifest["selectionRule"] = "first five marker IDs with a native 2K target and 478 frozen-detector landmarks; selection uses no model output or target error"
    manifest["detectorExcluded"] = excluded
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "detect"))
    parser.add_argument("--manifest", type=Path, default=DATA / "five_view_auxiliary_manifest.json")
    args = parser.parse_args()
    if args.action == "extract":
        extract()
    else:
        detect(args.manifest)


if __name__ == "__main__":
    main()

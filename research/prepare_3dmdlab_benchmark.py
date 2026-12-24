"""Prepare the public iBUG 3dMDLab real scans as a frozen two-view cohort.

The official archive has two 3dMD camera images and corresponding LSFM
registered scan meshes for each of four subjects. This preparation script
keeps subject IDs intact, hashes source members, and derives a small scan-side
alar-width / inner-canthal-width reference from the upstream LSFM 68-point
index list. The images and scans are research data; they are not copied into
source control.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import pickle

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data" / "3dmdlab-real"
SOURCE = DATA / "source" / "3dMDLab_real"
INDEX_PATH = ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl"
SUBJECTS = (1, 2, 3, 4)
VIEWS = ("a", "b")
ALAR_PAIR = (31, 35)
INNER_CANTHI_PAIR = (39, 42)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_pts(path: Path) -> np.ndarray:
    body = path.read_text(encoding="utf-8").split("{", 1)[1].split("}", 1)[0]
    points = np.asarray([[float(value) for value in line.split()]
                         for line in body.splitlines() if line.strip()], dtype=np.float64)
    if points.shape != (68, 2) or not np.isfinite(points).all():
        raise ValueError(f"Expected 68 finite 2D points in {path}, got {points.shape}")
    return points


def read_obj_vertices(path: Path) -> np.ndarray:
    points = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("v "):
                fields = line.split()
                points.append([float(value) for value in fields[1:4]])
    result = np.asarray(points, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3 or not np.isfinite(result).all():
        raise ValueError(f"Invalid scan vertices in {path}")
    return result


def pair_distance(points: np.ndarray, pair: tuple[int, int]) -> float:
    return float(np.linalg.norm(points[pair[0]] - points[pair[1]]))


def main() -> None:
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"Extract the official 3dMDLab real archive first: {SOURCE}")
    if not INDEX_PATH.is_file():
        raise FileNotFoundError(f"Missing official LSFM landmark indices: {INDEX_PATH}")
    with INDEX_PATH.open("rb") as stream:
        lsfm_indices = np.asarray(pickle.load(stream), dtype=np.int64)
    if lsfm_indices.shape != (68,):
        raise ValueError(f"Expected 68 LSFM landmark indices, got {lsfm_indices.shape}")

    capture_root = DATA / "captures"
    rows, reference_rows = [], []
    for subject in SUBJECTS:
        subject_dir = capture_root / str(subject)
        subject_dir.mkdir(parents=True, exist_ok=True)
        photos, scan_refs = [], []
        for view, suffix in enumerate(VIEWS):
            key = f"{subject}{suffix}"
            image = SOURCE / "Images_and_Landmarks" / f"{key}.bmp"
            landmarks = SOURCE / "Images_and_Landmarks" / f"{key}.pts"
            scan = SOURCE / "Ground_Truth" / f"{key}.obj"
            for path in (image, landmarks, scan):
                if not path.is_file():
                    raise FileNotFoundError(path)

            output_image = subject_dir / f"{view}.png"
            if not output_image.exists():
                with Image.open(image) as opened:
                    opened.convert("RGB").save(output_image, format="PNG", optimize=True)
            with Image.open(output_image) as opened:
                image_size = opened.size
                if opened.mode != "RGB":
                    raise ValueError(f"Unexpected image mode for {output_image}: {opened.mode}")

            image_points = read_pts(landmarks)
            scan_vertices = read_obj_vertices(scan)
            if int(lsfm_indices.max()) >= len(scan_vertices):
                raise ValueError(f"Landmark indices exceed the mesh vertex count for {scan}")
            scan_landmarks = scan_vertices[lsfm_indices]
            alar = pair_distance(scan_landmarks, ALAR_PAIR)
            inner_canthal = pair_distance(scan_landmarks, INNER_CANTHI_PAIR)
            ratio = alar / inner_canthal
            if not np.isfinite(ratio) or min(alar, inner_canthal) <= 0:
                raise ValueError(f"Invalid scan-side ratio for {key}")
            image_ratio = pair_distance(image_points, ALAR_PAIR) / pair_distance(image_points, INNER_CANTHI_PAIR)

            photos.append({"view": view, "capture_key": key, "image": f"captures/{subject}/{view}.png",
                           "source_image": str(image.relative_to(DATA)), "source_landmarks": str(landmarks.relative_to(DATA)),
                           "source_image_sha256": digest(image), "source_landmarks_sha256": digest(landmarks),
                           "image_size": list(image_size), "source_landmark_origin": "official 68-point image annotations"})
            scan_refs.append({"capture_key": key, "scan": str(scan.relative_to(DATA)),
                              "scan_sha256": digest(scan), "scan_vertices": len(scan_vertices),
                              "reference_source": "3dMD scan registered to LSFM; official 68-point topology indices",
                              "alar_width": alar, "inner_canthal_width": inner_canthal,
                              "ratio": ratio, "provided_2d_ratio": float(image_ratio)})
        rows.append({"subject": subject, "photos": photos, "reference_scans": scan_refs})
        reference_rows.extend({"subject": subject, **scan_ref} for scan_ref in scan_refs)

    archive = DATA.parent / "3dmdlab-real.zip"
    manifest = {
        "dataset": "iBUG 3dMDLab real",
        "source": "https://ibug.doc.ic.ac.uk/resources/itwmm/",
        "archive": str(archive.relative_to(ROOT)),
        "archive_sha256": digest(archive),
        "official_evaluation_code": "research/external/itwmm/evaluation",
        "official_lsfm_landmark_indices": str(INDEX_PATH.relative_to(ROOT)),
        "protocol": "Two paired 3dMD-camera images per subject; scan-only anatomical ratio references. Four subjects are the independent statistical units.",
        "view_count": 2,
        "ratio_definition": "3D distance between standard 68-point nose-alar landmarks 31 and 35 divided by distance between inner-canthal landmarks 39 and 42.",
        "rows": rows,
    }
    (DATA / "input-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    references = {"dataset": manifest["dataset"], "ratio_definition": manifest["ratio_definition"],
                  "independent_units": len(rows), "rows": reference_rows}
    (DATA / "reference-ratios.json").write_text(json.dumps(references, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"subjects": len(rows), "images": sum(len(row["photos"]) for row in rows),
                      "scan_references": len(reference_rows),
                      "mean_scan_ratio": float(np.mean([row["ratio"] for row in reference_rows])),
                      "mean_provided_2d_ratio": float(np.mean([row["provided_2d_ratio"] for row in reference_rows])),
                      "manifest": str(DATA / "input-manifest.json")}, indent=2))


if __name__ == "__main__":
    main()

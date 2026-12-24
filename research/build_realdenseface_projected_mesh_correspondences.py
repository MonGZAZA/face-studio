"""Estimate image-only PnP poses and project each Face Studio vertex into five views.

The scan is not used to position the input mesh: PnP uses only its 3D Face
Studio mesh, detected 2D MediaPipe landmarks, and released camera intrinsics.
Scan targets are deliberately not read by this preprocessing script.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image

DATA = Path("research-data")
FACE_MODEL = Path("public/models/face_landmarker.task")
OUTPUT = DATA / "skullptor-normal-estimator" / "projected-mesh-view-correspondences.npz"
REPORT = OUTPUT.with_suffix(".json")
IMAGE_SIZE = 512
VIEWS = 5


def load_rows() -> list[dict]:
    target_data = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text(encoding="utf-8"))["datasets"]
    fs_validation = json.loads((DATA / "realdenseface-face-studio-meshes.json").read_text(encoding="utf-8"))
    val_positions = {int(r["subject"]): r["positionsCm"] for r in fs_validation["rows"]}
    rows = []
    for split, prefix, ref_file in (
        ("train", "atrain", "realdenseface-av256-train/reference-ratios.json"),
        ("validation", "zvalidation", "realdenseface-av256-validation/reference-ratios.json"),
    ):
        refs = json.loads((DATA / ref_file).read_text(encoding="utf-8"))["subjects"]
        for row in target_data[split]["rows"]:
            subject = int(row["subject"])
            if split == "train":
                positions = row["positionsCm"]
            else:
                if subject not in val_positions:
                    raise ValueError(f"Missing held-out Face Studio mesh for validation subject {subject}")
                positions = val_positions[subject]
            rows.append({"split": split, "prefix": prefix, "subject": subject,
                         "positionsCm": positions, "reference": refs[str(subject)]})
    return rows


def crop_intrinsics(camera: dict) -> np.ndarray:
    width, height = int(camera["width"]), int(camera["height"])
    crop = min(width, height)
    left, top = (width - crop) // 2, (height - crop) // 2
    scale = IMAGE_SIZE / crop
    k = np.asarray(camera["K"], dtype=np.float64).copy()
    k[0, 0] *= scale
    k[1, 1] *= scale
    k[0, 2] = (k[0, 2] - left) * scale
    k[1, 2] = (k[1, 2] - top) * scale
    return k


def main() -> None:
    rows = load_rows()
    camera_db = json.loads((DATA / "RealDenseFace-Ava256" / "metadata" / "cameras.json").read_text(encoding="utf-8"))
    points = np.full((len(rows), VIEWS, 468, 2), np.nan, dtype=np.float32)
    visible = np.zeros((len(rows), VIEWS, 468), dtype=np.uint8)
    stats = np.full((len(rows), VIEWS, 4), np.nan, dtype=np.float32)  # rms, p90, inliers, positive-z fraction
    camera_centres = np.full((len(rows), VIEWS, 3), np.nan, dtype=np.float32)
    pnp_rotations_camera = np.full((len(rows), VIEWS, 3, 3), np.nan, dtype=np.float32)
    subject_ids = np.empty(len(rows), dtype=np.int32)
    split_code = np.empty(len(rows), dtype=np.uint8)
    failures = []
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL.resolve())),
        num_faces=1, output_face_blendshapes=False, output_facial_transformation_matrixes=False,
    )
    with vision.FaceLandmarker.create_from_options(options) as detector:
        for row_index, row in enumerate(rows):
            subject_ids[row_index] = row["subject"]
            split_code[row_index] = 0 if row["split"] == "train" else 1
            object_points = np.asarray(row["positionsCm"], dtype=np.float64).reshape(-1, 3)
            if object_points.shape != (468, 3):
                raise ValueError(f"Unexpected mesh shape for {row['split']} subject {row['subject']}: {object_points.shape}")
            refs = row["reference"]
            camera_ids = (refs["camera_ids"] if "camera_ids" in refs else
                          [view["camera_id"] for view in refs["camera_views"]])
            if len(camera_ids) != VIEWS:
                raise ValueError(f"Expected five calibrated cameras for subject {row['subject']}")
            camera_subject = camera_db[refs["source_subject"]]
            neutral = DATA / "skullptor-realdenseface" / f"{row['prefix']}-{row['subject']}" / "neutral"
            for view_index, camera_id in enumerate(camera_ids):
                image_path = neutral / "textured" / f"{view_index:02d}.png"
                mask_path = neutral / "masks" / f"{view_index:02d}.png"
                image = mp.Image.create_from_file(str(image_path))
                if image.width != IMAGE_SIZE or image.height != IMAGE_SIZE:
                    raise ValueError(f"Expected {IMAGE_SIZE}x{IMAGE_SIZE} face crop: {image_path}")
                result = detector.detect(image)
                if not result.face_landmarks:
                    failures.append({"split": row["split"], "subject": row["subject"],
                                     "view": view_index, "reason": "no_face_landmarks"})
                    continue
                image_points = np.asarray([[p.x * image.width, p.y * image.height]
                                           for p in result.face_landmarks[0][:468]], dtype=np.float64)
                camera = camera_subject[str(camera_id)]
                k = crop_intrinsics(camera)
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    object_points, image_points, k, np.zeros(5), flags=cv2.SOLVEPNP_EPNP,
                    reprojectionError=8.0, iterationsCount=500, confidence=0.999,
                )
                if not ok or inliers is None or len(inliers) < 100:
                    failures.append({"split": row["split"], "subject": row["subject"],
                                     "view": view_index, "reason": "insufficient_pnp_inliers",
                                     "inliers": 0 if inliers is None else int(len(inliers))})
                    continue
                inlier_ids = inliers[:, 0]
                cv2.solvePnPRefineLM(object_points[inlier_ids], image_points[inlier_ids], k,
                                     np.zeros(5), rvec, tvec)
                projected, _ = cv2.projectPoints(object_points, rvec, tvec, k, np.zeros(5))
                projected = projected[:, 0]
                errors = np.linalg.norm(projected - image_points, axis=1)
                pnp_rotation = cv2.Rodrigues(rvec)[0]
                camera_points = pnp_rotation @ object_points.T + tvec
                pnp_rotations_camera[row_index, view_index] = pnp_rotation.astype(np.float32)
                camera_centres[row_index, view_index] = (-pnp_rotation.T @ tvec).reshape(3).astype(np.float32)
                points[row_index, view_index] = projected.astype(np.float32)
                mask = np.asarray(Image.open(mask_path).convert("L"))
                px = np.rint(projected[:, 0]).astype(np.int32)
                py = np.rint(projected[:, 1]).astype(np.int32)
                inside = (px >= 0) & (px < image.width) & (py >= 0) & (py < image.height)
                visible[row_index, view_index, inside] = (mask[py[inside], px[inside]] >= 128).astype(np.uint8)
                stats[row_index, view_index] = (np.sqrt(np.mean(errors[inlier_ids] ** 2)),
                                                np.quantile(errors[inlier_ids], 0.9), len(inliers),
                                                np.mean(camera_points[2] > 0))
            if (row_index + 1) % 25 == 0 or row_index + 1 == len(rows):
                print(f"processed {row_index + 1}/{len(rows)} subject bundles", flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    valid_views = np.isfinite(stats[:, :, 0])
    np.savez_compressed(OUTPUT, subject_ids=subject_ids, split_code=split_code,
                        valid_view=valid_views.astype(np.uint8),
                        projected_xy_512=points, mask_visible=visible, pnp_stats=stats,
                        camera_centres_cm=camera_centres,
                        pnp_rotation_camera=pnp_rotations_camera)
    report = {
        "protocol": "per-view solvePnPRansac from the Face Studio 468-point mesh and MediaPipe 468 image landmarks, using only calibrated camera intrinsics; validation scan points are not read",
        "trainingSubjects": int(np.sum(split_code == 0)), "validationSubjects": int(np.sum(split_code == 1)),
        "viewCount": VIEWS, "featureLocations": "512x512 crop pixels; later feature sampling must use identical normalized image coordinates",
        "validViewCount": int(valid_views.sum()), "requestedViewCount": int(valid_views.size),
        "pnpRotation": "row pnp_rotation_camera maps Face Studio object-column coordinates to camera coordinates; scan geometry is not used to estimate it",
        "subjectsWithNoUsableViews": int(np.sum(~valid_views.any(axis=1))),
        "subjectsWithAtLeastThreeUsableViews": int(np.sum(valid_views.sum(axis=1) >= 3)),
        "failures": failures,
        "pnpReprojectionRmsPx": {"mean": float(np.nanmean(stats[:, :, 0])),
                                 "median": float(np.nanmedian(stats[:, :, 0])),
                                 "p90": float(np.nanquantile(stats[:, :, 0], .9))},
        "inliers": {"minimum": int(np.nanmin(stats[:, :, 2])), "mean": float(np.nanmean(stats[:, :, 2]))},
        "meanMaskSupportFraction": float(visible.mean()),
        "outputNpz": str(OUTPUT),
        "warning": "PnP reprojection and mask support validate feature-sampling setup only; they are not 3D reconstruction accuracy metrics.",
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Evaluate cached Pixel3DMM normals against scan-rendered camera-space normals.

One orthogonal channel-frame map is fit on deterministic training identities.
The held-out comparison uses the existing 11-subject, five-view scan-backed
validation cohort; no validation labels participate in the mapping.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from score_realdenseface_shape_correction_surface import similarity_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SEED = 20261223


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def target_view(split: str, subject: int, view: int,
                pnp_rotation_camera: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    prefix = "atrain" if split == "train" else "zvalidation"
    directory = DATA / "skullptor-realdenseface" / f"{prefix}-{subject}" / "neutral"
    encoded = np.asarray(Image.open(directory / "normals" / f"{view:02d}.png").convert("RGB"), dtype=np.float32) / 255.0
    mask = np.any(encoded > 0, axis=2)
    world = encoded * 2.0 - 1.0
    camera = np.load(directory / "camera_params.npy", allow_pickle=True).item()["mvs"][view]
    world_to_camera = np.asarray(camera, dtype=np.float64)[:3, :3]
    # Area averaging to match the cached 128x128 prediction resolution.
    h, w = mask.shape
    if (h, w) != (512, 512):
        raise ValueError(f"Unexpected scan-normal target size {(h, w)}")
    q = world.reshape(128, 4, 128, 4, 3).mean(axis=(1, 3))
    valid_fraction = mask.reshape(128, 4, 128, 4).mean(axis=(1, 3))
    # Move scan normals world -> camera -> Face Studio object coordinates. The
    # per-view PnP rotation is estimated from RGB landmarks and Face Studio's
    # input mesh; scan geometry is not used to estimate pose.
    q = unit(q @ world_to_camera.T @ pnp_rotation_camera)
    valid = valid_fraction >= 0.5
    return q.astype(np.float32), valid


def target_view_anchor_aligned(split: str, subject: int, view: int,
                               face_to_scan_rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    prefix = "atrain" if split == "train" else "zvalidation"
    directory = DATA / "skullptor-realdenseface" / f"{prefix}-{subject}" / "neutral"
    encoded = np.asarray(Image.open(directory / "normals" / f"{view:02d}.png").convert("RGB"), dtype=np.float32) / 255.0
    mask = np.any(encoded > 0, axis=2)
    world = encoded * 2.0 - 1.0
    q = world.reshape(128, 4, 128, 4, 3).mean(axis=(1, 3))
    valid_fraction = mask.reshape(128, 4, 128, 4).mean(axis=(1, 3))
    q = unit(q @ face_to_scan_rotation.T)
    return q.astype(np.float32), valid_fraction >= 0.5


def face_to_scan_alignments() -> dict[tuple[str, int], np.ndarray]:
    target_data = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text(encoding="utf-8"))["datasets"]
    val_fs = json.loads((DATA / "realdenseface-face-studio-meshes.json").read_text(encoding="utf-8"))
    val_positions = {int(row["subject"]): np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10
                     for row in val_fs["rows"]}
    alignments = {}
    anchors = np.asarray([129, 358, 133, 362], dtype=np.int64)
    for split in ("train", "validation"):
        for row in target_data[split]["rows"]:
            sid = int(row["subject"])
            source = (np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10
                      if split == "train" else val_positions[sid])
            rotation, _, _ = similarity_transform(source[anchors], np.asarray(row["referencePointsWorld"], dtype=np.float64))
            alignments[(split, sid)] = rotation
    return alignments


def fit_frame(predictions: list[np.ndarray], targets: list[np.ndarray], masks: list[np.ndarray]) -> np.ndarray:
    p_rows, q_rows = [], []
    rng = np.random.default_rng(SEED)
    for p, q, mask in zip(predictions, targets, masks, strict=True):
        ids = np.flatnonzero(mask)
        if len(ids) > 4096:
            ids = rng.choice(ids, 4096, replace=False)
        p_rows.append(p.reshape(-1, 3)[ids].astype(np.float64))
        q_rows.append(q.reshape(-1, 3)[ids].astype(np.float64))
    p_all, q_all = np.concatenate(p_rows), np.concatenate(q_rows)
    u, _, vt = np.linalg.svd(p_all.T @ q_all)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    return rot


def main() -> None:
    cache_path = DATA / "pixel3dmm-realdenseface-normals-128.npz"
    cache = np.load(cache_path, allow_pickle=False)
    pred = cache["normals"].astype(np.float32)
    indices = {(str(split), int(subject), int(view)): i
               for i, (split, subject, view) in enumerate(zip(cache["split"], cache["subject"], cache["view"], strict=True))}
    corr = np.load(DATA / "skullptor-normal-estimator/projected-mesh-view-correspondences.npz", allow_pickle=False)
    corr_index = {(int(code), int(subject)): i for i, (code, subject) in
                  enumerate(zip(corr["split_code"], corr["subject_ids"], strict=True))}
    face_to_scan = face_to_scan_alignments()
    train_subjects = sorted({key[1] for key in indices if key[0] == "train"})
    val_subjects = sorted({key[1] for key in indices if key[0] == "validation"})
    if len(train_subjects) != 232 or len(val_subjects) != 11:
        raise ValueError(f"Unexpected cached split: {len(train_subjects)} train, {len(val_subjects)} validation")
    rng = np.random.default_rng(SEED)
    calibration_subjects = sorted(int(x) for x in rng.choice(train_subjects, 16, replace=False))

    fit_p, fit_q, fit_masks = [], [], []
    fit_q_camera = []
    fit_p_anchor, fit_q_anchor, fit_masks_anchor = [], [], []
    for sid in calibration_subjects:
        for view in range(5):
            ci = corr_index[(0, sid)]
            p = pred[indices[("train", sid, view)]]
            q_anchor, mask_anchor = target_view_anchor_aligned("train", sid, view, face_to_scan[("train", sid)])
            fit_p_anchor.append(p); fit_q_anchor.append(q_anchor); fit_masks_anchor.append(mask_anchor)
            if not bool(corr["valid_view"][ci, view]):
                continue
            q, mask = target_view("train", sid, view, corr["pnp_rotation_camera"][ci, view])
            raw = Image.open(DATA / "skullptor-realdenseface" / f"atrain-{sid}" / "neutral" / "normals" / f"{view:02d}.png").convert("RGB")
            encoded = np.asarray(raw, dtype=np.float32) / 255.0
            world = encoded * 2.0 - 1.0
            world_to_camera = np.asarray(np.load(DATA / "skullptor-realdenseface" / f"atrain-{sid}" / "neutral" / "camera_params.npy", allow_pickle=True).item()["mvs"][view], dtype=np.float64)[:3, :3]
            q_camera = world.reshape(128, 4, 128, 4, 3).mean(axis=(1, 3))
            q_camera = unit(q_camera @ world_to_camera.T)
            fit_p.append(p); fit_q.append(q); fit_masks.append(mask)
            fit_q_camera.append(q_camera)
    frame = fit_frame(fit_p, fit_q, fit_masks)
    naive_frame = fit_frame(fit_p, fit_q_camera, fit_masks)
    anchor_frame = fit_frame(fit_p_anchor, fit_q_anchor, fit_masks_anchor)

    per_subject = []
    per_view = []
    pnp_alignment_deltas = []
    for sid in val_subjects:
        view_means = []
        naive_view_means = []
        anchor_view_means = []
        view_p90 = []
        for view in range(5):
            ci = corr_index[(1, sid)]
            q_anchor, mask_anchor = target_view_anchor_aligned(
                "validation", sid, view, face_to_scan[("validation", sid)])
            p_anchor = pred[indices[("validation", sid, view)]] @ anchor_frame
            anchor_angles = np.degrees(np.arccos(
                np.clip(np.sum(p_anchor * q_anchor, axis=-1), -1, 1)[mask_anchor]))
            anchor_view_means.append(float(anchor_angles.mean()))
            if not bool(corr["valid_view"][ci, view]):
                continue
            camera_matrix = np.load(DATA / "skullptor-realdenseface" / f"zvalidation-{sid}" / "neutral" / "camera_params.npy", allow_pickle=True).item()["mvs"][view]
            expected_pnp = np.asarray(camera_matrix, dtype=np.float64)[:3, :3] @ face_to_scan[("validation", sid)].T
            observed_pnp = np.asarray(corr["pnp_rotation_camera"][ci, view], dtype=np.float64)
            rotation_delta = observed_pnp @ expected_pnp.T
            pnp_alignment_deltas.append((sid, view, float(np.degrees(np.arccos(
                np.clip((np.trace(rotation_delta) - 1) / 2, -1, 1))))))
            p = pred[indices[("validation", sid, view)]] @ frame
            q, mask = target_view("validation", sid, view, corr["pnp_rotation_camera"][ci, view])
            angles = np.degrees(np.arccos(np.clip(np.sum(p * q, axis=-1), -1, 1)[mask]))
            raw = Image.open(DATA / "skullptor-realdenseface" / f"zvalidation-{sid}" / "neutral" / "normals" / f"{view:02d}.png").convert("RGB")
            encoded = np.asarray(raw, dtype=np.float32) / 255.0
            world = encoded * 2.0 - 1.0
            world_to_camera = np.asarray(np.load(DATA / "skullptor-realdenseface" / f"zvalidation-{sid}" / "neutral" / "camera_params.npy", allow_pickle=True).item()["mvs"][view], dtype=np.float64)[:3, :3]
            q_camera = unit(world.reshape(128, 4, 128, 4, 3).mean(axis=(1, 3)) @ world_to_camera.T)
            p_naive = pred[indices[("validation", sid, view)]] @ naive_frame
            naive_angles = np.degrees(np.arccos(np.clip(np.sum(p_naive * q_camera, axis=-1), -1, 1)[mask]))
            view_means.append(float(angles.mean()))
            naive_view_means.append(float(naive_angles.mean()))
            view_p90.append(float(np.quantile(angles, 0.90)))
            per_view.append({"subject": sid, "view": view, "meanDegrees": float(angles.mean()),
                             "medianDegrees": float(np.median(angles)), "p90Degrees": float(np.quantile(angles, .90)),
                             "validPixels": int(len(angles))})
        per_subject.append({"subject": sid, "anchorAlignedValidViews": len(anchor_view_means),
                            "pnpValidViews": len(view_means), "pnpPoseViewMeanDegrees": view_means,
                            "anchorAlignedViewMeanDegrees": anchor_view_means,
                            "anchorAlignedMeanDegrees": float(np.mean(anchor_view_means)),
                            "naiveNoPoseViewMeanDegrees": naive_view_means,
                            "naiveNoPoseMeanDegrees": float(np.mean(naive_view_means)),
                            "subjectMeanDegrees": float(np.mean(anchor_view_means)),
                            "viewP90Degrees": view_p90})
    values = np.asarray([r["subjectMeanDegrees"] for r in per_subject])
    naive_values = np.asarray([r["naiveNoPoseMeanDegrees"] for r in per_subject])
    pnp_values = np.asarray([np.mean(r["pnpPoseViewMeanDegrees"]) for r in per_subject])
    pose_delta = pnp_values - naive_values
    anchor_delta = values - pnp_values
    pnp_rotation_errors = np.asarray([row[2] for row in pnp_alignment_deltas])
    pnp_rotation_subjects = sorted({row[0] for row in pnp_alignment_deltas})
    pnp_rotation_subject_macro = np.asarray([
        np.mean([row[2] for row in pnp_alignment_deltas if row[0] == sid])
        for sid in pnp_rotation_subjects
    ])
    boot_rng = np.random.default_rng(SEED + 1)
    boot = values[boot_rng.integers(0, len(values), (50_000, len(values)))].mean(axis=1)
    boot_pose_delta = pose_delta[boot_rng.integers(0, len(pose_delta), (50_000, len(pose_delta)))].mean(axis=1)
    boot_anchor_delta = anchor_delta[boot_rng.integers(0, len(anchor_delta), (50_000, len(anchor_delta)))].mean(axis=1)
    result = {
        "method": "official Pixel3DMM released normal checkpoint, frame-mapped on train subjects",
        "checkpointSha256": "e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da",
        "predictionResolution": [128, 128],
        "target": "primary: registered scan normals rotated into the Face Studio object frame by the per-subject four-anchor scan alignment; PnP-frame sensitivity also reported; RGB-encoded targets area-downsampled and renormalized",
        "frameMapping": "primary metric: each registered scan is globally aligned to the Face Studio input mesh using the four fixed eye anchors; target normals are rotated into that object frame; one orthogonal Pixel3DMM-to-FaceStudio channel rotation is fit on 16 deterministic train identities; validation untouched",
        "trainCalibrationSubjects": calibration_subjects,
        "validationSubjects": len(val_subjects),
        "viewsRequestedPerSubject": 5,
        "validValidationViews": int(sum(r["anchorAlignedValidViews"] for r in per_subject)),
        "validValidationPnpViews": int(sum(r["pnpValidViews"] for r in per_subject)),
        "subjectMacroMeanDegrees": float(values.mean()),
        "subjectBootstrapCi95Degrees": [float(x) for x in np.quantile(boot, [.025, .975])],
        "naiveNoPoseMacroMeanDegrees": float(naive_values.mean()),
        "pnpPoseSubjectMacroMeanDegrees": float(pnp_values.mean()),
        "poseCorrectionMinusNaiveDegrees": {
            "mean": float(pose_delta.mean()),
            "subjectBootstrapCi95": [float(x) for x in np.quantile(boot_pose_delta, [.025, .975])],
            "subjectsImproved": int((pose_delta < 0).sum()),
            "subjectsWorse": int((pose_delta > 0).sum()),
        },
        "anchorAlignedMinusPnpPoseDegrees": {
            "mean": float(anchor_delta.mean()),
            "subjectBootstrapCi95": [float(x) for x in np.quantile(boot_anchor_delta, [.025, .975])],
            "subjectsImproved": int((anchor_delta < 0).sum()),
            "subjectsWorse": int((anchor_delta > 0).sum()),
        },
        "pnpRotationVsAnchorAlignment": {
            "validViews": int(len(pnp_rotation_errors)),
            "meanDegrees": float(pnp_rotation_errors.mean()),
            "medianDegrees": float(np.median(pnp_rotation_errors)),
            "p90Degrees": float(np.quantile(pnp_rotation_errors, .90)),
            "subjectMacroMeanDegrees": float(pnp_rotation_subject_macro.mean()),
        },
        "subjectMedianDegrees": float(np.median(values)),
        "subjectP90Degrees": float(np.quantile(values, .90)),
        "channelRotationRowVector": anchor_frame.tolist(),
        "pnpSensitivityChannelRotationRowVector": frame.tolist(),
        "naiveNoPoseChannelRotationRowVector": naive_frame.tolist(),
        "perSubject": per_subject,
        "perView": per_view,
        "validPnpViews": int(corr["valid_view"].sum()),
        "limitations": [
            "Normal prediction only; this is not a mesh-reconstruction score.",
            "The fitted global channel-frame map is learned on RealDenseFace training identities and is not part of the released Pixel3DMM method.",
            "RealDenseFace is a calibrated studio cohort; this result does not establish casual-phone transfer.",
            "The current 11 validation subjects were previously used in model development and are not a locked final test.",
        ],
    }
    output = DATA / "pixel3dmm-realdenseface-normal-eval.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"perView", "perSubject"}}, indent=2), flush=True)


if __name__ == "__main__":
    main()

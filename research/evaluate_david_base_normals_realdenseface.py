"""Evaluate the public DAViD Base normal estimator on registered face scans.

Input preparation and tensor convention follow Microsoft's MIT-licensed DAViD
runtime: BGR float32 in [0,1], 512 square, replicated-border aspect padding.
The DAViD ONNX weight itself is intentionally external and ignored by git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
PREPARED = DATA / "skullptor-realdenseface"
MODEL_DEFAULT = ROOT / "work/skullptor/.data/david_models/normal-model-vitb16_384.onnx"
OUT_JSON = DATA / "david-base-realdenseface-normal-eval.json"
OUT_NPZ = DATA / "david-base-realdenseface-validation-normals.npz"
SEED = 20261223


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    h, w = image.shape[:2]
    if h < w:
        a, b = (w - h) // 2, w - h - (w - h) // 2
        image = cv2.copyMakeBorder(image, a, b, 0, 0, cv2.BORDER_REPLICATE)
    elif w < h:
        a, b = (h - w) // 2, h - w - (h - w) // 2
        image = cv2.copyMakeBorder(image, 0, 0, a, b, cv2.BORDER_REPLICATE)
    if image.shape[:2] != (512, 512):
        image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
    return np.transpose(image.astype(np.float32) / 255.0, (2, 0, 1))[None]


def load_record(record: dict, session: ort.InferenceSession, input_name: str,
                cache_predictions: bool = False) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], dict]:
    name = record["subject"]
    subject_dir = PREPARED / f"{'atrain' if record['split'] == 'train' else 'zvalidation'}-{name}" / "neutral"
    cameras = np.load(subject_dir / "camera_params.npy", allow_pickle=True).item()["mvs"]
    predicted, truth_camera, masks = [], [], []
    per_view = []
    for view in range(5):
        image_path = subject_dir / "textured" / f"{view:02d}.png"
        target_path = subject_dir / "normals" / f"{view:02d}.png"
        target = np.asarray(Image.open(target_path).convert("RGB"), dtype=np.float32) / 255.0
        target_world = target * 2.0 - 1.0
        mask = np.any(target > 0.0, axis=2)
        r_world_to_camera = np.asarray(cameras[view], dtype=np.float64)[:3, :3]
        target_cam = unit(target_world @ r_world_to_camera.T)
        inp = prepare_bgr(image_path)
        start = time.perf_counter()
        output = session.run(None, {input_name: inp})[0]
        inference_seconds = time.perf_counter() - start
        if output.ndim != 4 or output.shape[0] != 1 or output.shape[1] != 3:
            raise ValueError(f"Unexpected DAViD output shape {output.shape}")
        pred = unit(np.transpose(output[0], (1, 2, 0)).astype(np.float32))
        if pred.shape[:2] != target.shape[:2]:
            raise ValueError(f"Output/target resolution mismatch: {pred.shape} / {target.shape}")
        predicted.append(pred)
        truth_camera.append(target_cam)
        masks.append(mask)
        per_view.append({"view": view, "pixels": int(mask.sum()), "image": str(image_path.relative_to(ROOT)),
                         "normalTarget": str(target_path.relative_to(ROOT)),
                         "inferenceSeconds": float(inference_seconds)})
    return predicted, truth_camera, masks, {"subject": int(name), "perView": per_view}


def row_rotation_fit(predictions: list[np.ndarray], targets: list[np.ndarray], masks: list[np.ndarray]) -> np.ndarray:
    """Fit one global orthogonal channel-frame map on training subjects only."""
    pp, qq = [], []
    for p, q, mask in zip(predictions, targets, masks, strict=True):
        points = np.flatnonzero(mask)
        if len(points) > 2048:
            points = np.random.default_rng(SEED + len(pp)).choice(points, 2048, replace=False)
        pp.append(p.reshape(-1, 3)[points])
        qq.append(q.reshape(-1, 3)[points])
    p_all, q_all = np.concatenate(pp), np.concatenate(qq)
    u, _, vt = np.linalg.svd(p_all.T @ q_all)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    return rot


def fit_affine(records: list[dict], rotation: np.ndarray, ridge: float) -> np.ndarray:
    """Fit a tiny regularized residual map to scan normals from training people."""
    gram = np.zeros((4, 4), dtype=np.float64)
    cross = np.zeros((4, 3), dtype=np.float64)
    count = 0
    rng = np.random.default_rng(SEED + 41)
    for record in records:
        for raw, target, mask in zip(record["predicted"], record["targets"], record["masks"], strict=True):
            ids = np.flatnonzero(mask)
            if len(ids) > 12_000:
                ids = rng.choice(ids, 12_000, replace=False)
            p = unit(raw.reshape(-1, 3)[ids] @ rotation)
            q = target.reshape(-1, 3)[ids]
            x = np.column_stack((p, np.ones(len(p))))
            gram += x.T @ x
            cross += x.T @ (q - p)
            count += len(p)
    gram /= max(count, 1)
    cross /= max(count, 1)
    penalty = np.diag([ridge, ridge, ridge, ridge])
    return np.linalg.solve(gram + penalty, cross)


def score_record(record: dict, rotation: np.ndarray, residual_map: np.ndarray | None = None) -> float:
    view_means = []
    for raw, target, mask in zip(record["predicted"], record["targets"], record["masks"], strict=True):
        p = unit(raw @ rotation)
        if residual_map is not None:
            p = unit(p + np.concatenate((p, np.ones((*p.shape[:2], 1))), axis=-1) @ residual_map)
        angle = np.degrees(np.arccos(np.sum(p * target, axis=-1).clip(-1, 1)[mask]))
        view_means.append(float(angle.mean()))
    return float(np.mean(view_means))


def stats(angles: np.ndarray) -> dict:
    return {"meanDegrees": float(np.mean(angles)), "medianDegrees": float(np.median(angles)),
            "p90Degrees": float(np.quantile(angles, .90)),
            "within11_25Percent": float(np.mean(angles <= 11.25) * 100),
            "within22_5Percent": float(np.mean(angles <= 22.5) * 100),
            "within30Percent": float(np.mean(angles <= 30.0) * 100), "pixels": int(len(angles))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL_DEFAULT)
    parser.add_argument("--orientation-subjects", type=int, default=16)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output-json", type=Path, default=OUT_JSON)
    parser.add_argument("--output-npz", type=Path, default=OUT_NPZ)
    args = parser.parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(f"Download the official DAViD Base normal ONNX model first: {args.model}")
    manifest = json.loads((PREPARED / "manifest.json").read_text(encoding="utf-8"))
    train_rows = next(s["rows"] for s in manifest["summaries"] if s["split"] == "train")
    val_rows = next(s["rows"] for s in manifest["summaries"] if s["split"] == "validation")
    if len(train_rows) != 243 or len(val_rows) != 13:
        raise ValueError(f"Unexpected split sizes: train={len(train_rows)}, validation={len(val_rows)}")
    train_ids = np.asarray([int(r["subject"]) for r in train_rows])
    rng = np.random.default_rng(SEED)
    calibration_ids = sorted(int(x) for x in rng.choice(train_ids, args.orientation_subjects, replace=False))
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"],
                                   sess_options=session_options)
    input_info = session.get_inputs()[0]
    input_name = input_info.name
    train_by_id = {int(r["subject"]): r for r in train_rows}
    train_p, train_q, train_m, train_records = [], [], [], []
    for sid in calibration_ids:
        p, q, m, _ = load_record({**train_by_id[sid], "split": "train"}, session, input_name)
        train_p.extend(p); train_q.extend(q); train_m.extend(m)
        train_records.append({"subject": sid, "predicted": p, "targets": q, "masks": m})
        print(f"orientation calibration {sid}/{calibration_ids[-1]}", flush=True)
    channel_rotation = row_rotation_fit(train_p, train_q, train_m)
    print("frozen channel-frame map:", channel_rotation.tolist(), flush=True)

    cv_ridges = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    fold_scores = {ridge: [] for ridge in cv_ridges}
    fold_baselines = []
    for fold in range(4):
        fit_records = [r for r in train_records if r["subject"] % 4 != fold]
        hold_records = [r for r in train_records if r["subject"] % 4 == fold]
        cv_rotation = row_rotation_fit([p for r in fit_records for p in r["predicted"]],
                                       [q for r in fit_records for q in r["targets"]],
                                       [m for r in fit_records for m in r["masks"]])
        fold_baselines.extend(score_record(r, cv_rotation) for r in hold_records)
        for ridge in cv_ridges:
            residual_map = fit_affine(fit_records, cv_rotation, ridge)
            fold_scores[ridge].extend(score_record(r, cv_rotation, residual_map) for r in hold_records)
    ridge_summary = {str(ridge): float(np.mean(fold_scores[ridge])) for ridge in cv_ridges}
    selected_ridge = min(cv_ridges, key=lambda ridge: ridge_summary[str(ridge)])
    oof_base_mean = float(np.mean(fold_baselines))
    oof_adapt_mean = ridge_summary[str(selected_ridge)]
    residual_map = fit_affine(train_records, channel_rotation, selected_ridge)
    print(f"training-only affine residual CV: {oof_base_mean:.3f} -> {oof_adapt_mean:.3f} degrees; ridge={selected_ridge}", flush=True)

    subject_scores, view_scores, normals = [], [], {}
    for row in val_rows:
        p, q, masks, info = load_record({**row, "split": "validation"}, session, input_name)
        raw_views, fixed_views, affine_views = [], [], []
        for view, (pred, target, mask) in enumerate(zip(p, q, masks, strict=True)):
            fixed = unit(pred @ channel_rotation)
            affine = unit(fixed + np.concatenate((fixed, np.ones((*fixed.shape[:2], 1))), axis=-1) @ residual_map)
            for label, transformed, container in (
                ("unmapped", pred, raw_views),
                ("trainFrameMapped", fixed, fixed_views),
                ("frameAndAffineCalibrated", affine, affine_views),
            ):
                dot = np.sum(transformed * target, axis=-1).clip(-1, 1)
                angles = np.degrees(np.arccos(dot[mask]))
                view_scores.append({"subject": info["subject"], "view": view, "mapping": label, **stats(angles)})
                container.append(angles)
            normals[f"s{info['subject']:03d}_v{view}_raw"] = pred.astype(np.float16)
            normals[f"s{info['subject']:03d}_v{view}_frame"] = fixed.astype(np.float16)
            normals[f"s{info['subject']:03d}_v{view}_affine"] = affine.astype(np.float16)
        subject_scores.append({"subject": info["subject"],
                               "unmappedPerViewMeanDegrees": [float(a.mean()) for a in raw_views],
                               "trainFrameMappedPerViewMeanDegrees": [float(a.mean()) for a in fixed_views],
                               "frameAndAffineCalibratedPerViewMeanDegrees": [float(a.mean()) for a in affine_views],
                               "unmappedMeanDegrees": float(np.mean([a.mean() for a in raw_views])),
                               "trainFrameMappedMeanDegrees": float(np.mean([a.mean() for a in fixed_views])),
                               "frameAndAffineCalibratedMeanDegrees": float(np.mean([a.mean() for a in affine_views])),
                               "perView": info["perView"]})
        print(f"validation subject {info['subject']}/{int(val_rows[-1]['subject'])}", flush=True)
    person_values = np.asarray([r["trainFrameMappedMeanDegrees"] for r in subject_scores])
    person_raw_values = np.asarray([r["unmappedMeanDegrees"] for r in subject_scores])
    person_affine_values = np.asarray([r["frameAndAffineCalibratedMeanDegrees"] for r in subject_scores])
    boot_rng = np.random.default_rng(SEED + 1)
    boot = boot_rng.choice(person_values, size=(20_000, len(person_values)), replace=True).mean(axis=1)
    delta_affine = person_affine_values - person_values
    boot_delta = boot_rng.choice(delta_affine, size=(20_000, len(delta_affine)), replace=True).mean(axis=1)
    inference_times = np.asarray([v["inferenceSeconds"] for r in subject_scores for v in r["perView"]])
    result = {"model": "Microsoft DAViD Surface Normal Estimation Base vitb16_384 ONNX",
              "modelBytes": int(args.model.stat().st_size), "modelSha256": sha256(args.model),
              "officialInputConvention": "512x512 BGR float32 in [0,1], replicated-border aspect-preserving crop",
              "split": {"trainingSubjects": 243, "orientationCalibrationSubjects": calibration_ids,
                        "heldOutValidationSubjects": len(val_rows), "viewsPerSubject": 5},
              "frameMappingSource": "one orthogonal channel-frame map fit on 32 deterministic RealDenseFace training identities; validation untouched",
              "channelRotationRowVector": channel_rotation.tolist(),
              "trainingOnlyAffineResidualCalibration": {"selectedRidge": selected_ridge,
                                                        "ridgeGridOofMacroMeanDegrees": ridge_summary,
                                                        "frameOnlyOofMacroMeanDegrees": oof_base_mean,
                                                        "selectedAffineOofMacroMeanDegrees": oof_adapt_mean,
                                                        "residualMap": residual_map.tolist(),
                                                        "trainingSubjects": calibration_ids,
                                                        "selectionFolds": 4},
              "validationUnmappedSubjectMacroMeanDegrees": float(person_raw_values.mean()),
              "validationSubjectMacroMeanDegrees": float(person_values.mean()),
              "validationSubjectMacroMeanCi95": [float(x) for x in np.quantile(boot, [.025, .975])],
              "validationAffineCalibratedSubjectMacroMeanDegrees": float(person_affine_values.mean()),
              "validationAffineCalibratedSubjectMacroMeanCi95": [float(x) for x in np.quantile(
                  boot_rng.choice(person_affine_values, size=(20_000, len(person_affine_values)), replace=True).mean(axis=1),
                  [.025, .975])],
              "validationAffineMinusFrameMappedDegrees": {"mean": float(delta_affine.mean()),
                                                            "subjectBootstrapCi95": [float(x) for x in np.quantile(boot_delta, [.025, .975])],
                                                            "subjectsImproved": int((delta_affine < 0).sum()),
                                                            "subjectsWorse": int((delta_affine > 0).sum())},
              "cpuInferenceSecondsPerImage": {"mean": float(inference_times.mean()),
                                               "median": float(np.median(inference_times)),
                                               "total": float(inference_times.sum())},
              "validationPerViewScores": view_scores, "validationSubjects": subject_scores,
              "limitations": ["DAViD predicts each view independently; this is a normal-map baseline, not a mesh reconstruction result.",
                              "Scan-normal labels are rendered from the registered RealDenseFace scan and restricted by the prepared FaRL/scan mask.",
                              "The validation split is one calibrated studio capture domain; a later mesh optimizer must be evaluated separately."]}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.output_npz, **normals)
    print(json.dumps({"frameMappedMeanDegrees": result["validationSubjectMacroMeanDegrees"],
                      "frameMappedCi95": result["validationSubjectMacroMeanCi95"],
                      "affineCalibratedMeanDegrees": result["validationAffineCalibratedSubjectMacroMeanDegrees"],
                      "affineCalibratedCi95": result["validationAffineCalibratedSubjectMacroMeanCi95"],
                      "normalMaps": len(normals), "output": str(args.output_json)}, indent=2))


if __name__ == "__main__":
    main()

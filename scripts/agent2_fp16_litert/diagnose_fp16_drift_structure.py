"""Check whether FP16 GLR landmark drift is removable by a small output calibration."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

from parity_tflite_fp16 import FP16, FP32, MANIFEST, crop, make_interpreter, output


def max_euclidean(deltas: np.ndarray) -> float:
    return float(np.max(np.linalg.norm(deltas, axis=-1)))


def affine_fit_apply(pred16: np.ndarray, pred32: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    corrected = pred16[test].copy()
    for axis in range(2):
        x = pred16[train, :, axis].reshape(-1)
        y = pred32[train, :, axis].reshape(-1)
        design = np.column_stack((x, np.ones_like(x)))
        scale, shift = np.linalg.lstsq(design, y, rcond=None)[0]
        corrected[:, :, axis] = scale * pred16[test, :, axis] + shift
    return corrected


def main() -> None:
    rows = [row for row in json.loads(MANIFEST.read_text(encoding="utf-8"))["rows"] if row.get("detected")][:10]
    if len(rows) != 10:
        raise ValueError(f"expected ten detected records, got {len(rows)}")
    fp32, in32, out32 = make_interpreter(FP32)
    fp16, in16, out16 = make_interpreter(FP16)
    predictions32: list[np.ndarray] = []
    predictions16: list[np.ndarray] = []
    sample_meta: list[dict[str, int | str]] = []
    for row in rows:
        image, step, path = crop(row)
        xy32, _ = output(fp32, in32, out32, image)
        xy16, _ = output(fp16, in16, out16, image)
        predictions32.append(xy32 * step)
        predictions16.append(xy16 * step)
        sample_meta.append({"subject": int(row["subject"]), "view": int(row["view"]), "image": str(path.relative_to(MANIFEST.parents[1]))})
    p32 = np.stack(predictions32)
    p16 = np.stack(predictions16)
    delta = p16 - p32
    subjects = np.asarray([int(row["subject"]) for row in rows])

    global_shift = np.mean(delta, axis=(0, 1))
    global_shift_corrected = delta - global_shift[None, None, :]
    global_landmark_bias = np.mean(delta, axis=0)
    global_landmark_corrected = delta - global_landmark_bias[None, :, :]

    held_out: dict[str, dict[str, float]] = {}
    unique_subjects = np.unique(subjects)
    for train_subject in unique_subjects:
        train = subjects == train_subject
        test = ~train
        train_bias = np.mean(delta[train], axis=0)
        corrected_bias = delta[test] - train_bias[None, :, :]
        affine = affine_fit_apply(p16, p32, train, test)
        corrected_affine = affine - p32[test]
        held_out[str(train_subject)] = {
            "train_images": int(np.sum(train)),
            "test_images": int(np.sum(test)),
            "train_subject_landmark_bias_corrected_test_max_euclidean_px": max_euclidean(corrected_bias),
            "train_subject_affine_corrected_test_max_euclidean_px": max_euclidean(corrected_affine),
            "uncorrected_test_max_euclidean_px": max_euclidean(delta[test]),
        }

    result = {
        "comparison": "FP16-storage GLR outputs vs FP32 outputs; CPU XNNPACK; same ten hash-verified images",
        "fp32Sha256": __import__("hashlib").sha256(FP32.read_bytes()).hexdigest(),
        "fp16Sha256": __import__("hashlib").sha256(FP16.read_bytes()).hexdigest(),
        "imageCount": len(rows),
        "subjectIds": [int(x) for x in unique_subjects],
        "uncorrectedMaxEuclideanPx": max_euclidean(delta),
        "globalTranslationMeanPx": [float(x) for x in global_shift],
        "globalTranslationCorrectedMaxEuclideanPx": max_euclidean(global_shift_corrected),
        "allImagePerLandmarkMeanBiasCorrectedMaxEuclideanPx": max_euclidean(global_landmark_corrected),
        "heldOutSubjectChecks": held_out,
        "fitIsDiagnosticOnly": True,
        "samples": sample_meta,
    }
    path = Path(__file__).resolve().parents[2] / "artifacts/agent2_fp16_litert/fp16_drift_structure.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

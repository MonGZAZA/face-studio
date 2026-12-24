"""Score released MICA and Face Studio on the same RealDenseFace validation photos."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data" / "realdenseface-av256-validation"


def metrics(prediction: np.ndarray, reference: np.ndarray) -> dict:
    errors = np.abs(prediction / reference - 1) * 100
    return {
        "subjects": int(len(errors)),
        "mape_percent": float(errors.mean()),
        "median_percent": float(np.median(errors)),
        "p90_percent": float(np.quantile(errors, .9)),
        "bias_percent": float(np.mean(100 * (prediction / reference - 1))),
    }


def paired_change_ci(candidate: np.ndarray, baseline: np.ndarray,
                     reference: np.ndarray) -> list[float]:
    delta = (np.abs(candidate / reference - 1) -
             np.abs(baseline / reference - 1)) * 100
    rng = np.random.default_rng(20261224)
    samples = delta[rng.integers(0, len(delta), (50000, len(delta)))].mean(axis=1)
    return [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]


def score_ast_replication() -> dict:
    baseline = json.loads((ROOT / "research-data" /
                           "ast-face-five-photo-ratio-baseline.json").read_text())["rows"]
    mica = json.loads((ROOT / "research-data" / "dense-benchmark" /
                       "mica-ast-ratio.json").read_text())["rows"]
    mica_by_subject = {str(row["subject"]): float(row["predicted"]) for row in mica}
    rows = [row for row in baseline if str(row["subject"]) in mica_by_subject]
    face_studio = np.asarray([row["predicted"]["ratio"] for row in rows])
    truth = np.asarray([row["reference"]["ratio"] for row in rows])
    mica_prediction = np.asarray([mica_by_subject[str(row["subject"])] for row in rows])
    geometric_blend = np.sqrt(face_studio * mica_prediction)
    fold_calibrated = np.empty(len(rows))
    for held in range(len(rows)):
        keep = np.arange(len(rows)) != held
        multiplier = np.exp(np.median(np.log(truth[keep] / face_studio[keep])))
        fold_calibrated[held] = multiplier * face_studio[held]
    transfer_multiplier = float(np.exp(np.median(np.log(truth / face_studio))))
    return {
        "subjects": len(rows),
        "face_studio": metrics(face_studio, truth),
        "mica": metrics(mica_prediction, truth),
        "geometric_blend": metrics(geometric_blend, truth),
        "leave_one_subject_out_scalar_calibration": metrics(fold_calibrated, truth),
        "ast_to_realdenseface_scalar_multiplier": transfer_multiplier,
        "geometric_blend_minus_face_studio_mape_ci95_pp": paired_change_ci(
            geometric_blend, face_studio, truth),
        "geometric_blend_minus_mica_mape_ci95_pp": paired_change_ci(
            geometric_blend, mica_prediction, truth),
    }


def main() -> None:
    references = json.loads((DATA / "reference-ratios.json").read_text())["subjects"]
    app = json.loads((DATA / "face-studio-production-app-native.json").read_text())
    published = json.loads((DATA / "../realdenseface-av256-validation-comparison.json").read_text())
    published_by_subject = {str(row["subject"]): row for row in published["rows"]}
    app_by_subject = {str(row["subject"]): row for row in app["rows"]}
    rows = []
    for subject, reference in references.items():
        result_path = DATA / f"mica-predictions-{subject}.json"
        if not result_path.exists():
            raise FileNotFoundError(result_path)
        points = np.asarray(json.loads(result_path.read_text())["landmarks_mm"], dtype=float)
        if points.shape != (4, 3):
            raise ValueError(f"{result_path}: expected four 3D anchors")
        mica_ratio = float(np.linalg.norm(points[0] - points[1]) /
                           np.linalg.norm(points[2] - points[3]))
        app_row = app_by_subject.get(str(subject), {})
        app_estimate = app_row.get("estimates", {}).get("Five views, scan settings", {})
        app_ratio = app_estimate.get("ratio")
        app_corrected_ratio = app_estimate.get("correctedRatio")
        uv_ratio = published_by_subject.get(str(subject), {}).get("uvfacefusion")
        rows.append({"subject": str(subject), "reference": float(reference["ratio"]),
                     "mica": mica_ratio, "uvfacefusion": uv_ratio,
                     "face_studio": float(app_ratio) if app_ratio is not None else None,
                     "face_studio_native_corrected":
                         float(app_corrected_ratio) if app_corrected_ratio is not None else None,
                     "arithmetic_face_studio_mica":
                         (float(app_ratio) + mica_ratio) / 2 if app_ratio is not None else None})
    common = [row for row in rows if row["face_studio"] is not None and
              row["uvfacefusion"] is not None]
    truth = np.asarray([row["reference"] for row in common])
    mica = np.asarray([row["mica"] for row in common])
    uvfacefusion = np.asarray([row["uvfacefusion"] for row in common])
    face_studio = np.asarray([row["face_studio"] for row in common])
    native_corrected = np.asarray([row["face_studio_native_corrected"] for row in common])
    arithmetic_blend = (face_studio + mica) / 2
    geometric_blend = np.sqrt(face_studio * mica)
    ast_multiplier = score_ast_replication()["ast_to_realdenseface_scalar_multiplier"]
    ast_calibrated_face_studio = face_studio * ast_multiplier
    result = {
        "dataset": "RealDenseFace-Ava256 disjoint validation split",
        "input_protocol": "Same five frozen photos; MICA uses official SCRFD crops and averages five neutral meshes",
        "ast_cross_dataset_replication": score_ast_replication(),
        "mica_subjects": len(rows),
        "face_studio_subjects": len(common),
        "matched_subjects": len(common),
        "mica_all_validation": metrics(np.asarray([row["mica"] for row in rows]),
                                        np.asarray([row["reference"] for row in rows])),
        "matched_face_studio": metrics(face_studio, truth),
        "matched_existing_face_studio_research_correction": metrics(native_corrected, truth),
        "matched_mica": metrics(mica, truth),
        "matched_uvfacefusion": metrics(uvfacefusion, truth),
        "matched_arithmetic_face_studio_mica_blend": metrics(arithmetic_blend, truth),
        "matched_geometric_face_studio_mica_blend": metrics(geometric_blend, truth),
        "ast_calibrated_face_studio": metrics(ast_calibrated_face_studio, truth),
        "ast_to_realdenseface_scalar_multiplier": ast_multiplier,
        "matched_paired_mape_difference_mica_minus_face_studio_pp": float(
            metrics(mica, truth)["mape_percent"] - metrics(face_studio, truth)["mape_percent"]),
        "matched_paired_subject_bootstrap_ci95_pp": paired_change_ci(mica, face_studio, truth),
        "arithmetic_blend_minus_face_studio_mape_ci95_pp": paired_change_ci(
            arithmetic_blend, face_studio, truth),
        "arithmetic_blend_minus_uvfacefusion_mape_ci95_pp": paired_change_ci(
            arithmetic_blend, uvfacefusion, truth),
        "geometric_blend_minus_face_studio_mape_ci95_pp": paired_change_ci(
            geometric_blend, face_studio, truth),
        "geometric_blend_minus_mica_mape_ci95_pp": paired_change_ci(
            geometric_blend, mica, truth),
        "geometric_blend_minus_uvfacefusion_mape_ci95_pp": paired_change_ci(
            geometric_blend, uvfacefusion, truth),
        "ast_calibration_minus_face_studio_mape_ci95_pp": paired_change_ci(
            ast_calibrated_face_studio, face_studio, truth),
        "ast_calibration_minus_uvfacefusion_mape_ci95_pp": paired_change_ci(
            ast_calibrated_face_studio, uvfacefusion, truth),
        "ast_calibration_minus_existing_correction_mape_ci95_pp": paired_change_ci(
            ast_calibrated_face_studio, native_corrected, truth),
        "rows": rows,
    }
    output = DATA / "mica-comparison.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()

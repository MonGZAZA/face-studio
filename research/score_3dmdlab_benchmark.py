"""Score two-view frontier model outputs against the iBUG 3dMD scan ratios.

The cohort has four people, each with two controlled 3dMD camera images and
two registered expression-specific scans. Model output is frozen per subject
from both images. Each subject therefore contributes two paired scan checks,
but statistical resampling is performed over the four people only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from score_dense_benchmark import measure, reference_anchors, vgg_reference


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
COHORT = DATA / "3dmdlab-real"
MODELS = ("uvfacefusion", "vggtface")


def load_anchors(model: str):
    assets = DATA / "UVFaceFusion" / "assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uv = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(template, faces, uv)
    if model == "uvfacefusion":
        return template, faces, uv_anchors
    return vgg_reference(DATA, uv_anchors)


def sample_ci(values: np.ndarray, seed: int = 2719) -> list[float]:
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, size=(20000, len(values)), replace=True).mean(axis=1)
    return [float(value) for value in np.quantile(boot, [0.025, 0.975])]


def main() -> None:
    manifest = json.loads((COHORT / "input-manifest.json").read_text(encoding="utf-8"))
    reference = json.loads((COHORT / "reference-ratios.json").read_text(encoding="utf-8"))
    expected_subjects = {int(row["subject"]) for row in manifest["rows"]}
    refs = reference["rows"]
    scan_ratio = {(int(row["subject"]), row["capture_key"]): float(row["ratio"]) for row in refs}
    result_ratios: dict[str, dict[int, float]] = {}
    template_ratios: dict[str, float] = {}
    inputs_fingerprint = None

    for model in MODELS:
        run = DATA / "dense-benchmark" / model / "3dmdlab-real-all"
        coverage = json.loads((run / "coverage.json").read_text(encoding="utf-8"))
        if set(map(int, coverage["completed"])) != expected_subjects or coverage["missing"]:
            raise ValueError(f"Incomplete {model} coverage: {coverage}")
        inputs = json.loads((run / "inputs.json").read_text(encoding="utf-8"))
        if inputs["baseline_sha256"] != __import__("hashlib").sha256((COHORT / "input-manifest.json").read_bytes()).hexdigest():
            raise ValueError(f"{model} was not run from the frozen 3dMDLab manifest")
        if inputs_fingerprint is None:
            inputs_fingerprint = inputs["input_images"]
        elif inputs_fingerprint != inputs["input_images"]:
            raise ValueError("Model runs do not use identical images and view order")

        template, faces, anchors = load_anchors(model)
        template_ratios[model] = float(measure(template, anchors)[0])
        predictions = {}
        for subject in sorted(expected_subjects):
            path = run / "subjects" / str(subject) / "result.ply"
            vertices, returned_faces = read_ply(path)
            if not np.array_equal(returned_faces, faces):
                raise ValueError(f"Unexpected {model} topology for subject {subject}")
            predictions[subject] = float(measure(vertices, anchors)[0])
        result_ratios[model] = predictions

    rows = []
    per_subject: dict[str, dict[int, float]] = {model: {} for model in MODELS}
    template_per_subject: dict[str, dict[int, float]] = {model: {} for model in MODELS}
    for scan in refs:
        subject, key, truth = int(scan["subject"]), scan["capture_key"], float(scan["ratio"])
        row = {"subject": subject, "capture_key": key, "scan_ratio": truth,
               "provided_2d_ratio": float(scan["provided_2d_ratio"])}
        for model in MODELS:
            prediction = result_ratios[model][subject]
            error = abs(prediction / truth - 1) * 100
            row[model] = {"predicted_ratio": prediction, "absolute_relative_error_percent": error}
        row["template_prior"] = {
            model: {"predicted_ratio": template_ratios[model],
                    "absolute_relative_error_percent": abs(template_ratios[model] / truth - 1) * 100}
            for model in MODELS}
        rows.append(row)
    for model in MODELS:
        for subject in sorted(expected_subjects):
            per_subject[model][subject] = float(np.mean([
                row[model]["absolute_relative_error_percent"] for row in rows if row["subject"] == subject]))
            template_per_subject[model][subject] = float(np.mean([
                row["template_prior"][model]["absolute_relative_error_percent"]
                for row in rows if row["subject"] == subject]))

    summary = {}
    for model in MODELS:
        values = np.asarray(list(per_subject[model].values()), dtype=np.float64)
        summary[model] = {"independent_subjects": len(values), "mape_percent": float(values.mean()),
                          "median_subject_mape_percent": float(np.median(values)),
                          "p90_subject_mape_percent": float(np.quantile(values, 0.9)),
                          "subject_bootstrap_ci95_percent": sample_ci(values)}
    template_summary = {}
    prediction_minus_template = {}
    for model in MODELS:
        prior = np.asarray(list(template_per_subject[model].values()), dtype=np.float64)
        predicted = np.asarray([per_subject[model][s] for s in sorted(expected_subjects)], dtype=np.float64)
        delta = predicted - prior
        template_summary[model] = {"ratio": template_ratios[model], "mape_percent": float(prior.mean()),
                                   "subject_bootstrap_ci95_percent": sample_ci(prior)}
        prediction_minus_template[model] = {"mean_mape_delta_pp": float(delta.mean()),
                                            "ci95": sample_ci(delta)}
    difference = np.asarray([per_subject["vggtface"][s] - per_subject["uvfacefusion"][s]
                             for s in sorted(expected_subjects)], dtype=np.float64)
    output = {
        "dataset": manifest["dataset"],
        "protocol": "Two 3dMD-camera images per subject are reconstructed together; each frozen model ratio is compared with both expression-specific 3dMD scan ratios. Errors are averaged within subject; bootstrap resampling uses four subjects.",
        "reference_definition": manifest["ratio_definition"],
        "subjects": sorted(expected_subjects), "scan_references": len(rows),
        "template_ratios": template_ratios,
        "summary": summary,
        "template_prior_summary": template_summary,
        "prediction_minus_own_template_prior_mape_pp": prediction_minus_template,
        "paired_subject_mape_difference_vgg_minus_uv_pp": {
            "mean": float(difference.mean()), "ci95": sample_ci(difference)},
        "rows": rows,
        "limitations": [
            "Four independent subjects only; this is an exploratory controlled-capture check, not a generalization estimate.",
            "The input views are paired 3dMD camera images, not ordinary phone photos.",
            "The model mesh combines two images, while the two reference scans are expression-specific; scores are reported against both scans.",
            "The provided 2D landmarks are CNN annotations. Scan-side metric references use the official 68-point LSFM vertex indices.",
        ],
    }
    destination = DATA / "dense-benchmark" / "3dmdlab-ratio-results.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": output["dataset"], "scan_references": len(rows),
                      "summary": summary, "template_prior_summary": template_summary,
                      "prediction_minus_own_template_prior_mape_pp": prediction_minus_template,
                      "paired_subject_mape_difference_vgg_minus_uv_pp": output["paired_subject_mape_difference_vgg_minus_uv_pp"],
                      "output": str(destination)}, indent=2))


if __name__ == "__main__":
    main()

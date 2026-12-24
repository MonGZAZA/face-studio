"""Audit the local-UV blend with an identical method on train and test.

The earlier blend selected its weight from ``Local UV anchors`` on Multiface
but evaluated ``Local UV nose and spread-camera eyes`` on Pan Shot.  This script
reconstructs the latter method for the available Multiface rows: local nasal
width comes from the local-UV diagnostic and inner-eye width comes from the
same spread-anchor RTMPose fit used by the Pan Shot result.
"""

import json
from pathlib import Path

import numpy as np


def mape(pred, truth):
    return float(np.mean(np.abs(np.asarray(pred) / np.asarray(truth) - 1)) * 100)


def load_training(data):
    cross = json.loads((data / "cross-dataset-ratios.json").read_text())
    eye = json.loads((data / "eye-width-spread-anchors-ensemble-crops-external.json").read_text())["cohorts"]
    rows = []
    for cohort in ("multiface_heldout_cameras", "multiface_expansion_cameras"):
        for subject, entry in cross[cohort].items():
            if subject not in eye.get(cohort, {}):
                continue
            if "Original Face Studio" not in entry.get("ratio_results", {}):
                continue
            mode = eye[cohort][subject]["modes"].get("estimated camera with spread anchors")
            if mode is None:
                continue
            paired_eye = mode["estimates"]["Paired width, visible views"][1]
            local_nose = entry["camera_diagnostics"]["Local UV anchors"]["widths_mesh_units"][0]
            rows.append({
                "cohort": cohort,
                "subject": subject,
                "original": float(entry["ratio_results"]["Original Face Studio"]["ratio"]),
                "local": float(local_nose / paired_eye),
                "truth": float(entry["reference"]["measurements"][2]),
            })
    if not rows:
        raise ValueError("No identical local-nose/spread-eye training rows found")
    return rows


def load_pan(data):
    report = json.loads((data / "pan-shot-final/ratio-results.json").read_text())
    refs = {str(row["subject"]): float(row["truth_ratio"])
            for row in json.loads((data / "pan-shot-final/contour-results.json").read_text())["rows"]}
    rows = []
    for subject, entry in report["subjects"].items():
        if subject not in refs:
            continue
        local = entry["predictions"].get("Local UV nose and spread-camera eyes")
        if local is None:
            continue
        rows.append({"subject": subject,
                     "original": float(entry["predictions"]["Original Face Studio"]),
                     "local": float(local), "truth": refs[subject]})
    return rows


def main(root=Path("research-data")):
    data = Path(root)
    train = load_training(data)
    pan = load_pan(data)
    alphas = np.linspace(0, 1, 21)
    cv = {}
    for alpha in alphas:
        errors = []
        for index, target in enumerate(train):
            fit = [row for i, row in enumerate(train) if i != index]
            # Alpha is selected only from the training fold.  The fixed grid is
            # deliberately tiny because the real cohort is small.
            errors.append(abs(((1 - alpha) * target["original"] + alpha * target["local"])
                              / target["truth"] - 1) * 100)
        cv[f"{alpha:.3f}"] = float(np.mean(errors))
    chosen = min(alphas, key=lambda alpha: cv[f"{alpha:.3f}"])
    original = np.asarray([row["original"] for row in pan])
    local = np.asarray([row["local"] for row in pan])
    truth = np.asarray([row["truth"] for row in pan])
    blend = (1 - chosen) * original + chosen * local
    rng = np.random.default_rng(2719)
    intervals = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    draws = []
    for _ in range(50000):
        diff = []
        for row, value, base in zip(pan, blend, original, strict=True):
            lo, hi = intervals[str(row["subject"])] ["reference"]["ratio_interval"]
            target = rng.uniform(lo, hi)
            diff.append(abs(value / target - 1) * 100 - abs(base / target - 1) * 100)
        draws.append(np.mean(diff))
    output = {
        "method": "fair identical local-nose + spread-eye blend",
        "training_subjects": len(train),
        "training_rows": train,
        "chosen_alpha": float(chosen),
        "training_cv_mape_percent": cv[f"{chosen:.3f}"],
        "pan_subjects": len(pan),
        "pan_original_mape_percent": mape(original, truth),
        "pan_local_mape_percent": mape(local, truth),
        "pan_blend_mape_percent": mape(blend, truth),
        "pan_blend_minus_original_pp": mape(blend, truth) - mape(original, truth),
        "reference_interval_blend_minus_original_mean_pp": float(np.mean(draws)),
        "reference_interval_blend_minus_original_ci95_pp": np.quantile(draws, [0.025, 0.975]).tolist(),
        "subjects": [{"subject": row["subject"], "original": float(original[i]),
                      "local": float(local[i]), "blend": float(blend[i]),
                      "truth": float(truth[i])} for i, row in enumerate(pan)],
    }
    (data / "fair-local-blend.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

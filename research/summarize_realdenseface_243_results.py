"""Summarize paired held-out metrics for the 243-subject RealDenseFace model run."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


DATA = Path("research-data")
SOURCE = DATA / "realdenseface-243-train-model-selection.json"
OUT = DATA / "realdenseface-243-comparison-summary.json"
SVG = Path("docs/realdenseface-243-model-comparison.svg")


def metric(prediction, truth):
    error = np.abs(np.asarray(prediction) / np.asarray(truth) - 1.0) * 100.0
    return {"mape_percent": float(error.mean()), "median_percent": float(np.median(error)),
            "p90_percent": float(np.quantile(error, 0.90)), "subject_errors_percent": error}


def paired_bootstrap(a, b, seed, draws=10000):
    """Bootstrap paired difference of per-subject absolute relative errors (a minus b)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    delta = a - b
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    for index in range(draws):
        selected = rng.integers(0, len(delta), size=len(delta))
        samples[index] = delta[selected].mean()
    return {"mean_difference_pp": float(delta.mean()),
            "ci95_pp": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))],
            "fraction_subjects_better": float(np.mean(delta < 0)), "bootstrap_draws": draws}


def main():
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    truth = np.asarray(source["validation"]["raw_uvfacefusion"]["truth"], dtype=float)
    pan_truth = np.asarray(source["pan_shot"]["raw_uvfacefusion"]["truth"], dtype=float)
    methods = {
        "raw UVFaceFusion": (source["validation"]["raw_uvfacefusion"]["predictions"],
                             source["pan_shot"]["raw_uvfacefusion"]["predictions"]),
        "Training-only scalar calibration": (source["validation"]["training_fold_calibration"]["predictions"],
                                              source["pan_shot"]["training_fold_calibration"]["predictions"]),
        "Ridge endpoint correction": (source["ridge"]["validation"]["predictions"],
                                       source["ridge"]["pan_shot"]["predictions"]),
        "Ratio-aware endpoint MLP": (source["validation"]["ratio_aware_mlp_5_seed_mean"]["predictions"],
                                     source["pan_shot"]["ratio_aware_mlp_5_seed_mean"]["predictions"]),
    }
    methods["Original Face Studio"] = (None, source["pan_shot"]["original_face_studio"]["predictions"])
    groups = {"RealDenseFace official validation": (truth, 20261231),
              "Pan Shot phone photos": (pan_truth, 20261232)}
    output = {"source": str(SOURCE), "subjects": {"train": source["training_subjects"],
              "validation": len(truth), "pan_shot": len(pan_truth)},
              "selected_mlp": source["mlp_selection"]["selected"],
              "ridge_selected_lambda": source["ridge"]["selected_lambda"],
              "metrics": {}, "paired_bootstrap_vs_raw_uvfacefusion": {},
              "paired_bootstrap_vs_training_calibration": {},
              "paired_bootstrap_vs_original_face_studio": {},
              "paired_bootstrap_mlp_vs_ridge": {},
              "validation_face_studio_same_frame": {},
              "pan_shot_reference_interval_sensitivity": {
                  "mlp_minus_raw_uvfacefusion": source["pan_shot"]["mlp_minus_raw_reference_interval_mean_pp"],
                  "mlp_minus_raw_uvfacefusion_ci95_pp": source["pan_shot"]["mlp_minus_raw_reference_interval_ci95_pp"],
                  "mlp_minus_calibration": source["pan_shot"]["mlp_minus_calibration_reference_interval_mean_pp"],
                  "mlp_minus_calibration_ci95_pp": source["pan_shot"]["mlp_minus_calibration_reference_interval_ci95_pp"],
                  "mlp_minus_ridge": source["pan_shot"]["mlp_minus_ridge_reference_interval_mean_pp"],
                  "mlp_minus_ridge_ci95_pp": source["pan_shot"]["mlp_minus_ridge_reference_interval_ci95_pp"]}}
    all_errors = {}
    for group, (target, seed) in groups.items():
        output["metrics"][group] = {}
        all_errors[group] = {}
        for name, (val_pred, pan_pred) in methods.items():
            pred = val_pred if group.startswith("RealDenseFace") else pan_pred
            if pred is None:
                continue
            measured = metric(pred, target)
            all_errors[group][name] = measured["subject_errors_percent"]
            baseline = all_errors[group].get("Original Face Studio")
            output["metrics"][group][name] = {
                "mape_percent": measured["mape_percent"], "median_percent": measured["median_percent"],
                "p90_percent": measured["p90_percent"]}
        raw = all_errors[group]["raw UVFaceFusion"]
        calibration = all_errors[group]["Training-only scalar calibration"]
        output["paired_bootstrap_vs_raw_uvfacefusion"][group] = {
            name: paired_bootstrap(errors, raw, seed + index)
            for index, (name, errors) in enumerate(all_errors[group].items()) if name != "raw UVFaceFusion"}
        output["paired_bootstrap_vs_training_calibration"][group] = {
            name: paired_bootstrap(errors, calibration, seed + 100 + index)
            for index, (name, errors) in enumerate(all_errors[group].items())
            if name not in ("raw UVFaceFusion", "Training-only scalar calibration")}
        if "Ratio-aware endpoint MLP" in all_errors[group]:
            output["paired_bootstrap_mlp_vs_ridge"][group] = paired_bootstrap(
                all_errors[group]["Ratio-aware endpoint MLP"],
                all_errors[group]["Ridge endpoint correction"], seed + 300)
        if "Original Face Studio" in all_errors[group]:
            original = all_errors[group]["Original Face Studio"]
            output["paired_bootstrap_vs_original_face_studio"][group] = {
                name: paired_bootstrap(errors, original, seed + 200 + index)
                for index, (name, errors) in enumerate(all_errors[group].items())
                if name != "Original Face Studio"}
        raw_mape = float(raw.mean())
        for name, row in output["metrics"][group].items():
            row["change_vs_raw_uvfacefusion_pp"] = row["mape_percent"] - raw_mape
            row["relative_change_vs_raw_uvfacefusion_percent"] = (row["mape_percent"] / raw_mape - 1) * 100
        if "Original Face Studio" in output["metrics"][group]:
            original = output["metrics"][group]["Original Face Studio"]["mape_percent"]
            for name, row in output["metrics"][group].items():
                row["change_vs_original_face_studio_pp"] = row["mape_percent"] - original
                row["relative_change_vs_original_face_studio_percent"] = (row["mape_percent"] / original - 1) * 100

    validation_root = DATA / "realdenseface-av256-validation"
    validation_manifest = json.loads((validation_root / "input-manifest.json").read_text(encoding="utf-8"))
    replay_rows = json.loads((validation_root / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]
    replay = {str(row["subject"]): row.get("ratio") for row in replay_rows}
    subjects = [str(row["subject"]) for row in validation_manifest["rows"]]
    indices = [i for i, subject in enumerate(subjects) if replay.get(subject) is not None]
    matched_truth = np.asarray(source["validation"]["raw_uvfacefusion"]["truth"], dtype=float)[indices]
    matched = {}
    for name, (val_pred, _) in methods.items():
        if val_pred is not None:
            matched[name] = metric(np.asarray(val_pred)[indices], matched_truth)
    matched["Original Face Studio"] = metric([replay[subjects[i]] for i in indices], matched_truth)
    fs_errors = matched["Original Face Studio"]["subject_errors_percent"]
    output["validation_face_studio_same_frame"] = {
        "subjects": [subjects[i] for i in indices], "n": len(indices),
        "metrics": {name: {"mape_percent": values["mape_percent"],
                           "median_percent": values["median_percent"], "p90_percent": values["p90_percent"]}
                    for name, values in matched.items()},
        "paired_bootstrap_vs_original_face_studio": {
            name: paired_bootstrap(values["subject_errors_percent"], fs_errors, 20261250 + index)
            for index, (name, values) in enumerate(matched.items()) if name != "Original Face Studio"}}

    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    build_svg(output)
    print(json.dumps({"metrics": {group: {name: round(row["mape_percent"], 4)
                            for name, row in rows.items()} for group, rows in output["metrics"].items()},
                      "validation_matched_face_studio_11": {name: round(row["mape_percent"], 4)
                            for name, row in output["validation_face_studio_same_frame"]["metrics"].items()},
                      "summary": str(OUT), "figure": str(SVG)}, indent=2))


def build_svg(summary):
    width, height = 1020, 470
    panels = [("RealDenseFace official validation", 60, 450), ("Pan Shot phone photos", 550, 450)]
    colors = {"raw UVFaceFusion": "#8792a2", "Training-only scalar calibration": "#4181a7",
              "Ridge endpoint correction": "#367a62", "Ratio-aware endpoint MLP": "#ce7838",
              "Original Face Studio": "#6552a1"}
    names = list(summary["metrics"][panels[0][0]]) + ["Original Face Studio"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<style>text{font-family:Arial,sans-serif;fill:#182230}.title{font-size:21px;font-weight:700}.sub{font-size:13px;fill:#55616e}.head{font-size:17px;font-weight:700}.label{font-size:12px}.value{font-size:12px;font-weight:700}</style>',
           '<text x="34" y="32" class="title">Five-photo facial ratio error: held-out cohorts</text>',
           '<text x="34" y="54" class="sub">Lower is better · MAPE · identical five-photo inputs within each cohort</text>']
    for group, left, panel_width in panels:
        rows = summary["metrics"][group]
        keys = [name for name in names if name in rows]
        max_value = max(30.0, max(row["mape_percent"] for row in rows.values()) * 1.15)
        top, bottom = 105, 330
        chart_width = panel_width - 178
        out.append(f'<text x="{left}" y="88" class="head">{group}</text>')
        for tick in range(0, int(max_value) + 1, 5):
            x = left + 170 + chart_width * tick / max_value
            out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="#e5e9ef"/>')
            out.append(f'<text x="{x:.1f}" y="350" class="label" text-anchor="middle">{tick}%</text>')
        for i, name in enumerate(keys):
            y = top + 13 + i * 43
            value = rows[name]["mape_percent"]
            bar = chart_width * value / max_value
            out.append(f'<text x="{left+160}" y="{y+15}" class="label" text-anchor="end">{name}</text>')
            out.append(f'<rect x="{left+170}" y="{y}" width="{bar:.1f}" height="22" rx="3" fill="{colors[name]}"/>')
            out.append(f'<text x="{left+178+bar:.1f}" y="{y+15}" class="value">{value:.2f}%</text>')
        out.append(f'<text x="{left}" y="395" class="sub">n={summary["subjects"]["validation" if group.startswith("RealDenseFace") else "pan_shot"]} subjects · bars show cohort MAPE</text>')
    out.append('<text x="34" y="418" class="sub">On 11 validation subjects with exact Face Studio replay frames: MLP 7.26% vs Face Studio 12.64%.</text>')
    out.append('<text x="34" y="440" class="sub">Pan Shot references are estimated from marked views; paired sensitivity intervals are in the JSON.</text>')
    out.append('</svg>')
    SVG.parent.mkdir(parents=True, exist_ok=True)
    SVG.write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

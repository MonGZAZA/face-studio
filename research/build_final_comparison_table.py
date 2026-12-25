"""Build the paper-ready comparison table from executed benchmark outputs."""
import csv
import json
import math
from pathlib import Path


def row(method, source, dataset, subjects, mape, median, p90, original, runtime_total=None):
    return {
        "method": method, "source": source, "dataset": dataset, "subjects": subjects,
        "mape_percent": float(mape), "median_percent": None if median is None else float(median),
        "p90_percent": None if p90 is None else float(p90),
        "absolute_difference_vs_original_pp": None if original is None else float(mape - original),
        "relative_difference_vs_original_percent": None if original in (None, 0) else float(100 * (mape - original) / abs(original)),
        "runtime_seconds_total": None if runtime_total is None else float(runtime_total),
        "runtime_seconds_per_subject": None if runtime_total is None else float(runtime_total / subjects),
    }


def quantile(values, q):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def main(root=Path("research-data")):
    data = Path(root)
    dense = json.loads((data / "dense-benchmark/all/results.json").read_text())
    runtime = {name: sum(item["wall_seconds"] for item in report["process_timing"].values())
               for name, report in dense.items()}
    matched = json.loads((data / "dense-benchmark/all/matched-frames.json").read_text())["shared"]
    original_ast = matched["methods"]["Face Studio (same decoded frames)"]["method"]
    table = [
        row("Face Studio", "Original implementation", "AST-Face", 96,
            original_ast["mape"], original_ast["median"], original_ast["p90"], original_ast["mape"]),
        row("UVFaceFusion", "Official model", "AST-Face", 96,
            matched["methods"]["uvfacefusion"]["method"]["mape"], matched["methods"]["uvfacefusion"]["method"]["median"],
            matched["methods"]["uvfacefusion"]["method"]["p90"], original_ast["mape"], runtime["uvfacefusion"]),
        row("VGGTFace", "Official model", "AST-Face", 96,
            matched["methods"]["vggtface"]["method"]["mape"], matched["methods"]["vggtface"]["method"]["median"],
            matched["methods"]["vggtface"]["method"]["p90"], original_ast["mape"], runtime["vggtface"]),
        row("MICA + five-mesh mean", "Official MICA checkpoint; adapted multi-view readout", "AST-Face", 97,
            json.loads((data / "dense-benchmark/mica-ast-ratio.json").read_text())["summary"]["mape_percent"],
            json.loads((data / "dense-benchmark/mica-ast-ratio.json").read_text())["summary"]["median_percent"],
            json.loads((data / "dense-benchmark/mica-ast-ratio.json").read_text())["summary"]["p90_percent"],
            original_ast["mape"]),
        row("UVFaceFusion + fold calibration", "Training-fold multiplier", "AST-Face", 96,
            matched["dense_calibration_sensitivity"]["uvfacefusion"]["method"]["mape"],
            matched["dense_calibration_sensitivity"]["uvfacefusion"]["method"]["median"],
            matched["dense_calibration_sensitivity"]["uvfacefusion"]["method"]["p90"], original_ast["mape"]),
        row("VGGTFace + fold calibration", "Training-fold multiplier", "AST-Face", 96,
            matched["dense_calibration_sensitivity"]["vggtface"]["method"]["mape"],
            matched["dense_calibration_sensitivity"]["vggtface"]["method"]["median"],
            matched["dense_calibration_sensitivity"]["vggtface"]["method"]["p90"], original_ast["mape"]),
    ]
    pan = json.loads((data / "pan-shot-final/ratio-results.json").read_text())
    pan_original = pan["comparisons_vs_calibrated_uv"]["Original Face Studio"]["method"]
    endpoint = json.loads((data / "endpoint-yaw-ordered-external.json").read_text())["cohorts"]["pan-shot-final"]
    fair = json.loads((data / "fair-local-blend.json").read_text())["pan_blend_mape_percent"]
    mixed = json.loads((data / "mixed-domain-correction.json").read_text())["pan_mape_percent"]
    rows = [
        ("Original Face Studio", "Production replay", pan_original["mape"]),
        ("Photo settings", "Production replay", json.loads((data / "pan-production-settings.json").read_text())["Five views, photo settings"]["mape_percent"]),
        ("Exact local-nose + spread-eye", "Fair corrected comparison", fair),
        ("Mixed-domain correction", "AST + real-photo head", mixed),
        ("Yaw-ordered endpoint head", "Scan-supervised transfer", endpoint["mape_percent"]),
        ("Calibrated UVFaceFusion", "AST-Face calibration", pan["comparisons_vs_calibrated_uv"]["UVFaceFusion + AST-Face calibration"]["method"]["mape"]),
    ]
    for method, source, mape in rows:
        table.append(row(method, source, "Pan Shot", 9, mape, None, None, pan_original["mape"]))
    # Keep the public Pixel-Face scan as a separate one-subject sanity check;
    # it must not be pooled with AST-Face or Pan Shot.
    pixel = json.loads((data / "pixelface-public/ratio-results.json").read_text())
    near = "released near-alar and inner-eye points (indices 82,83,55,58)"
    pixel_errors = pixel["absolute_relative_error_percent"][near]
    pixel_original = pixel_errors["UVFaceFusion"]
    for method, source in (
        ("UVFaceFusion", "Official model"),
        ("VGGTFace", "Official model"),
        ("RTMPose paired width", "Alternative landmark readout"),
        ("SPIGA paired width", "Alternative landmark readout"),
        ("UVFaceFusion + matched curvature profiles", "Geometry-only refinement"),
    ):
        table.append(row(method, source, "Pixel-Face public example (near-alar reference)", 1,
                         pixel_errors[method], None, None, pixel_original))
    # Keep the registered-mesh external benchmark and target-adaptation study
    # in the machine-readable table, but label them separately from AST/Pan
    # Shot because their reference and split are different.
    external = json.loads((data / "realdenseface-av256-validation-comparison.json").read_text())
    ext_summary = external["summaries"]
    table.extend([
        row("Face Studio", "Exact landmark replay", "RealDenseFace-Ava256 validation", ext_summary["Face Studio"]["subjects"],
            ext_summary["Face Studio"]["mape_percent"], ext_summary["Face Studio"]["median_percent"],
            ext_summary["Face Studio"]["p90_percent"], None),
        row("UVFaceFusion", "Official model", "RealDenseFace-Ava256 validation", ext_summary["UVFaceFusion"]["subjects"],
            ext_summary["UVFaceFusion"]["mape_percent"], ext_summary["UVFaceFusion"]["median_percent"],
            ext_summary["UVFaceFusion"]["p90_percent"], None, external["runtime"]["UVFaceFusion"]["total_seconds"]),
        row("VGGTFace", "Official model", "RealDenseFace-Ava256 validation", ext_summary["VGGTFace"]["subjects"],
            ext_summary["VGGTFace"]["mape_percent"], ext_summary["VGGTFace"]["median_percent"],
            ext_summary["VGGTFace"]["p90_percent"], None, external["runtime"]["VGGTFace"]["total_seconds"]),
    ])
    target_loso = json.loads((data / "realdenseface-av256-endpoint-loso.json").read_text())
    target_errors = [entry["corrected_error_percent"] for entry in target_loso["rows"]]
    table.append(row(
        "Endpoint head (RealDenseFace-trained)",
        "Scan-supervised endpoint correction; 13-subject LOSO",
        "RealDenseFace-Ava256 validation",
        len(target_loso["rows"]),
        target_loso["corrected_mape_percent"], quantile(target_errors, 0.5), quantile(target_errors, 0.9),
        target_loso["raw_mape_percent"],
    ))
    adaptation = json.loads((data / "realdenseface-av256-adaptation-models.json").read_text())
    for entry in adaptation["results"][1:]:
        table.append(row(
            f"Hierarchical adapter ({entry['adaptation_subjects']} target scans)",
            "AST slopes + target intercept/full head",
            "RealDenseFace-Ava256 repeated held-out subsets",
            entry["trials"], entry["hierarchical"]["mean_mape_percent"], None, None,
            adaptation["raw_external_mape_percent"],
        ))
    # Counterfactual regional-utility study is kept as its own protocol: its
    # baseline is the RealDenseFace counterfactual baseline, not AST-Face.
    visibility = json.loads((data / "realdenseface-calibrated-visibility-blend.json").read_text())
    vis = visibility["validation"]
    table.extend([
        row("Regional visibility utility blend", "Target-free counterfactual regional selector",
            "RealDenseFace counterfactual validation", vis["subjects"], vis["blendMapePercent"], None, None,
            vis["baselineMapePercent"]),
        row("Regional visibility blend + frozen calibration", "Regional selector + training-fold log-ratio offset",
            "RealDenseFace counterfactual validation", vis["subjects"], vis["calibratedMapePercent"], None, None,
            vis["baselineMapePercent"]),
    ])
    pooled_baseline = float(sum(v["constantOffset"]["baselineMapePercent"] * v["constantOffset"]["subjects"] for v in visibility["external"].values()) /
                            sum(v["constantOffset"]["subjects"] for v in visibility["external"].values()))
    pooled_blend = float(sum(v["constantOffset"]["blendMapePercent"] * v["constantOffset"]["subjects"] for v in visibility["external"].values()) /
                         sum(v["constantOffset"]["subjects"] for v in visibility["external"].values()))
    pooled_calibrated = float(sum(v["constantOffset"]["calibratedMapePercent"] * v["constantOffset"]["subjects"]
                                  for v in visibility["external"].values()) /
                              sum(v["constantOffset"]["subjects"] for v in visibility["external"].values()))
    total_external = sum(v["constantOffset"]["subjects"] for v in visibility["external"].values())
    table.extend([
        row("Regional visibility utility blend", "Frozen RealDenseFace-trained transfer",
            "Multiface ratio-transfer cohorts", total_external, pooled_blend, None, None, pooled_baseline),
        row("Regional visibility blend + frozen calibration", "Frozen selector + RealDenseFace offset",
            "Multiface ratio-transfer cohorts", total_external, pooled_calibrated, None, None, pooled_baseline),
    ])
    output = data / "final-comparison-table.json"
    output.write_text(json.dumps({"rows": table}, indent=2) + "\n")
    with (data / "final-comparison-table.csv").open("w", newline="") as stream:
        fields = list(table[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(table)
    print(output)


if __name__ == "__main__":
    main()

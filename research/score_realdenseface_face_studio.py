"""Score exact-frame Face Studio ratios against held-out RealDenseFace scans."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from score_dense_benchmark import measure, reference_anchors, vgg_reference

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
RUNS = DATA / "dense-benchmark"
FS_PATH = DATA / "realdenseface-face-studio-meshes.json"
REFERENCE = DATA / "realdenseface-av256-validation" / "reference-ratios.json"


def ci(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, size=(20_000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(boot, [.025, .975])]


def main() -> None:
    fs = json.loads(FS_PATH.read_text(encoding="utf-8"))
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))["subjects"]
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv)
    vgg_template, vgg_faces, vgg_anchors = vgg_reference(DATA, uv_anchors)
    methods = ("Face Studio", "Face Studio + AST geometry correction", "Face Studio + AST ratio correction", "UVFaceFusion", "VGGTFace")
    rows = []
    for case in fs["rows"]:
        subject = int(case["subject"])
        reference = ref[str(subject)]
        truth = float(reference["ratio"])
        predictions = {
            "Face Studio": float(case["measurements"]["raw"]["ratio"]),
            "Face Studio + AST geometry correction": float(case["measurements"]["astShapeCorrection"]["ratio"]),
            "Face Studio + AST ratio correction": float(case["measurements"]["astRatioSelectedCorrection"]["ratio"]),
        }
        for name, model, anchors in (("UVFaceFusion", "uvfacefusion", uv_anchors), ("VGGTFace", "vggtface", vgg_anchors)):
            mesh_path = RUNS / model / "realdenseface-av256-validation-all" / "subjects" / str(subject) / "result.ply"
            vertices, faces = read_ply(mesh_path)
            expected = uv_faces if name == "UVFaceFusion" else vgg_faces
            if not np.array_equal(faces, expected):
                raise ValueError(f"Unexpected {name} topology for subject {subject}")
            predictions[name] = float(measure(vertices, anchors)[0])
        truth_width = float(reference["nasal_width"])
        truth_iwd = float(reference["inner_eye_distance"])
        row = {"subject": subject, "scanRatio": truth, "scanAlarWidth": truth_width, "scanInnerCanthalDistance": truth_iwd,
               "predictedRatios": predictions,
               "ratioAbsoluteRelativeErrorPercent": {name: abs(value / truth - 1) * 100 for name, value in predictions.items()},
               "alarWidthMaeMm": {name: abs(value * truth_iwd - truth_width) for name, value in predictions.items()}}
        rows.append(row)
    subject_ids = [row["subject"] for row in rows]
    summaries = {}
    for method in methods:
        errors = np.asarray([row["ratioAbsoluteRelativeErrorPercent"][method] for row in rows])
        width_errors = np.asarray([row["alarWidthMaeMm"][method] for row in rows])
        summaries[method] = {"subjects": len(rows), "ratioMapePercent": float(errors.mean()),
                             "ratioMedianPercent": float(np.median(errors)), "ratioP90Percent": float(np.quantile(errors, .9)),
                             "alarWidthMaeMm": float(width_errors.mean())}
    paired = {}
    for candidate in methods:
        for baseline in methods:
            if candidate == baseline:
                continue
            delta = np.asarray([row["ratioAbsoluteRelativeErrorPercent"][candidate] - row["ratioAbsoluteRelativeErrorPercent"][baseline] for row in rows])
            width_delta = np.asarray([row["alarWidthMaeMm"][candidate] - row["alarWidthMaeMm"][baseline] for row in rows])
            paired[candidate + " minus " + baseline] = {"ratioMapeDeltaPp": float(delta.mean()), "ratioMapeCi95Pp": ci(delta, 20261224),
                                                          "alarWidthMaeDeltaMm": float(width_delta.mean()), "alarWidthMaeCi95Mm": ci(width_delta, 20261225)}
    output = {"dataset": "RealDenseFace-Ava256 official validation split", "subjects": subject_ids,
              "inputProtocol": "same five exact photos as both official dense baseline runs; Face Studio excludes subjects 3 and 4 after MediaPipe misses a profile view",
        "modelCorrection": "Two AST-only shape corrections selected by nested subject-held-out AST-Face CV: geometry rank 30 lambda 1 and ratio rank 30 lambda 10; RealDenseFace validation scans were not used in training or model selection",
              "reference": "registered scan-derived UV-atlas anchors; not manual clinical measurements",
              "results": summaries, "pairedAgainstFaceStudio": paired, "rows": rows,
              "limitations": ["Only 11 of 13 subjects have complete Face Studio detector coverage; subjects 3 and 4 are excluded from every method comparison.",
                              "Ratio and alar-width readouts share the same scan-derived anchor definitions.",
                              "This is a narrow nasal measurement comparison; no full-surface mesh score is computed here.",
                              "The 13-subject official validation split is small; confidence intervals are wide and no test data were used for training."]}
    path = RUNS / "realdenseface-face-studio-ratio-comparison.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"subjects": subject_ids, "results": summaries, "pairedAgainstFaceStudio": paired, "output": str(path)}, indent=2))


if __name__ == "__main__":
    main()

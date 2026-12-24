"""Score all staged RealDenseFace-Ava256 validation subjects."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from score_dense_benchmark import measure, reference_anchors, vgg_reference


def summarize(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {"subjects": int(len(array)), "mape_percent": float(array.mean()),
            "median_percent": float(np.median(array)), "p90_percent": float(np.quantile(array, .9))}


def runtime(data: Path, model: str) -> dict:
    values = []
    for path in (data / "dense-benchmark" / model / "realdenseface-av256-validation-all").glob("infer-*.log"):
        match = re.search(r"BENCHMARK wall_seconds=([0-9.]+) exit_code=0", path.read_text(encoding="utf-8"))
        if match:
            values.append(float(match.group(1)))
    return {"subjects": len(values), "total_seconds": float(sum(values)),
            "seconds_per_subject": float(np.mean(values)) if values else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--sample", type=Path, default=Path("research-data/realdenseface-av256-validation"))
    args = parser.parse_args()
    reference_doc = json.loads((args.sample / "reference-ratios.json").read_text(encoding="utf-8"))
    references = reference_doc["subjects"]
    template, faces = read_ply(args.data / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv = np.load(args.data / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(template, faces, uv)
    _, _, vgg_anchors = vgg_reference(args.data, uv_anchors)
    uv_run = args.data / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
    vgg_run = args.data / "dense-benchmark" / "vggtface" / "realdenseface-av256-validation-all" / "subjects"
    replay = json.loads((args.sample / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]
    replay = {str(row["subject"]): row for row in replay}
    rows = []
    for subject, reference_record in references.items():
        truth = float(reference_record["ratio"])
        uv_prediction, _ = measure(read_ply(uv_run / subject / "result.ply")[0], uv_anchors)
        vgg_prediction, _ = measure(read_ply(vgg_run / subject / "result.ply")[0], vgg_anchors)
        record = {"subject": int(subject), "reference": truth,
                  "uvfacefusion": float(uv_prediction), "vggtface": float(vgg_prediction),
                  "uv_error_percent": float(abs(uv_prediction / truth - 1) * 100),
                  "vgg_error_percent": float(abs(vgg_prediction / truth - 1) * 100)}
        if "ratio" in replay.get(subject, {}):
            prediction = float(replay[subject]["ratio"])
            record["face_studio"] = prediction
            record["face_studio_error_percent"] = float(abs(prediction / truth - 1) * 100)
        rows.append(record)
    summaries = {
        "Face Studio": summarize([r["face_studio_error_percent"] for r in rows if "face_studio_error_percent" in r]),
        "UVFaceFusion": summarize([r["uv_error_percent"] for r in rows]),
        "VGGTFace": summarize([r["vgg_error_percent"] for r in rows]),
    }
    face_ids = {r["subject"] for r in rows if "face_studio_error_percent" in r}
    for name, key in (("UVFaceFusion", "uv_error_percent"), ("VGGTFace", "vgg_error_percent")):
        paired = [r for r in rows if r["subject"] in face_ids]
        baseline = np.asarray([r["face_studio_error_percent"] for r in paired])
        method = np.asarray([r[key] for r in paired])
        delta = method - baseline
        summaries[name]["matched_face_studio_subjects"] = len(paired)
        summaries[name]["difference_vs_face_studio_pp"] = float(delta.mean())
        summaries[name]["paired_delta_ci95_pp"] = np.quantile(
            np.random.default_rng(2719).choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1),
            [.025, .975]).tolist()
    output = {"dataset": "RealDenseFace-Ava256", "subjects": len(rows),
              "reference_protocol": reference_doc.get("protocol_note", "unspecified"),
              "protocol": {"views": 5, "yaw_offsets_degrees": [-40, -20, 0, 30, 50]},
              "summaries": summaries, "runtime": {"UVFaceFusion": runtime(args.data, "uvfacefusion"),
                                                   "VGGTFace": runtime(args.data, "vggtface")}, "rows": rows,
              "note": "Public validation split; atlas-transferred mesh endpoints with a vertical-origin conversion and per-view projection-order guard. Face Studio has two missing-view failures and is summarized on its 11 valid cases."}
    path = args.data / "realdenseface-av256-validation-comparison.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summaries": summaries, "output": str(path)}, indent=2))


if __name__ == "__main__":
    main()

"""Relate UVFaceFusion's internal multi-view uncertainty to AST surface error.

Reads confidence maps exported by the research-only instrumentation in the
local UVFaceFusion checkout. The normal mesh output remains unchanged. This
first pass tests whether the learned feature disagreement is a useful spatial
error signal before using it to weight a correction.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
from benchmark_uv_surface_projection import project_template, transfer_uv, canonical_fs, rigid_align  # noqa: E402
from dense_ply_io import read_ply  # noqa: E402

FIELDS = [f"level{level}_{name}" for level in range(1, 6)
          for name in ("uncertainty", "coverage", "attention_entropy")]


def sample_bilinear(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = image.shape
    x = np.clip(uv[:, 0] * (w - 1), 0, w - 1)
    y = np.clip(uv[:, 1] * (h - 1), 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx, dy = x - x0, y - y0
    return ((1 - dx) * (1 - dy) * image[y0, x0]
            + dx * (1 - dy) * image[y0, x1]
            + (1 - dx) * dy * image[y1, x0]
            + dx * dy * image[y1, x1])


def main() -> None:
    fs_template, _ = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    face_ids, bary, _ = project_template(fs_template, uv_template, uv_faces)
    vertex_uv = np.einsum("ij,ijk->ik", bary, uv_coords[uv_faces[face_ids]])

    truth = np.fromfile(DATA / "ast-face/registered.f32", dtype=np.float32).reshape(-1, 468, 3)
    fs_inputs = json.loads((DATA / "five-view-mesh-predictions.json").read_text())
    probe_root = DATA / "dense-benchmark/uvfacefusion/confidence-probe/all"
    dense_root = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    rows = []
    for source in fs_inputs["rows"]:
        subject = int(source["subject"])
        diagnostic_path = probe_root / str(subject) / "fusion-diagnostics.npz"
        if not diagnostic_path.is_file():
            continue
        fs = np.asarray(source["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        uv_vertices, faces = read_ply(dense_root / str(subject) / "result.ply")
        if not np.array_equal(faces, uv_faces):
            raise ValueError(f"UVFaceFusion topology mismatch for subject {subject}")
        uv_on_fs = transfer_uv(uv_vertices, uv_faces, face_ids, bary, fs)
        aligned = rigid_align(uv_on_fs, truth[subject].astype(np.float64))
        error = np.linalg.norm(aligned - truth[subject], axis=1) * 10
        with np.load(diagnostic_path, allow_pickle=False) as archive:
            maps = {key: archive[key] for key in archive.files}
        sampled = {key: sample_bilinear(value, vertex_uv) for key, value in maps.items()}
        fields = {}
        for name, values in sampled.items():
            finite = np.isfinite(values) & np.isfinite(error)
            if finite.sum() > 10 and np.std(values[finite]) > 0:
                rho = float(spearmanr(values[finite], error[finite]).statistic)
                q25, q75 = np.quantile(values[finite], [.25, .75])
                high = float(error[finite & (values >= q75)].mean())
                low = float(error[finite & (values <= q25)].mean())
                fields[name] = {"spearmanRho": rho, "topQuartileErrorMm": high,
                                "bottomQuartileErrorMm": low, "highMinusLowMm": high - low}
        rows.append({"subject": subject, "fold": subject % 7,
                     "meanUvSurfaceErrorMm": float(error.mean()), "fields": fields})

    if not rows:
        raise RuntimeError(f"No AST confidence maps found under {probe_root}")
    report = {
        "protocol": "Sample internal UVFaceFusion feature uncertainty, coverage and attention entropy at Face Studio-to-UV canonical vertex correspondences. Compare to UVFaceFusion whole-vertex error after the fixed seven-point rigid alignment; no ICP and no scale change.",
        "subjects": len(rows),
        "perSubject": rows,
        "summary": {},
    }
    for field in FIELDS:
        observations = [r["fields"][field] for r in rows if field in r["fields"]]
        if not observations:
            continue
        report["summary"][field] = {
            "subjects": len(observations),
            "meanWithinSubjectSpearmanRho": float(np.mean([x["spearmanRho"] for x in observations])),
            "medianWithinSubjectSpearmanRho": float(np.median([x["spearmanRho"] for x in observations])),
            "meanTopMinusBottomQuartileErrorMm": float(np.mean([x["highMinusLowMm"] for x in observations])),
            "subjectsHighQuartileWorse": int(sum(x["highMinusLowMm"] > 0 for x in observations)),
        }
    output = DATA / "dense-benchmark/uvfacefusion-confidence-probe.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"subjects": len(rows), "output": str(output), "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()

"""Render a median-subject GT/UV/local-correction error-map comparison."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = ROOT / "outputs/composed-nasal-corrector-ast-median-subject.png"
sys.path.insert(0, str(ROOT / "research"))
from benchmark_uv_surface_projection import project_template  # noqa: E402
from dense_ply_io import read_ply  # noqa: E402
from evaluate_realdenseface_corrector_on_ast import rigid_align_seven  # noqa: E402
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape  # noqa: E402


def read_ascii(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="ascii").splitlines()
    count = int(next(line.split()[2] for line in lines if line.startswith("element vertex ")))
    end = lines.index("end_header")
    return np.asarray([[float(value) for value in line.split()[:3]]
                       for line in lines[end + 1:end + 1 + count]], dtype=np.float64)


def main() -> None:
    result = json.loads((DATA / "dense-benchmark/local-nasal-dense-corrector-ast-transfer.json").read_text())
    rows = result["rows"]
    composed = json.loads((DATA / "dense-benchmark/composed-nasal-measurement-correction-ast-transfer.json").read_text())
    composed_by = {int(row["subject"]): row for row in composed["rows"]}
    baseline = json.loads((DATA / "five-view-mesh-predictions.json").read_text())
    fs_by = {int(row["subject"]): row for row in baseline["rows"]}
    uv_root = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", "<f4").reshape(-1, 468, 3)
    fs_template, faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, _ = project_template(fs_template, uv_template, uv_faces)
    deltas = [(composed_by[int(row["subject"])]["scores"]["ComposedNasalCorrection"]["whole468MeanErrorMm"]
               - row["scores"]["UVFaceFusion"]["whole468MeanErrorMm"], int(row["subject"])) for row in rows]
    subject = sorted(deltas)[len(deltas) // 2][1]
    row = next(item for item in rows if int(item["subject"]) == subject)
    raw_fs = np.asarray(fs_by[subject]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
    uv = dense_shape(subject, uv_root, face_ids, bary, raw_fs, uv_faces)
    local = read_ascii(DATA / row["candidateMesh"])
    combined = read_ascii(DATA / composed_by[subject]["candidateMesh"])
    truth = np.asarray(truth_all[subject], dtype=np.float64)
    # Plot scanner coordinates as horizontal=x, depth=y, vertical=z; the AST
    # exports store vertical in coordinate 1 and depth in coordinate 2.
    to_plot = lambda points: points[:, [0, 2, 1]]
    truth_plot = to_plot(truth)
    aligned_uv = rigid_align_seven(uv, truth)
    aligned_local = rigid_align_seven(local, truth)
    aligned_combined = rigid_align_seven(combined, truth)
    uv_error = np.linalg.norm(aligned_uv - truth, axis=1) * 10
    local_error = np.linalg.norm(aligned_local - truth, axis=1) * 10
    combined_error = np.linalg.norm(aligned_combined - truth, axis=1) * 10
    methods = [("Registered 3D ground truth", truth_plot, None),
               ("UVFaceFusion", to_plot(aligned_uv), uv_error),
               ("Local nasal correction", to_plot(aligned_local), local_error),
               ("Composed nasal correction", to_plot(aligned_combined), combined_error)]
    fig = plt.figure(figsize=(17, 4.8))
    color_map = plt.get_cmap("magma")
    max_error = 10.0
    artist = None
    all_vertices = np.concatenate([mesh for _, mesh, _ in methods], axis=0)
    mins, maxs = all_vertices.min(axis=0), all_vertices.max(axis=0)
    center = (mins + maxs) / 2
    radius = max(float((maxs - mins).max()) / 2, 1e-4)
    for index, (title, mesh, errors) in enumerate(methods, start=1):
        ax = fig.add_subplot(1, 4, index, projection="3d")
        tri = mesh[faces]
        if errors is None:
            colors = np.tile(np.asarray([[0.66, 0.71, 0.77, 1.0]]), (len(faces), 1))
        else:
            face_error = np.clip(errors[faces].mean(axis=1), 0, max_error)
            colors = color_map(face_error / max_error)
            artist = plt.cm.ScalarMappable(cmap=color_map, norm=plt.Normalize(0, max_error))
        collection = Poly3DCollection(tri, facecolors=colors, edgecolors=(0, 0, 0, .10), linewidths=.12)
        ax.add_collection3d(collection)
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.view_init(elev=4, azim=-90)
        if errors is None:
            ax.set_title(title)
        else:
            ax.set_title(f"{title}\n468-point MAE {errors.mean():.2f} mm")
    if artist is not None:
        fig.subplots_adjust(left=.015, right=.90, bottom=.02, top=.78, wspace=.005)
        cax = fig.add_axes([.925, .20, .018, .56])
        cbar = fig.colorbar(artist, cax=cax)
        cbar.set_label("Per-vertex error after 7-point rigid alignment (mm)")
    fig.suptitle(f"AST-Face subject {subject}: registered scan vs. reconstructed geometry\n"
                 "Median whole-surface change for local correction relative to UVFaceFusion; no scale fit", fontsize=12)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=190, facecolor="white")
    plt.close(fig)
    print(json.dumps({"output": str(OUT), "subject": subject,
                      "wholeVertexDeltaMm": float(dict((s, d) for d, s in deltas)[subject]),
                      "UVFaceFusionMeanErrorMm": float(uv_error.mean()),
                      "LocalCorrectorMeanErrorMm": float(local_error.mean()),
                      "ComposedCorrectorMeanErrorMm": float(combined_error.mean())}, indent=2))


if __name__ == "__main__":
    main()

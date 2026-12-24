"""Render a four-panel registered-scan and vertex-error comparison."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from dense_ply_io import read_ply
from evaluate_realdenseface_corrector_on_ast import rigid_align_seven
from score_realdenseface_dense_surface_shape_cues import canonical_fs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
PREVIOUS = DATA / "dense-benchmark" / "facestudio-base-uv-ratio-hybrid" / "results.json"
PREDICTIONS = DATA / "five-view-mesh-predictions.json"
TRUTH = DATA / "ast-face" / "registered.f32"
REALDENSE_SELECTION = DATA / "skullptor-normal-estimator" / "endpoint-constrained-alar-warp.json"


def main() -> None:
    sigma = float(json.loads(REALDENSE_SELECTION.read_text(encoding="utf-8"))["selected"]["sigmaIod"])
    scale_tag = f"sigma-{int(round(sigma * 100)):03d}"
    result_path = DATA / "dense-benchmark" / f"ast-endpoint-constrained-alar-warp-{scale_tag}.json"
    out = ROOT / "outputs" / f"ast-endpoint-constrained-alar-warp-{scale_tag}-comparison.png"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))["astFace"]
    previous_by = {int(r["subject"]): r for r in previous["rows"]}
    predictions = json.loads(PREDICTIONS.read_text(encoding="utf-8"))["rows"]
    fs_by = {int(r["subject"]): r for r in predictions}
    truth_all = np.fromfile(TRUTH, dtype="<f4").reshape(-1, 468, 3)
    _, faces = canonical_fs()
    deltas = [(r["endpointConstrainedRbf"]["whole468MeanErrorMm"] -
               r["previousGaussianWarp"]["whole468MeanErrorMm"], int(r["subject"]))
              for r in result["rows"]]
    subject = sorted(deltas)[len(deltas) // 2][1]
    row = next(r for r in result["rows"] if int(r["subject"]) == subject)
    old = previous_by[subject]
    gt = np.asarray(truth_all[subject], dtype=np.float64)
    raw = np.asarray(fs_by[subject]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
    old_vertices, _ = read_ply(DATA / old["mesh"])
    new_vertices, _ = read_ply(DATA / row["meshPly"])
    align = lambda mesh: rigid_align_seven(mesh, gt)
    meshes = [gt, align(raw), align(old_vertices), align(new_vertices)]
    errors = [None] + [np.linalg.norm(mesh - gt, axis=1) * 10.0 for mesh in meshes[1:]]
    titles = ["Registered 3D ground truth", "Face Studio",
              "Previous unconstrained warp", "Endpoint-constrained RBF"]

    # AST export axes are horizontal=x, vertical=y, depth=z. Present depth as
    # the middle plotting axis and vertical as z for a readable facial view.
    plot = lambda points: points[:, [0, 2, 1]]
    plot_meshes = [plot(mesh) for mesh in meshes]
    all_points = np.concatenate(plot_meshes)
    lo, hi = all_points.min(axis=0), all_points.max(axis=0)
    center = (lo + hi) / 2.0
    radius = max(float((hi - lo).max()) / 2.0, 1e-4)
    cmap = plt.get_cmap("magma")
    artist = None
    fig = plt.figure(figsize=(17, 4.8))
    for i, (title, mesh, err) in enumerate(zip(titles, plot_meshes, errors), start=1):
        ax = fig.add_subplot(1, 4, i, projection="3d")
        if err is None:
            colors = np.tile(np.array([[.66, .71, .77, 1.0]]), (len(faces), 1))
        else:
            colors = cmap(np.clip(err[faces].mean(axis=1), 0, 10) / 10)
            artist = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 10))
        ax.add_collection3d(Poly3DCollection(mesh[faces], facecolors=colors,
                                             edgecolors=(0, 0, 0, .10), linewidths=.12))
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.view_init(elev=4, azim=-90)
        ax.set_title(title if err is None else f"{title}\n468-point mean {err.mean():.3f} mm")
    if artist is not None:
        fig.subplots_adjust(left=.015, right=.90, bottom=.02, top=.78, wspace=.005)
        cax = fig.add_axes([.925, .20, .018, .56])
        fig.colorbar(artist, cax=cax).set_label("Per-vertex error after 7-point rigid alignment (mm)")
    fig.suptitle(f"AST-Face subject {subject}: endpoint-constrained warp vs. previous warp\n"
                 "Same five input views and same UVFaceFusion ratio target; no scale fitting", fontsize=12)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=190, facecolor="white")
    plt.close(fig)
    print(json.dumps({"output": str(out), "subject": subject,
                      "wholeErrorDeltaMm": float(dict((s, d) for d, s in deltas)[subject]),
                      "previousNose12Mm": float(old["hybrid"]["nose12MeanErrorMm"]),
                      "constrainedNose12Mm": float(row["endpointConstrainedRbf"]["nose12MeanErrorMm"])}, indent=2))


if __name__ == "__main__":
    main()

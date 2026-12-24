"""Check local triangle quality after the learned canonical alpha-field blend."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiment_sheap_vertex_blend import error, graph_smooth, load_rows
from score_dense_benchmark import measure


def triangle_quality(vertices: np.ndarray, faces: np.ndarray, baseline_normals: np.ndarray | None = None):
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(twice_area[:, None], 1e-15)
    result = {"degenerate_triangles": int((twice_area < 1e-10).sum()),
              "area_mm2_quantiles_p01_p05_p50_p95_p99": np.quantile(twice_area / 2,
                                                                      [.01, .05, .5, .95, .99]).tolist()}
    if baseline_normals is not None:
        cosine = np.einsum("ij,ij->i", normals, baseline_normals)
        result.update({"normal_cosine_p01_p05_median": np.quantile(cosine, [.01, .05, .5]).tolist(),
                       "orientation_flipped_triangles": int((cosine < 0).sum()),
                       "large_normal_change_over_90deg": int((cosine < 0).sum())})
    return twice_area / 2, normals, result


def main():
    rows, faces, anchors, ratio_rows = load_rows()
    alpha = np.asarray(json.loads(Path("research-data/sheap-uvfacefusion-vertex-blend.json").read_text(
        encoding="utf-8"))["canonical_vertex_alpha"], dtype=np.float64)
    alpha_fields = {"global_alpha_0_25": np.full_like(alpha, .25),
                    "learned_vertex_alpha": alpha,
                    "smoothed_vertex_alpha_0_25_1": graph_smooth(alpha, faces, .25, 1),
                    "smoothed_vertex_alpha_0_25_3": graph_smooth(alpha, faces, .25, 3),
                    "shrunk_vertex_alpha_1": .25 + (alpha - .25) / 2}
    records = []
    for row in rows["validation"]:
        baseline = row["fusion"]
        base_area, base_normals, base = triangle_quality(baseline, faces)
        subject_row = {"subject": row["subject"], "baseline_surface_mm": error(baseline, row["target"]),
                       "method": {}}
        truth_ratio = float(ratio_rows[row["subject"]]["ratio"])
        for name, field in alpha_fields.items():
            mesh = baseline + field[:, None] * (row["prior"] - baseline)
            area, _, quality = triangle_quality(mesh, faces, base_normals)
            ratio = float(measure(mesh, anchors)[0])
            subject_row["method"][name] = {
                "surface_mm": error(mesh, row["target"]),
                "ratio_mape_percent": abs(ratio / truth_ratio - 1) * 100,
                **quality,
                "area_ratio_p01_p05_p50_p95_p99": np.quantile(area / base_area,
                                                               [.01, .05, .5, .95, .99]).tolist(),
                "triangles_area_ratio_below_0_1": int((area / base_area < .1).sum()),
                "triangles_area_ratio_above_10": int((area / base_area > 10).sum())}
        records.append(subject_row)
        print(f"audited subject {row['subject']}/{len(rows['validation'])}", flush=True)
    summary = {}
    for method in alpha_fields:
        surfaces = np.asarray([r["method"][method]["surface_mm"] for r in records])
        ratios = np.asarray([r["method"][method]["ratio_mape_percent"] for r in records])
        summary[method] = {
            "mean_surface_mm": float(surfaces.mean()), "mean_ratio_mape_percent": float(ratios.mean()),
            "orientation_flipped_triangles_total": int(sum(r["method"][method]["orientation_flipped_triangles"] for r in records)),
            "orientation_flipped_triangles_per_subject": [r["method"][method]["orientation_flipped_triangles"] for r in records],
            "degenerate_triangles_total": int(sum(r["method"][method]["degenerate_triangles"] for r in records)),
            "area_ratio_quantile_means": np.mean(np.asarray([r["method"][method]["area_ratio_p01_p05_p50_p95_p99"]
                                                             for r in records]), axis=0).tolist(),
            "triangles_area_ratio_below_0_1_total": int(sum(r["method"][method]["triangles_area_ratio_below_0_1"] for r in records)),
            "triangles_area_ratio_above_10_total": int(sum(r["method"][method]["triangles_area_ratio_above_10"] for r in records)),
            "surface_delta_vs_global_alpha_0_25_mm": float((surfaces - np.asarray([
                r["method"]["global_alpha_0_25"]["surface_mm"] for r in records])).mean()),
            "ratio_delta_vs_global_alpha_0_25_pp": float((ratios - np.asarray([
                r["method"]["global_alpha_0_25"]["ratio_mape_percent"] for r in records])).mean())}
    report = {"dataset": "RealDenseFace-Ava256 held-out validation", "subjects": len(records),
              "mesh_topology_vertices": int(np.max(faces) + 1), "triangles": int(len(faces)),
              "metrics": "Triangle areas are compared before similarity alignment; orientation is compared with each raw UVFaceFusion subject mesh.",
              "summary": summary, "per_subject": records}
    output = Path("research-data/sheap-uvfacefusion-vertex-mesh-quality.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()

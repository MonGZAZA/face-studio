"""Blend a scan-trained SHeaP FLAME prior into matched UVFaceFusion meshes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_ply_io import read_ply
from run_sheap_ratio import mica_readout
from score_dense_benchmark import barycentric, reference_anchors
from run_mica_multiface import MICA_CHECKPOINT_SHA256, file_hash


def similarity(prediction, target):
    x, y = np.asarray(prediction, dtype=np.float64), np.asarray(target, dtype=np.float64)
    xc, yc = x.mean(0), y.mean(0)
    xx, yy = x - xc, y - yc
    u, singular, vt = np.linalg.svd(xx.T @ yy)
    sign = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        sign[-1] = -1
    rotation = u @ np.diag(sign) @ vt
    scale = float(np.sum(singular * sign) / np.sum(xx * xx))
    return scale * x @ rotation + yc - scale * xc @ rotation


def vertex_errors(prediction, target):
    aligned = similarity(prediction, target)
    # UVFaceFusion and the transferred scan both use millimetres after the
    # similarity alignment has matched their canonical/dataset scales.
    return np.linalg.norm(aligned - target, axis=1)


def summarize(records, alphas, key):
    return {str(alpha): float(np.mean([row[key][alpha]["mean_mm"] for row in records])) for alpha in alphas}


def bootstrap_delta(candidate, baseline, seed):
    delta = np.asarray(candidate) - np.asarray(baseline)
    rng = np.random.default_rng(seed)
    draw = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(1)
    return {"candidate_minus_baseline_pp_or_mm": float(delta.mean()),
            "subject_bootstrap_95_ci": [float(np.quantile(draw, .025)), float(np.quantile(draw, .975))],
            "subjects_improved": int((delta < 0).sum()), "subjects_worsened": int((delta > 0).sum())}


def nearest_uv_edge(point, triangles):
    best_distance, best_face, best_weights = np.inf, None, None
    for left, right, weight_layout in ((0, 1, 0), (1, 2, 1), (2, 0, 2)):
        start, vector = triangles[:, left], triangles[:, right] - triangles[:, left]
        denominator = np.maximum(np.einsum("ij,ij->i", vector, vector), 1e-15)
        amount = np.clip(np.einsum("ij,ij->i", point - start, vector) / denominator, 0, 1)
        projected = start + amount[:, None] * vector
        distances = np.linalg.norm(projected - point, axis=1)
        face = int(np.argmin(distances))
        if distances[face] < best_distance:
            weights = np.zeros(3)
            if weight_layout == 0:
                weights[0], weights[1] = 1 - amount[face], amount[face]
            elif weight_layout == 1:
                weights[1], weights[2] = 1 - amount[face], amount[face]
            else:
                weights[2], weights[0] = 1 - amount[face], amount[face]
            best_distance, best_face, best_weights = float(distances[face]), face, weights
    return best_face, best_weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer-only", action="store_true",
                        help="Build and save the frozen cross-topology map without scoring meshes")
    args = parser.parse_args()
    data = Path("research-data")
    uv_asset = data / "UVFaceFusion" / "assets"
    template, uv_faces = read_ply(uv_asset / "canonical_mesh_flame.ply")
    uvs = np.load(uv_asset / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, uv_faces, uvs)
    if len(template) != 6986 or len(uvs) != len(template):
        raise ValueError("Unexpected UVFaceFusion canonical topology")

    mica_path = data / "dense-weights" / "mica.tar"
    if file_hash(mica_path) != MICA_CHECKPOINT_SHA256:
        raise ValueError("Unexpected MICA FLAME decoder checkpoint")
    numpy_globals = [(np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
                     np.ndarray, np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType,
                     np.dtypes.Int64DType, np.dtypes.Int32DType]
    with torch.serialization.safe_globals(numpy_globals):
        flame = torch.load(mica_path, map_location="cpu", weights_only=True)["flameModel"]
    coarse = flame["generator.v_template"].float().numpy()
    coarse_faces = flame["generator.faces_tensor"].numpy().astype(np.int64)
    obj_path = data / "pixel3dmm" / "assets" / "head_template.obj"
    texcoords, vertex_faces, tex_faces = [], [], []
    for line in obj_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("vt "):
            texcoords.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            corners = [[int(k) - 1 for k in value.split("/")[:2]] for value in line.split()[1:]]
            vertex_faces.append([corner[0] for corner in corners])
            tex_faces.append([corner[1] for corner in corners])
    coarse_uv = np.asarray(texcoords, dtype=np.float64)
    coarse_uv[:, 1] = 1 - coarse_uv[:, 1]
    vertex_faces = np.asarray(vertex_faces, dtype=np.int64)
    tex_faces = np.asarray(tex_faces, dtype=np.int64)
    if len(vertex_faces) != len(coarse_faces) or not np.array_equal(np.sort(vertex_faces, axis=1),
                                                                     np.sort(coarse_faces, axis=1)):
        raise ValueError("Pixel3DMM UV faces do not match the MICA FLAME topology")
    coarse_basis = flame["generator.shapedirs"][:, :, :300].float().numpy()

    def fit_affine(source, target):
        coefficients = np.linalg.lstsq(np.column_stack((source, np.ones(len(source)))), target, rcond=None)[0]
        return coefficients[:3], coefficients[3]

    # Match dense UV vertices into the FLAME UV atlas. Iterate the seam choice
    # and global template map: both assets share semantic UVs but use different
    # mesh densities and coordinate conventions.
    candidates_by_vertex = []
    uv_triangles = coarse_uv[tex_faces]
    uv_edge_fallbacks = 0
    for point in uvs:
        found, weights = barycentric(point, uv_triangles)
        if not len(found):
            face, weight = nearest_uv_edge(point, uv_triangles)
            found, weights = np.asarray([face]), weight[None]
            uv_edge_fallbacks += 1
        candidates_by_vertex.append((vertex_faces[found], weights))
    coarse_ids = np.stack([faces[0] for faces, _ in candidates_by_vertex])
    bary = np.stack([weights[0] for _, weights in candidates_by_vertex])
    affine, offset = fit_affine(np.einsum("ij,ijk->ik", bary, coarse[coarse_ids]), template)
    for _ in range(3):
        transformed = coarse @ affine + offset
        selected_faces, selected_weights = [], []
        for dense_point, (faces, weights) in zip(template, candidates_by_vertex, strict=True):
            points = np.einsum("ij,ijk->ik", weights, transformed[faces])
            choice = int(np.argmin(np.linalg.norm(points - dense_point, axis=1)))
            selected_faces.append(faces[choice]); selected_weights.append(weights[choice])
        coarse_ids, bary = np.asarray(selected_faces), np.asarray(selected_weights)
        source_points = np.einsum("ij,ijk->ik", bary, coarse[coarse_ids])
        affine, offset = fit_affine(source_points, template)
    transformed_coarse = coarse @ affine + offset
    mapping_points = np.einsum("ij,ijk->ik", bary, transformed_coarse[coarse_ids])
    mapping_error = np.linalg.norm(mapping_points - template, axis=1)
    np.savez_compressed(data / "sheap-uvfacefusion-transfer.npz", coarse_ids=coarse_ids,
                        barycentric=bary, affine=affine, offset=offset, dense_template=template)
    if args.transfer_only:
        print(json.dumps({"transfer": str(data / "sheap-uvfacefusion-transfer.npz"),
                          "vertices": len(coarse_ids), "uv_edge_fallback_vertices": uv_edge_fallbacks,
                          "canonical_error_mean_mm": float(mapping_error.mean() * 1000),
                          "canonical_error_p99_mm": float(np.quantile(mapping_error, .99) * 1000)}, indent=2))
        return

    code_data = json.loads((data / "sheap-realdenseface-shape-codes.json").read_text(encoding="utf-8"))
    calibration = json.loads((data / "sheap-realdenseface-shape-calibration.json").read_text(encoding="utf-8"))
    train_oof = calibration["training"]["ridge_oof_shape_codes"]
    val_corrected = calibration["official_validation"]["predictions"]
    alphas = np.linspace(0, 1, 21).tolist()
    results = {}

    for split in ("train", "validation"):
        capture = data / f"realdenseface-av256-{split}"
        target_ratio_rows = json.loads((capture / "reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
        uvroot = data / "dense-benchmark" / "uvfacefusion" / f"realdenseface-av256-{split}-all" / "subjects"
        by_alpha = {alpha: [] for alpha in alphas}
        rows = []
        for n, row in enumerate(code_data["splits"][split], 1):
            sid = row["subject"]
            shape_code = np.asarray(train_oof[sid] if split == "train" else
                                    val_corrected[sid]["ridge_shape_code"], dtype=np.float64)
            coarse_pred = coarse + np.einsum("vcs,s->vc", coarse_basis, shape_code)
            coarse_pred_dense = coarse_pred @ affine + offset
            predicted_projection = np.einsum("ij,ijk->ik", bary, coarse_pred_dense[coarse_ids])
            # Rebase transferred identity displacements onto the destination
            # canonical mesh. This cancels the known nonrigid template mismatch
            # while preserving subject-specific FLAME shape variation.
            base_projection = np.einsum("ij,ijk->ik", bary, transformed_coarse[coarse_ids])
            prior = template + (predicted_projection - base_projection)
            uv_pred, pred_faces = read_ply(uvroot / sid / "result.ply")
            if pred_faces.shape != uv_faces.shape or not np.array_equal(pred_faces, uv_faces):
                raise ValueError(f"UVFaceFusion topology mismatch for {split}/{sid}")
            source_path = data / "RealDenseFace-Ava256" / "registrations" / f"{row['source_subject']}.npz"
            with np.load(source_path) as registration:
                frame_ids = np.asarray(registration["frame_ids"]).astype(str)
                match = np.flatnonzero(frame_ids == str(row["source_frame"]))
                if len(match) != 1:
                    raise ValueError(f"Expected one registered frame for {row['source_subject']}")
                scan_coarse = np.asarray(registration["vertices_world"][int(match[0])], dtype=np.float64)
            scan_dense = np.einsum("ij,ijk->ik", bary, scan_coarse[coarse_ids])
            truth_ratio = float(target_ratio_rows[sid]["ratio"])
            subject_record = {"subject": sid, "source_subject": row["source_subject"], "alpha": {}}
            for alpha in alphas:
                blended = uv_pred + alpha * (prior - uv_pred)
                errors = vertex_errors(blended, scan_dense)
                points = np.stack([np.asarray(a["weights"]) @ blended[a["face"]] for a in anchors])
                ratio = np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3])
                mape = abs(ratio / truth_ratio - 1) * 100
                metric = {"mean_mm": float(errors.mean()), "median_mm": float(np.median(errors)),
                          "p90_mm": float(np.quantile(errors, .9)), "ratio_mape_percent": float(mape),
                          "ratio": float(ratio), "truth_ratio": float(truth_ratio)}
                by_alpha[alpha].append(metric)
                subject_record["alpha"][str(alpha)] = metric
            rows.append(subject_record)
            print(f"scored {split} subject {sid}/{len(code_data['splits'][split])}", flush=True)
        mean_surface_by_alpha = {alpha: float(np.mean([r["mean_mm"] for r in metrics]))
                                 for alpha, metrics in by_alpha.items()}
        mean_ratio_by_alpha = {alpha: float(np.mean([r["ratio_mape_percent"] for r in metrics]))
                               for alpha, metrics in by_alpha.items()}
        results[split] = {"subjects": len(rows), "surface_mean_mm_by_alpha": mean_surface_by_alpha,
                          "ratio_mape_percent_by_alpha": mean_ratio_by_alpha, "per_subject": rows}

    selected_alpha = min(alphas, key=lambda a: results["train"]["surface_mean_mm_by_alpha"][a])
    alpha_key = str(selected_alpha)
    validation_rows = results["validation"]["per_subject"]
    raw_surface = [r["alpha"]["0.0"]["mean_mm"] for r in validation_rows]
    corrected_surface = [r["alpha"][alpha_key]["mean_mm"] for r in validation_rows]
    raw_ratio = [r["alpha"]["0.0"]["ratio_mape_percent"] for r in validation_rows]
    corrected_ratio = [r["alpha"][alpha_key]["ratio_mape_percent"] for r in validation_rows]
    report = {"method": "Train-selected global blend of UVFaceFusion dense reconstruction with calibrated SHeaP identity shape prior",
              "surface_alignment": "per-subject similarity alignment over corresponding 6986 dense UV vertices",
              "coarse_to_dense_transfer": {"method": "Pixel3DMM FLAME UV triangle barycentric transfer, fitted global affine coordinate map, then rebase identity displacement onto the UVFaceFusion canonical mesh",
                                           "mean_mm": float(mapping_error.mean() * 1000),
                                           "median_mm": float(np.median(mapping_error) * 1000),
                                           "p99_mm": float(np.quantile(mapping_error, .99) * 1000),
                                           "affine_determinant": float(np.linalg.det(affine)),
                                           "uv_edge_fallback_vertices": uv_edge_fallbacks},
              "selected_alpha_by_train_surface_mean_error": float(selected_alpha),
              "training": results["train"], "validation": results["validation"],
              "validation_selected_alpha": {"surface_mean_mm": float(np.mean(corrected_surface)),
                   "baseline_surface_mean_mm": float(np.mean(raw_surface)),
                   "paired_surface_delta_mm": bootstrap_delta(corrected_surface, raw_surface, 20270105),
                   "ratio_mape_percent": float(np.mean(corrected_ratio)),
                   "baseline_ratio_mape_percent": float(np.mean(raw_ratio)),
                   "paired_ratio_delta_pp": bootstrap_delta(corrected_ratio, raw_ratio, 20270106)},
              "caveat": "Uses the same RealDenseFace training identities for scan-supervised SHeaP calibration and blend-weight selection; validation is subject-disjoint. Results apply to this calibrated studio domain and do not establish phone transfer or product accuracy."}
    output = data / "sheap-uvfacefusion-surface-blend.json"
    output.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "mapping_error": report["coarse_to_dense_transfer"],
                      "selected_alpha": report["selected_alpha_by_train_surface_mean_error"],
                      "validation": report["validation_selected_alpha"]}, indent=2))


if __name__ == "__main__":
    main()

"""Transfer the frozen RealDenseFace SHeaP/UVFaceFusion blend to 3dMDLab."""
from __future__ import annotations

import json
from pathlib import Path
import pickle
import runpy

import numpy as np
import torch

from dense_ply_io import read_ply
from fit_sheap_shape_calibration import fit_predict
from run_mica_multiface import MICA_CHECKPOINT_SHA256, preparation
from run_sheap_ratio import CHECKPOINT_SHA256, crop_view, file_hash
from score_3dmdlab_surface import read_obj, surface_error, transform_mesh
from score_dense_benchmark import measure, reference_anchors
from experiment_sheap_vertex_blend import fit_alpha, load_rows


def subject_summary(rows, key):
    subjects = sorted({row["subject"] for row in rows})
    values = np.asarray([np.mean([row[key] for row in rows if row["subject"] == sid]) for sid in subjects])
    rng = np.random.default_rng(20270107)
    bootstrap = values[rng.integers(0, len(values), size=(20000, len(values)))].mean(axis=1)
    return {"subjects": len(subjects), "mean": float(values.mean()), "median": float(np.median(values)),
            "subject_bootstrap_95_ci": [float(np.quantile(bootstrap, .025)),
                                        float(np.quantile(bootstrap, .975))]}


def paired_subject_delta(rows, baseline_key, candidate_key, seed):
    subjects = sorted({row["subject"] for row in rows})
    delta = np.asarray([np.mean([row[candidate_key] - row[baseline_key]
                                for row in rows if row["subject"] == sid]) for sid in subjects])
    rng = np.random.default_rng(seed)
    bootstrap = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
    return {"candidate_minus_baseline": float(delta.mean()),
            "subject_bootstrap_95_ci": [float(np.quantile(bootstrap, .025)),
                                        float(np.quantile(bootstrap, .975))],
            "subjects_improved": int((delta < 0).sum()), "subjects_worsened": int((delta > 0).sum())}


def main() -> None:
    data = Path("research-data")
    cohort = data / "3dmdlab-real"
    manifest = json.loads((cohort / "input-manifest.json").read_text(encoding="utf-8"))
    refs = json.loads((cohort / "reference-ratios.json").read_text(encoding="utf-8"))["rows"]
    ref_by_capture = {row["capture_key"]: row for row in refs}
    if len(manifest["rows"]) != 4 or manifest["view_count"] != 2:
        raise ValueError("Expected four independent 3dMDLab subjects with two photos each")

    shape_data = json.loads((data / "sheap-realdenseface-shape-codes.json").read_text(encoding="utf-8"))
    train_rows = shape_data["splits"]["train"]
    x_train = np.asarray([row["mean_shape_code"] for row in train_rows], dtype=np.float64)
    y_train = np.asarray([row["aligned_scan_shape_code"] for row in train_rows], dtype=np.float64)
    calibration = json.loads((data / "sheap-realdenseface-shape-calibration.json").read_text(encoding="utf-8"))
    alpha = float(calibration["training"]["selected_alpha_final"])

    sheap = data / "SHeaP"
    checkpoint = data / "dense-weights" / "sheap-paper.pt"
    if file_hash(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Unexpected SHeaP checkpoint")
    model = torch.jit.load(str(checkpoint), map_location="cuda" if torch.cuda.is_available() else "cpu").eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crops = runpy.run_path(str(sheap / "sheap" / "eval_utils.py"))
    detector, _ = preparation(data, data / "multiface-pilot")
    external_codes = []
    for row in manifest["rows"]:
        images = torch.stack([crop_view(cohort / photo["image"], detector,
                                        crops["add_pct_to_bbox"], crops["resize_to_max_size"])
                             for photo in row["photos"]])
        with torch.inference_mode():
            predicted = model(images.to(device))["shape_from_facenet"].float().cpu().numpy()
        external_codes.append(predicted.mean(axis=0))
        print(f"inferred 3dMDLab subject {row['subject']}/4", flush=True)
    external_codes = np.asarray(external_codes, dtype=np.float64)
    corrected_codes = fit_predict(x_train, y_train, external_codes, alpha)

    mica_path = data / "dense-weights" / "mica.tar"
    if file_hash(mica_path) != MICA_CHECKPOINT_SHA256:
        raise ValueError("Unexpected MICA decoder checkpoint")
    ng = [(np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray,
          np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType,
          np.dtypes.Int64DType, np.dtypes.Int32DType]
    with torch.serialization.safe_globals(ng):
        flame = torch.load(mica_path, map_location="cpu", weights_only=True)["flameModel"]
    coarse = flame["generator.v_template"].float().numpy()
    basis = flame["generator.shapedirs"][:, :, :300].float().numpy()
    transfer = np.load(data / "sheap-uvfacefusion-transfer.npz", allow_pickle=False)
    coarse_ids, bary = transfer["coarse_ids"], transfer["barycentric"]
    affine, offset, dense_template = transfer["affine"], transfer["offset"], transfer["dense_template"]
    dense_mesh, dense_faces = read_ply(data / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    if not np.allclose(dense_mesh, dense_template):
        raise ValueError("Frozen UV transfer canonical template changed")
    anchors = reference_anchors(dense_template, dense_faces,
                                np.load(data / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy"))
    lsfm_path = Path("research/external/itwmm/evaluation/lsfm_lms_indexes.pkl")
    with lsfm_path.open("rb") as stream:
        lsfm_indices = np.asarray(pickle.load(stream), dtype=np.int64)
    blend_alpha = 0.25
    vertex_alpha = np.asarray(json.loads((data / "sheap-uvfacefusion-vertex-blend.json").read_text(
        encoding="utf-8"))["canonical_vertex_alpha"], dtype=np.float64)
    train_rows, _, _, _ = load_rows()
    regularized_alphas = {f"shrink{shrink}": fit_alpha(train_rows["train"], float(shrink), 0., 0, dense_faces)
                          for shrink in (1, 4, 16)}
    if vertex_alpha.shape != (len(dense_mesh),):
        raise ValueError("Learned canonical alpha field topology does not match UVFaceFusion")
    records = []

    for row, code in zip(manifest["rows"], corrected_codes, strict=True):
        subject = int(row["subject"])
        coarse_pred = coarse + np.einsum("vcs,s->vc", basis, code)
        transformed_pred = coarse_pred @ affine + offset
        transformed_base = coarse @ affine + offset
        pred_projection = np.einsum("ij,ijk->ik", bary, transformed_pred[coarse_ids])
        base_projection = np.einsum("ij,ijk->ik", bary, transformed_base[coarse_ids])
        prior = dense_template + pred_projection - base_projection
        fusion, faces = read_ply(data / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all" /
                                 "subjects" / str(subject) / "result.ply")
        if faces.shape != dense_faces.shape or not np.array_equal(faces, dense_faces):
            raise ValueError(f"Unexpected UVFaceFusion topology for 3dMDLab subject {subject}")
        blend = fusion + blend_alpha * (prior - fusion)
        vertex_blend = fusion + vertex_alpha[:, None] * (prior - fusion)
        regularized_meshes = {name: fusion + field[:, None] * (prior - fusion)
                              for name, field in regularized_alphas.items()}
        _, base_anchors = measure(fusion, anchors)
        _, blend_anchors = measure(blend, anchors)
        _, vertex_anchors = measure(vertex_blend, anchors)
        regularized_anchors = {name: measure(mesh, anchors)[1]
                               for name, mesh in regularized_meshes.items()}
        refs_for_subject = [r for r in refs if int(r["subject"]) == subject]
        for ref in refs_for_subject:
            scan = read_obj(cohort / ref["scan"])
            scan_anchors = scan[lsfm_indices[np.asarray([31, 35, 39, 42])]]
            eye_span = float(np.linalg.norm(scan_anchors[2] - scan_anchors[3]))
            nose_center = scan_anchors[:2].mean(axis=0)
            base_aligned = transform_mesh(fusion, base_anchors, scan_anchors)
            blend_aligned = transform_mesh(blend, blend_anchors, scan_anchors)
            vertex_aligned = transform_mesh(vertex_blend, vertex_anchors, scan_anchors)
            regularized_aligned = {name: transform_mesh(mesh, regularized_anchors[name], scan_anchors)
                                   for name, mesh in regularized_meshes.items()}
            base_ratio = float(np.linalg.norm(base_anchors[0] - base_anchors[1]) /
                               np.linalg.norm(base_anchors[2] - base_anchors[3]))
            blend_ratio = float(np.linalg.norm(blend_anchors[0] - blend_anchors[1]) /
                                np.linalg.norm(blend_anchors[2] - blend_anchors[3]))
            vertex_ratio = float(np.linalg.norm(vertex_anchors[0] - vertex_anchors[1]) /
                                 np.linalg.norm(vertex_anchors[2] - vertex_anchors[3]))
            regularized_ratios = {name: float(np.linalg.norm(a[0] - a[1]) / np.linalg.norm(a[2] - a[3]))
                                  for name, a in regularized_anchors.items()}
            truth_ratio = float(ref["ratio"])
            base_error = surface_error(base_aligned, scan, nose_center, eye_span)
            blend_error = surface_error(blend_aligned, scan, nose_center, eye_span)
            vertex_error = surface_error(vertex_aligned, scan, nose_center, eye_span)
            row_record = {"subject": subject, "capture_key": ref["capture_key"],
                            "baseline_ratio_mape_percent": abs(base_ratio / truth_ratio - 1) * 100,
                            "blend_ratio_mape_percent": abs(blend_ratio / truth_ratio - 1) * 100,
                            "vertex_ratio_mape_percent": abs(vertex_ratio / truth_ratio - 1) * 100,
                            "baseline_surface": base_error, "blend_surface": blend_error,
                            "vertex_surface": vertex_error}
            for name in regularized_meshes:
                row_record[f"{name}_ratio_mape_percent"] = abs(regularized_ratios[name] / truth_ratio - 1) * 100
                row_record[f"{name}_surface"] = surface_error(regularized_aligned[name], scan, nose_center, eye_span)
            records.append(row_record)
        print(f"scored 3dMDLab subject {subject}/4", flush=True)

    base_ratio = subject_summary(records, "baseline_ratio_mape_percent")
    blend_ratio = subject_summary(records, "blend_ratio_mape_percent")
    vertex_ratio = subject_summary(records, "vertex_ratio_mape_percent")
    base_surface = subject_summary([{"subject": r["subject"], "value": r["baseline_surface"]["normalized_chamfer_mean_percent_iwd"]}
                                    for r in records], "value")
    blend_surface = subject_summary([{"subject": r["subject"], "value": r["blend_surface"]["normalized_chamfer_mean_percent_iwd"]}
                                     for r in records], "value")
    vertex_surface = subject_summary([{"subject": r["subject"], "value": r["vertex_surface"]["normalized_chamfer_mean_percent_iwd"]}
                                      for r in records], "value")
    output = {"dataset": "iBUG 3dMDLab real", "independent_subjects": 4, "scan_references": len(records),
              "frozen_blend_alpha": blend_alpha, "shape_ridge_alpha": alpha,
              "baseline_ratio_mape_percent": base_ratio, "blend_ratio_mape_percent": blend_ratio,
              "vertex_alpha_ratio_mape_percent": vertex_ratio,
              "baseline_surface_diagnostic": base_surface, "blend_surface_diagnostic": blend_surface,
              "vertex_alpha_surface_diagnostic": vertex_surface,
              "paired_ratio_delta_pp": paired_subject_delta(records, "baseline_ratio_mape_percent",
                                                              "blend_ratio_mape_percent", 20270109),
              "paired_surface_delta_percent_iwd": paired_subject_delta(
                  [{"subject": r["subject"],
                    "base": r["baseline_surface"]["normalized_chamfer_mean_percent_iwd"],
                    "candidate": r["blend_surface"]["normalized_chamfer_mean_percent_iwd"]}
                   for r in records], "base", "candidate", 20270110),
              "vertex_alpha_paired_ratio_delta_pp": paired_subject_delta(records, "baseline_ratio_mape_percent",
                                                                            "vertex_ratio_mape_percent", 20270114),
              "vertex_alpha_paired_surface_delta_percent_iwd": paired_subject_delta(
                  [{"subject": r["subject"],
                    "base": r["baseline_surface"]["normalized_chamfer_mean_percent_iwd"],
                    "candidate": r["vertex_surface"]["normalized_chamfer_mean_percent_iwd"]}
                   for r in records], "base", "candidate", 20270115),
              "regularization_transfer": {},
              "per_scan": records,
              "limitations": ["Only four independent scan subjects.",
                              "Only two images per subject are available; shape correction was trained on five-view means.",
                              "Four-anchor alignment and the local normalized surface diagnostic are not the official dense benchmark protocol.",
                              "This is external transfer evidence, not phone-photo validation."]}
    for index, name in enumerate(regularized_alphas):
        ratio_key = f"{name}_ratio_mape_percent"
        surface_key = f"{name}_surface"
        surface_summary = subject_summary([{"subject": r["subject"],
                                             "value": r[surface_key]["normalized_chamfer_mean_percent_iwd"]}
                                            for r in records], "value")
        output["regularization_transfer"][name] = {
            "ratio_mape_percent": subject_summary(records, ratio_key),
            "surface_diagnostic": surface_summary,
            "paired_surface_delta_vs_global_percent_iwd": paired_subject_delta(
                [{"subject": r["subject"], "base": r["blend_surface"]["normalized_chamfer_mean_percent_iwd"],
                  "candidate": r[surface_key]["normalized_chamfer_mean_percent_iwd"]} for r in records],
                "base", "candidate", 20270130 + index)}
    destination = data / "sheap-uvfacefusion-3dmdlab-transfer.json"
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(destination), "baseline_ratio_mape": base_ratio,
                      "blend_ratio_mape": blend_ratio, "baseline_surface": base_surface,
                      "blend_surface": blend_surface, "vertex_alpha_ratio_mape": vertex_ratio,
                      "vertex_alpha_surface": vertex_surface,
                      "regularization_transfer": output["regularization_transfer"],
                      "paired_ratio_delta_pp": output["paired_ratio_delta_pp"],
                      "paired_surface_delta_percent_iwd": output["paired_surface_delta_percent_iwd"]}, indent=2))


if __name__ == "__main__":
    main()

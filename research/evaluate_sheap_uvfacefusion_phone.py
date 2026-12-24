"""Apply the frozen SHeaP/UVFaceFusion blend to Pan Shot phone captures."""
from __future__ import annotations

import json
from pathlib import Path
import runpy

import numpy as np
import torch

from dense_ply_io import read_ply
from fit_sheap_shape_calibration import fit_predict
from run_mica_multiface import preparation
from run_sheap_ratio import CHECKPOINT_SHA256, crop_view, file_hash
from score_dense_benchmark import measure, reference_anchors


def paired_delta(candidate, baseline, seed):
    delta = np.asarray(candidate) - np.asarray(baseline, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draw = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
    return {"candidate_minus_baseline_pp": float(delta.mean()),
            "subject_bootstrap_95_ci_pp": [float(np.quantile(draw, .025)), float(np.quantile(draw, .975))],
            "subjects_improved": int((delta < 0).sum()), "subjects_worsened": int((delta > 0).sum())}


def main() -> None:
    data = Path("research-data")
    captures = ("pan-shot", "pan-shot-fresh", "pan-shot-final")
    shape_data = json.loads((data / "sheap-realdenseface-shape-codes.json").read_text(encoding="utf-8"))
    train_rows = shape_data["splits"]["train"]
    x_train = np.asarray([row["mean_shape_code"] for row in train_rows], dtype=np.float64)
    y_train = np.asarray([row["aligned_scan_shape_code"] for row in train_rows], dtype=np.float64)
    calibration = json.loads((data / "sheap-realdenseface-shape-calibration.json").read_text(encoding="utf-8"))
    alpha = float(calibration["training"]["selected_alpha_final"])

    checkpoint = data / "dense-weights" / "sheap-paper.pt"
    if file_hash(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Unexpected SHeaP checkpoint")
    model = torch.jit.load(str(checkpoint), map_location="cuda" if torch.cuda.is_available() else "cpu").eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crops = runpy.run_path(str(data / "SHeaP" / "sheap" / "eval_utils.py"))
    detector, _ = preparation(data, data / "multiface-pilot")

    mica_path = data / "dense-weights" / "mica.tar"
    from run_mica_multiface import MICA_CHECKPOINT_SHA256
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
    template, faces = read_ply(data / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv = np.load(data / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uv)
    blend_alpha = 0.25
    vertex_alpha = np.asarray(json.loads((data / "sheap-uvfacefusion-vertex-blend.json").read_text(
        encoding="utf-8"))["canonical_vertex_alpha"], dtype=np.float64)
    if vertex_alpha.shape != (len(template),):
        raise ValueError("Learned canonical alpha field topology mismatch")
    records = []
    failed = []
    interval_draws = {}
    vertex_interval_draws = {}

    for capture_name in captures:
        capture = data / capture_name
        manifest = json.loads((capture / "input-manifest.json").read_text(encoding="utf-8"))
        references = json.loads((capture / "shrinkage-results.json").read_text(encoding="utf-8"))["subjects"]
        prediction_root = data / "dense-benchmark" / "uvfacefusion" / f"{capture_name}-all" / "subjects"
        for row in manifest["rows"]:
            sid = str(row["subject"])
            ref = references[sid]["reference"]
            if "ratio" not in ref:
                failed.append({"capture": capture_name, "subject": sid, "reason": "reference excluded"})
                continue
            image_paths = [capture / "captures" / sid / f"{view}.png" for view in range(manifest["view_count"])]
            if any(not path.is_file() for path in image_paths):
                failed.append({"capture": capture_name, "subject": sid, "reason": "missing staged image"})
                continue
            expected = [photo["sha256"] for photo in row["photos"]]
            if [file_hash(path) for path in image_paths] != expected:
                raise ValueError(f"Pan Shot photo hash mismatch for {capture_name}/{sid}")
            try:
                images = torch.stack([crop_view(path, detector, crops["add_pct_to_bbox"],
                                                crops["resize_to_max_size"]) for path in image_paths])
            except ValueError as error:
                failed.append({"capture": capture_name, "subject": sid, "reason": str(error)})
                continue
            with torch.inference_mode():
                codes = model(images.to(device))["shape_from_facenet"].float().cpu().numpy()
            corrected = fit_predict(x_train, y_train, codes.mean(axis=0, keepdims=True), alpha)[0]
            coarse_pred = coarse + np.einsum("vcs,s->vc", basis, corrected)
            transformed_pred = coarse_pred @ affine + offset
            transformed_base = coarse @ affine + offset
            predicted_projection = np.einsum("ij,ijk->ik", bary, transformed_pred[coarse_ids])
            base_projection = np.einsum("ij,ijk->ik", bary, transformed_base[coarse_ids])
            prior = dense_template + predicted_projection - base_projection
            mesh_path = prediction_root / sid / "result.ply"
            if not mesh_path.is_file():
                failed.append({"capture": capture_name, "subject": sid, "reason": "UVFaceFusion mesh unavailable"})
                continue
            fusion, actual_faces = read_ply(mesh_path)
            if actual_faces.shape != faces.shape or not np.array_equal(actual_faces, faces):
                raise ValueError(f"Unexpected UVFaceFusion topology for {capture_name}/{sid}")
            blend = fusion + blend_alpha * (prior - fusion)
            vertex_blend = fusion + vertex_alpha[:, None] * (prior - fusion)
            base_ratio = float(measure(fusion, anchors)[0])
            blend_ratio = float(measure(blend, anchors)[0])
            vertex_ratio = float(measure(vertex_blend, anchors)[0])
            truth = float(ref["ratio"])
            interval = np.asarray(ref.get("ratio_interval", [truth, truth]), dtype=np.float64)
            record = {"capture": capture_name, "subject": sid, "truth_ratio": truth,
                      "truth_interval": interval.tolist(), "baseline_ratio": base_ratio,
                      "blend_ratio": blend_ratio, "vertex_alpha_ratio": vertex_ratio,
                      "baseline_mape_percent": abs(base_ratio / truth - 1) * 100,
                      "blend_mape_percent": abs(blend_ratio / truth - 1) * 100,
                      "vertex_alpha_mape_percent": abs(vertex_ratio / truth - 1) * 100,
                      "baseline_interval_min_percent": float(np.min(np.abs(base_ratio / interval - 1)) * 100),
                      "baseline_interval_max_percent": float(np.max(np.abs(base_ratio / interval - 1)) * 100),
                      "blend_interval_min_percent": float(np.min(np.abs(blend_ratio / interval - 1)) * 100),
                      "blend_interval_max_percent": float(np.max(np.abs(blend_ratio / interval - 1)) * 100)}
            records.append(record)
            rng = np.random.default_rng(20270111 + int(sid))
            if interval[0] == interval[1]:
                sampled_truth = np.full(10000, truth)
            else:
                sampled_truth = rng.uniform(interval[0], interval[1], 10000)
            interval_draws[(capture_name, sid)] = (
                np.abs(blend_ratio / sampled_truth - 1) * 100 -
                np.abs(base_ratio / sampled_truth - 1) * 100)
            vertex_interval_draws[(capture_name, sid)] = (
                np.abs(vertex_ratio / sampled_truth - 1) * 100 -
                np.abs(base_ratio / sampled_truth - 1) * 100)
            # Exact extrema of paired MAPE difference over the allowed reference
            # interval occur at an interval endpoint or at either prediction,
            # where one absolute-error term changes slope.
            candidates = [float(interval[0]), float(interval[1])]
            candidates += [value for value in (base_ratio, blend_ratio)
                           if interval[0] <= value <= interval[1]]
            deltas = [100 * (abs(blend_ratio / value - 1) -
                             abs(base_ratio / value - 1)) for value in candidates]
            record["paired_mape_delta_interval_bounds_pp"] = [float(min(deltas)), float(max(deltas))]
            vertex_candidates = [float(interval[0]), float(interval[1])]
            vertex_candidates += [value for value in (base_ratio, vertex_ratio)
                                  if interval[0] <= value <= interval[1]]
            vertex_deltas = [100 * (abs(vertex_ratio / value - 1) -
                                    abs(base_ratio / value - 1)) for value in vertex_candidates]
            record["vertex_alpha_paired_mape_delta_interval_bounds_pp"] = [float(min(vertex_deltas)),
                                                                           float(max(vertex_deltas))]
            print(f"scored phone subject {capture_name}/{sid}", flush=True)

    if not records:
        raise SystemExit("No phone subjects had both SHeaP and UVFaceFusion outputs")
    base = np.asarray([r["baseline_mape_percent"] for r in records])
    candidate = np.asarray([r["blend_mape_percent"] for r in records])
    vertex_candidate = np.asarray([r["vertex_alpha_mape_percent"] for r in records])
    interval_delta_matrix = np.stack([interval_draws[(r["capture"], r["subject"])] for r in records])
    rng = np.random.default_rng(20270113)
    subject_indices = rng.integers(0, len(records), size=(20000, len(records)))
    interval_indices = rng.integers(0, interval_delta_matrix.shape[1], size=(20000, len(records)))
    interval_bootstrap = interval_delta_matrix[subject_indices, interval_indices].mean(axis=1)
    vertex_interval_delta_matrix = np.stack([vertex_interval_draws[(r["capture"], r["subject"])] for r in records])
    vertex_interval_bootstrap = vertex_interval_delta_matrix[subject_indices, interval_indices].mean(axis=1)
    lower_deltas = np.asarray([r["paired_mape_delta_interval_bounds_pp"][0] for r in records])
    upper_deltas = np.asarray([r["paired_mape_delta_interval_bounds_pp"][1] for r in records])
    vertex_lower = np.asarray([r["vertex_alpha_paired_mape_delta_interval_bounds_pp"][0] for r in records])
    vertex_upper = np.asarray([r["vertex_alpha_paired_mape_delta_interval_bounds_pp"][1] for r in records])
    report = {"dataset": "Pan Shot phone photos", "captures": list(captures),
              "independent_subjects": len(records), "frozen_blend_alpha": blend_alpha,
              "shape_ridge_alpha": alpha,
              "nominal_ratio_mape": {"baseline": float(base.mean()), "blend": float(candidate.mean()),
                  "paired_delta_pp": paired_delta(candidate, base, 20270112)},
              "reference_interval_sensitivity": {
                  "method": "uniform reference sampling within each subject interval; same sampled truth for both methods",
                  "mean_delta_pp": float(interval_delta_matrix.mean()),
                  "paired_subject_and_reference_sampling_95_ci_pp": [
                      float(np.quantile(interval_bootstrap, .025)),
                      float(np.quantile(interval_bootstrap, .975))]},
              "reference_interval_worst_case_bounds": {
                  "method": "exact minimum and maximum paired MAPE difference over each full allowed interval; averaged across subjects",
                  "mean_delta_lower_bound_pp": float(lower_deltas.mean()),
                  "mean_delta_upper_bound_pp": float(upper_deltas.mean()),
                  "subjects_guaranteed_improved_for_all_interval_truths": int((upper_deltas < 0).sum()),
                  "subjects_guaranteed_worsened_for_all_interval_truths": int((lower_deltas > 0).sum())},
              "vertex_alpha_nominal_ratio_mape": {"baseline": float(base.mean()),
                  "candidate": float(vertex_candidate.mean()),
                  "paired_delta_vs_baseline_pp": paired_delta(vertex_candidate, base, 20270116),
                  "paired_delta_vs_global_blend_pp": paired_delta(vertex_candidate, candidate, 20270117)},
              "vertex_alpha_reference_interval_sensitivity": {
                  "method": "uniform reference sampling within each subject interval; same sampled truth for both methods",
                  "mean_delta_pp": float(vertex_interval_delta_matrix.mean()),
                  "paired_subject_and_reference_sampling_95_ci_pp": [
                      float(np.quantile(vertex_interval_bootstrap, .025)),
                      float(np.quantile(vertex_interval_bootstrap, .975))]},
              "vertex_alpha_reference_interval_worst_case_bounds": {
                  "mean_delta_lower_bound_pp": float(vertex_lower.mean()),
                  "mean_delta_upper_bound_pp": float(vertex_upper.mean()),
                  "subjects_guaranteed_improved_for_all_interval_truths": int((vertex_upper < 0).sum()),
                  "subjects_guaranteed_worsened_for_all_interval_truths": int((vertex_lower > 0).sum())},
              "subjects_improved_nominal": int((candidate < base).sum()),
              "subjects_worsened_nominal": int((candidate > base).sum()),
              "failed": failed, "per_subject": records,
              "limitations": ["SHeaP shape calibration and blend weight are trained/selected on RealDenseFace only.",
                              "Nominal point-reference improvement is not robust to all values in the broad reference intervals; uniform sampling is only a sensitivity analysis.",
                              "This evaluates the anatomical ratio, not phone-capture dense surface error."]}
    output = data / "sheap-uvfacefusion-phone-transfer.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "subjects": len(records), "failed": len(failed),
                      "nominal": report["nominal_ratio_mape"],
                      "interval_sensitivity": report["reference_interval_sensitivity"]}, indent=2))


if __name__ == "__main__":
    main()

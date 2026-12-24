"""Evaluate the frozen SHeaP blend using only two RealDenseFace views."""
from __future__ import annotations

import json
from pathlib import Path
import runpy

import numpy as np
import torch

from dense_ply_io import read_ply
from fit_sheap_shape_calibration import fit_predict
from run_mica_multiface import MICA_CHECKPOINT_SHA256, preparation
from run_sheap_ratio import CHECKPOINT_SHA256, crop_view, file_hash
from score_dense_benchmark import measure, reference_anchors


def align(prediction, target):
    x, y = np.asarray(prediction, np.float64), np.asarray(target, np.float64)
    xc, yc = x.mean(0), y.mean(0)
    u, singular, vt = np.linalg.svd((x - xc).T @ (y - yc))
    sign = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        sign[-1] = -1
    rotation = u @ np.diag(sign) @ vt
    scale = np.sum(singular * sign) / np.sum((x - xc) ** 2)
    return scale * x @ rotation + yc - scale * xc @ rotation


def surface_error(prediction, target):
    return float(np.linalg.norm(align(prediction, target) - target, axis=1).mean())


def paired(candidate, baseline, seed):
    delta = np.asarray(candidate) - np.asarray(baseline)
    rng = np.random.default_rng(seed)
    draw = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(1)
    return {"delta": float(delta.mean()), "ci95": [float(np.quantile(draw, .025)),
                                                   float(np.quantile(draw, .975))],
            "improved": int((delta < 0).sum()), "worsened": int((delta > 0).sum())}


def main():
    data = Path("research-data")
    views = (0, 4)
    capture = data / "realdenseface-av256-validation"
    manifest = json.loads((capture / "input-manifest.json").read_text(encoding="utf-8"))
    refs = json.loads((capture / "reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
    shape_data = json.loads((data / "sheap-realdenseface-shape-codes.json").read_text(encoding="utf-8"))
    train_rows = shape_data["splits"]["train"]
    validation_shape_rows = {r["subject"]: r for r in shape_data["splits"]["validation"]}
    x_train = np.asarray([r["mean_shape_code"] for r in train_rows], np.float64)
    y_train = np.asarray([r["aligned_scan_shape_code"] for r in train_rows], np.float64)
    calibration = json.loads((data / "sheap-realdenseface-shape-calibration.json").read_text(encoding="utf-8"))
    ridge_alpha = float(calibration["training"]["selected_alpha_final"])
    learned_alpha = np.asarray(json.loads((data / "sheap-uvfacefusion-vertex-blend.json").read_text(
        encoding="utf-8"))["canonical_vertex_alpha"], dtype=np.float64)

    checkpoint = data / "dense-weights" / "sheap-paper.pt"
    if file_hash(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Unexpected SHeaP checkpoint")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.jit.load(str(checkpoint), map_location=device).eval()
    crops = runpy.run_path(str(data / "SHeaP" / "sheap" / "eval_utils.py"))
    detector, _ = preparation(data, data / "multiface-pilot")

    mica_path = data / "dense-weights" / "mica.tar"
    if file_hash(mica_path) != MICA_CHECKPOINT_SHA256:
        raise ValueError("Unexpected MICA checkpoint")
    allowed = [(np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray,
               np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType,
               np.dtypes.Int64DType, np.dtypes.Int32DType]
    with torch.serialization.safe_globals(allowed):
        flame = torch.load(mica_path, map_location="cpu", weights_only=True)["flameModel"]
    coarse = flame["generator.v_template"].float().numpy()
    basis = flame["generator.shapedirs"][:, :, :300].float().numpy()
    transfer = np.load(data / "sheap-uvfacefusion-transfer.npz", allow_pickle=False)
    coarse_ids, bary = transfer["coarse_ids"], transfer["barycentric"]
    affine, offset, template = transfer["affine"], transfer["offset"], transfer["dense_template"]
    fusion_template, faces = read_ply(data / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    anchors = reference_anchors(fusion_template, faces,
                                np.load(data / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy"))
    if learned_alpha.shape != (len(fusion_template),):
        raise ValueError("Learned alpha field topology mismatch")

    records = []
    uvroot = data / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
    for row in manifest["rows"]:
        sid = str(row["subject"])
        shape_row = validation_shape_rows[sid]
        images = torch.stack([crop_view(capture / "captures" / sid / f"{i}.png", detector,
                                        crops["add_pct_to_bbox"], crops["resize_to_max_size"])
                             for i in views])
        # Verify exact staged source files for the two inference views.
        expected = [shape_row["input_sha256"][i] for i in views]
        if [file_hash(capture / "captures" / sid / f"{i}.png") for i in views] != expected:
            raise ValueError(f"Input hash mismatch for validation subject {sid}")
        with torch.inference_mode():
            per_view = model(images.to(device))["shape_from_facenet"].float().cpu().numpy()
        shape_code = fit_predict(x_train, y_train, per_view.mean(axis=0, keepdims=True), ridge_alpha)[0]
        coarse_pred = coarse + np.einsum("vcs,s->vc", basis, shape_code)
        predicted = np.einsum("ij,ijk->ik", bary, (coarse_pred @ affine + offset)[coarse_ids])
        neutral = np.einsum("ij,ijk->ik", bary, (coarse @ affine + offset)[coarse_ids])
        prior = template + predicted - neutral
        fusion, actual_faces = read_ply(uvroot / sid / "result.ply")
        if not np.array_equal(actual_faces, faces):
            raise ValueError(f"Unexpected UVFaceFusion topology for subject {sid}")
        reg_path = data / "RealDenseFace-Ava256" / "registrations" / f"{shape_row['source_subject']}.npz"
        with np.load(reg_path) as reg:
            frame_ids = np.asarray(reg["frame_ids"]).astype(str)
            matches = np.flatnonzero(frame_ids == str(shape_row["source_frame"]))
            if len(matches) != 1:
                raise ValueError(f"Expected unique registered frame for subject {sid}")
            scan = np.asarray(reg["vertices_world"][int(matches[0])], np.float64)
        target = np.einsum("ij,ijk->ik", bary, scan[coarse_ids])
        global_pred = fusion + .25 * (prior - fusion)
        local_pred = fusion + learned_alpha[:, None] * (prior - fusion)
        truth_ratio = float(refs[sid]["ratio"])
        ratios = {"raw": float(measure(fusion, anchors)[0]),
                  "global": float(measure(global_pred, anchors)[0]),
                  "per_vertex": float(measure(local_pred, anchors)[0])}
        mape = {key: abs(value / truth_ratio - 1) * 100 for key, value in ratios.items()}
        row_result = {"subject": sid, "baseline_mm": surface_error(fusion, target),
                      "global_mm": surface_error(global_pred, target),
                      "per_vertex_mm": surface_error(local_pred, target),
                      "ratios": ratios, "ratio_mape_percent": mape}
        records.append(row_result)
        print(f"scored two-view validation subject {sid}/{len(manifest['rows'])}", flush=True)

    keys = ("baseline_mm", "global_mm", "per_vertex_mm")
    means = {key: float(np.mean([r[key] for r in records])) for key in keys}
    ratio_means = {key: float(np.mean([r["ratio_mape_percent"][key] for r in records]))
                   for key in ("raw", "global", "per_vertex")}
    output = {"dataset": "RealDenseFace-Ava256 held-out validation", "subjects": len(records),
              "inference_views": list(views), "correction_and_blend_field_training_views": 5,
              "note": "The 5-view-trained ridge map and per-vertex blend field were frozen; only SHeaP inference used two views.",
              "mean_surface_error_mm": means, "mean_ratio_mape_percent": ratio_means,
              "per_vertex_minus_global_surface": paired([r["per_vertex_mm"] for r in records],
                                                          [r["global_mm"] for r in records], 20271225),
              "per_vertex_minus_global_ratio": paired([r["ratio_mape_percent"]["per_vertex"] for r in records],
                                                       [r["ratio_mape_percent"]["global"] for r in records], 20271226),
              "per_subject": records,
              "limitation": "View-count stress test within the same 13-subject studio validation cohort; not an independent external validation."}
    path = data / "sheap-uvfacefusion-two-view-validation.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(path), "means": means, "ratio_mape": ratio_means,
                      "per_vertex_minus_global_surface": output["per_vertex_minus_global_surface"],
                      "per_vertex_minus_global_ratio": output["per_vertex_minus_global_ratio"]}, indent=2))


if __name__ == "__main__":
    main()

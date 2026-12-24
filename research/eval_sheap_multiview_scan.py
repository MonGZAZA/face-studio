"""Evaluate single-view and five-view averaged SHeaP FLAME identity shapes.

The scan-registered RealDenseFace validation meshes share FLAME vertex
correspondence. Report similarity-aligned vertex error, not an app result.
"""
from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
import runpy
import subprocess

import numpy as np
import torch

from run_mica_multiface import MICA_CHECKPOINT_SHA256, preparation
from run_sheap_ratio import CHECKPOINT_SHA256, REVISION, crop_view, file_hash


def similarity_aligned_errors(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    x = prediction.astype(np.float64)
    y = target.astype(np.float64)
    xc, yc = x.mean(axis=0), y.mean(axis=0)
    xx, yy = x - xc, y - yc
    u, singular, vt = np.linalg.svd(xx.T @ yy)
    sign = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        sign[-1] = -1
    rotation = u @ np.diag(sign) @ vt
    scale = float(np.sum(singular * sign) / np.sum(xx * xx))
    aligned = scale * (x @ rotation) + (yc - scale * xc @ rotation)
    return np.linalg.norm(aligned - y, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--subjects", nargs="+", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    data = args.data.resolve()
    capture = data / "realdenseface-av256-validation"
    upstream = data / "SHeaP"
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Unexpected SHeaP source revision {revision}")
    checkpoint = data / "dense-weights" / "sheap-paper.pt"
    if file_hash(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Unexpected SHeaP checkpoint hash")
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA was requested but is unavailable")

    manifest_path = capture / "input-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = {int(row["subject"]): row for row in manifest["rows"]}
    selected = sorted(args.subjects if args.subjects else rows)
    if not set(selected) <= set(rows):
        raise ValueError("Requested subject is absent from the frozen validation manifest")

    numpy_globals = [(np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
                     np.ndarray, np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType,
                     np.dtypes.Int64DType, np.dtypes.Int32DType]
    with torch.serialization.safe_globals(numpy_globals):
        mica_path = data / "dense-weights" / "mica.tar"
        if file_hash(mica_path) != MICA_CHECKPOINT_SHA256:
            raise ValueError("Unexpected MICA FLAME decoder checkpoint")
        mica = torch.load(mica_path, map_location="cpu", weights_only=True)["flameModel"]
    center = mica["generator.v_template"].float()
    basis = mica["generator.shapedirs"][:, :, :300].float()
    faces = mica["generator.faces_tensor"].cpu().numpy()
    source_faces = torch.load(data.parent / "work" / "DAD-3DHeads" / "model_training" / "model" /
                              "static" / "flame_mesh_faces.pt", map_location="cpu", weights_only=True).numpy()
    if center.shape != (5023, 3) or not np.array_equal(np.sort(faces, axis=1), np.sort(source_faces, axis=1)):
        raise ValueError("SHeaP/MICA and registered RealDenseFace FLAME topology do not match")

    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = torch.jit.load(str(checkpoint), map_location=device).eval()
    detect, _ = preparation(data, data / "multiface-pilot")
    crop_fns = runpy.run_path(str(upstream / "sheap" / "eval_utils.py"))
    target_rows = json.loads((capture / "reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
    records = []

    for sid in selected:
        row = rows[sid]
        paths = [capture / "captures" / str(sid) / f"{view}.png" for view in range(5)]
        digests = [sha256(path.read_bytes()).hexdigest() for path in paths]
        images = torch.stack([crop_view(path, detect, crop_fns["add_pct_to_bbox"],
                                        crop_fns["resize_to_max_size"]) for path in paths])
        with torch.inference_mode():
            predicted = model(images.to(device))["shape_from_facenet"].float().cpu()
        if predicted.shape != (5, 300):
            raise ValueError(f"Unexpected SHeaP shape output {tuple(predicted.shape)} for {sid}")
        target_info = target_rows[str(sid)]
        source = target_info["source_subject"]
        registration = data / "RealDenseFace-Ava256" / "registrations" / f"{source}.npz"
        with np.load(registration) as reg:
            frame_ids = np.asarray(reg["frame_ids"]).astype(str)
            match = np.flatnonzero(frame_ids == str(target_info["source_frame"]))
            if len(match) != 1:
                raise ValueError(f"Expected one registered frame for {source}/{target_info['source_frame']}")
            truth = np.asarray(reg["vertices_world"][int(match[0])], dtype=np.float32)
        generated = (center[None] + torch.einsum("vcs,ns->nvc", basis, predicted)).numpy() * 1000
        view_errors = [similarity_aligned_errors(mesh, truth) for mesh in generated]
        mean_shape = predicted.mean(dim=0, keepdim=True)
        averaged_mesh = (center + torch.einsum("vcs,s->vc", basis, mean_shape[0])).numpy() * 1000
        averaged_errors = similarity_aligned_errors(averaged_mesh, truth)
        frontal_errors = view_errors[2]
        records.append({
            "subject": sid, "source_subject": source, "source_frame": target_info["source_frame"],
            "input_sha256": digests,
            "five_view_mean_shape": {"mean_mm": float(averaged_errors.mean()),
                                     "median_mm": float(np.median(averaged_errors)),
                                     "p90_mm": float(np.quantile(averaged_errors, .9))},
            "frontal_view_shape": {"mean_mm": float(frontal_errors.mean()),
                                   "median_mm": float(np.median(frontal_errors)),
                                   "p90_mm": float(np.quantile(frontal_errors, .9))},
            "mean_independent_view_shape": {"mean_mm": float(np.mean([e.mean() for e in view_errors])),
                                            "median_mm": float(np.mean([np.median(e) for e in view_errors])),
                                            "p90_mm": float(np.mean([np.quantile(e, .9) for e in view_errors]))},
        })
        print(f"evaluated validation subject {sid}/{len(selected)}", flush=True)

    def summarize(key: str) -> dict:
        return {metric: float(np.mean([r[key][metric] for r in records]))
                for metric in ("mean_mm", "median_mm", "p90_mm")}
    paired = {}
    rng = np.random.default_rng(20261223)
    for metric in ("mean_mm", "median_mm", "p90_mm"):
        delta = np.asarray([r["five_view_mean_shape"][metric] - r["frontal_view_shape"][metric]
                            for r in records], dtype=np.float64)
        draws = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
        paired[metric] = {"five_view_minus_frontal_mm": float(delta.mean()),
                          "subject_bootstrap_95_ci_mm": [float(np.quantile(draws, .025)),
                                                         float(np.quantile(draws, .975))],
                          "subjects_improved": int((delta < 0).sum()),
                          "subjects_worsened": int((delta > 0).sum())}
    result = {"method": "SHeaP paper checkpoint; five-view beta averaging versus frontal/independent views",
              "dataset": "RealDenseFace-Ava256 official validation", "subjects": len(records),
              "sheap_revision": revision, "checkpoint_sha256": CHECKPOINT_SHA256,
              "alignment": "per-mesh least-squares similarity alignment over corresponding 5023 FLAME vertices",
              "five_view_mean_shape_macro": summarize("five_view_mean_shape"),
              "frontal_view_shape_macro": summarize("frontal_view_shape"),
              "mean_independent_view_shape_macro": summarize("mean_independent_view_shape"),
              "paired_subject_bootstrap_five_view_minus_frontal": paired,
              "per_subject": records,
              "caveat": "Registered scan targets are FLAME fits, and similarity alignment removes global pose/scale. This scores identity shape correspondence, not absolute camera reconstruction or casual-phone transfer."}
    output = data / "sheap-realdenseface-shape-validation.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "subjects": len(records),
                      "five_view_mean_shape_macro": result["five_view_mean_shape_macro"],
                      "frontal_view_shape_macro": result["frontal_view_shape_macro"],
                      "mean_independent_view_shape_macro": result["mean_independent_view_shape_macro"],
                      "paired_subject_bootstrap_five_view_minus_frontal": paired}, indent=2))


if __name__ == "__main__":
    main()

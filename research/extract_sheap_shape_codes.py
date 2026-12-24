"""Extract SHeaP multi-view shape codes and aligned scan-shape targets."""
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


def align(prediction: np.ndarray, target: np.ndarray):
    x, y = prediction.astype(np.float64), target.astype(np.float64)
    xc, yc = x.mean(0), y.mean(0)
    xx, yy = x - xc, y - yc
    u, singular, vt = np.linalg.svd(xx.T @ yy)
    sign = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        sign[-1] = -1
    rotation = u @ np.diag(sign) @ vt
    scale = float(np.sum(singular * sign) / np.sum(xx * xx))
    translation = yc - scale * xc @ rotation
    return scale, rotation, translation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--split", choices=("train", "validation", "both"), default="both")
    args = parser.parse_args()
    data = args.data.resolve()
    sheap = data / "SHeaP"
    revision = subprocess.check_output(["git", "-C", str(sheap), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Unexpected SHeaP revision {revision}")
    checkpoint = data / "dense-weights" / "sheap-paper.pt"
    if file_hash(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Unexpected SHeaP checkpoint")
    mica_path = data / "dense-weights" / "mica.tar"
    if file_hash(mica_path) != MICA_CHECKPOINT_SHA256:
        raise ValueError("Unexpected MICA FLAME decoder checkpoint")
    globals_allowed = [(np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
                       np.ndarray, np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType,
                       np.dtypes.Int64DType, np.dtypes.Int32DType]
    with torch.serialization.safe_globals(globals_allowed):
        mica = torch.load(mica_path, map_location="cpu", weights_only=True)["flameModel"]
    center = mica["generator.v_template"].float().numpy() * 1000
    basis = mica["generator.shapedirs"][:, :, :300].float().numpy() * 1000
    matrix = basis.reshape(-1, 300)
    # The same regularized inverse is frozen for both data splits.
    pseudoinverse = np.linalg.pinv(matrix, rcond=1e-7)
    model = torch.jit.load(str(checkpoint), map_location="cuda" if torch.cuda.is_available() else "cpu").eval()
    device = next(model.parameters(), torch.empty(0)).device if hasattr(model, "parameters") else torch.device("cpu")
    crop_fns = runpy.run_path(str(sheap / "sheap" / "eval_utils.py"))
    detector, _ = preparation(data, data / "multiface-pilot")
    splits = ("train", "validation") if args.split == "both" else (args.split,)
    all_rows = {}
    for split in splits:
        capture = data / f"realdenseface-av256-{split}"
        manifest = json.loads((capture / "input-manifest.json").read_text(encoding="utf-8"))
        ref = json.loads((capture / "reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
        rows = []
        for n, input_row in enumerate(manifest["rows"], start=1):
            sid = str(input_row["subject"])
            meta = ref[sid]
            source = meta["source_subject"]
            paths = [capture / "captures" / sid / f"{view}.png" for view in range(5)]
            hashes = [sha256(path.read_bytes()).hexdigest() for path in paths]
            images = torch.stack([crop_view(path, detector, crop_fns["add_pct_to_bbox"],
                                            crop_fns["resize_to_max_size"]) for path in paths])
            with torch.inference_mode():
                shape = model(images.to(device))["shape_from_facenet"].float().cpu().numpy()
            if shape.shape != (5, 300):
                raise ValueError(f"Unexpected shape output {shape.shape} at {split}/{sid}")
            mean_shape = shape.mean(axis=0)
            predicted = center + np.einsum("vcs,s->vc", basis, mean_shape)
            with np.load(data / "RealDenseFace-Ava256" / "registrations" / f"{source}.npz") as registration:
                ids = np.asarray(registration["frame_ids"]).astype(str)
                found = np.flatnonzero(ids == str(meta["source_frame"]))
                if len(found) != 1:
                    raise ValueError(f"Expected one registered frame for {source}/{meta['source_frame']}")
                target = np.asarray(registration["vertices_world"][int(found[0])], dtype=np.float64)
            scale, rotation, translation = align(predicted, target)
            target_canonical = ((target - translation) @ rotation.T) / scale
            target_shape = pseudoinverse @ (target_canonical - center).reshape(-1)
            rows.append({"subject": sid, "source_subject": source, "source_frame": meta["source_frame"],
                         "input_sha256": hashes, "per_view_shape_codes": shape.tolist(),
                         "mean_shape_code": mean_shape.tolist(),
                         "frontal_shape_code": shape[2].tolist(), "aligned_scan_shape_code": target_shape.tolist()})
            print(f"extracted {split} subject {sid}/{len(manifest['rows'])}", flush=True)
        all_rows[split] = rows
    output = data / "sheap-realdenseface-shape-codes.json"
    output.write_text(json.dumps({"method": "SHeaP five-view mean shape; scan targets aligned into SHeaP canonical frame",
                                  "sheap_revision": revision, "sheap_checkpoint_sha256": CHECKPOINT_SHA256,
                                  "mica_checkpoint_sha256": MICA_CHECKPOINT_SHA256,
                                  "splits": all_rows}, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"saved {output}", flush=True)


if __name__ == "__main__":
    main()

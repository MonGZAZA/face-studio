"""Select a global-image residual blend on RealDenseFace early-stop identities.

The alpha grid is evaluated on the same 46 subject-disjoint early-stop fold
used by the source trainers. The 11 validation identities and 3dMDLab pilot
are not loaded by this selector.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import train_global_image_shape_corrector as global_train
import train_surface_aware_projected_corrector as surface_train
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "research-data" / "skullptor-normal-estimator"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-checkpoint", type=Path,
                        default=out_dir / "global-image-shape-corrector-best.pt")
    parser.add_argument("--surface-checkpoint", type=Path,
                        default=out_dir / "global-image-surface-shape-weight0p05-best.pt")
    parser.add_argument("--output", type=Path,
                        default=out_dir / "global-image-residual-blend-selection.json")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0., .25, .5, .75, 1.])
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("The existing DINO feature experiment requires CUDA")

    records, _, _, _ = global_train.load_records()
    features = np.load(FEATURES, mmap_mode="r")
    train_indices = np.asarray([i for i, row in enumerate(records) if row["split"] == "train"], dtype=np.int64)
    early_indices = np.asarray([i for i in train_indices if records[int(i)]["subject"] % 5 == 0], dtype=np.int64)
    train_records = [records[int(i)] for i in train_indices]
    loader = DataLoader(global_train.PairDataset(records, features, early_indices, pair=(0, 4)),
                        batch_size=8, shuffle=False, num_workers=0)

    fs = json.loads(global_train.FS_PATH.read_text(encoding="utf-8"))
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)
    face_tensor = torch.as_tensor(faces, dtype=torch.long, device=device)
    targets = json.loads(global_train.TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]["train"]["rows"]
    target_map = {int(row["subject"]): row for row in targets}
    dense_faces = np.load(global_train.DATA / "dense-weights" / "realdenseface-flame-assets.npz",
                          allow_pickle=False)["faces"].astype(np.int64)
    surface_map = surface_train.prepare_surfaces(train_records, target_map, faces, dense_faces, 512)

    models = []
    for checkpoint in (args.global_checkpoint, args.surface_checkpoint):
        model = global_train.GlobalFeatureCorrector().to(device).eval()
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        models.append(model)
    records_by_subject = {}
    with torch.inference_mode():
        for batch in loader:
            maps, position, base, target, subjects, record_indices = batch[:6]
            maps, position = maps.to(device), position.to(device)
            outputs = [model(maps, position).cpu().numpy() * global_train.SCALE_MM for model in models]
            for i, subject in enumerate(subjects):
                sid = int(subject)
                record = records[int(record_indices[i])]
                records_by_subject[sid] = {
                    "base": base.numpy()[i], "target": target.numpy()[i],
                    "referenceRatio": float(record["reference_ratio"]),
                    "globalDelta": outputs[0][i], "surfaceDelta": outputs[1][i],
                }

    baseline_rows = []
    for sid, row in records_by_subject.items():
        baseline_rows.append({"subject": sid, **global_train.mesh_metrics(
            row["base"], row["target"], row["referenceRatio"])})

    results = []
    for alpha in args.alphas:
        if not 0. <= alpha <= 1.:
            raise ValueError("All blend alphas must be in [0, 1]")
        candidate_rows, candidate_surface, baseline_surface = [], [], []
        for sid, row in records_by_subject.items():
            candidate = row["base"] + (1. - alpha) * row["globalDelta"] + alpha * row["surfaceDelta"]
            candidate_rows.append({"subject": sid, **global_train.mesh_metrics(
                candidate, row["target"], row["referenceRatio"])})
            triangle_ids, bary = surface_train.sample_prediction_surface(
                row["base"], faces, 256, 150_000 + sid)
            surface = surface_map[sid]
            rot, scale, trans = surface["baselineTransform"]
            target_surface = torch.as_tensor(surface["targetSurface"], dtype=torch.float32, device=device)[None]
            triangle_ids = torch.as_tensor(triangle_ids, dtype=torch.long, device=device)[None]
            bary = torch.as_tensor(bary, dtype=torch.float32, device=device)[None]
            rot = torch.as_tensor(rot, dtype=torch.float32, device=device)[None]
            scale = torch.tensor([scale], dtype=torch.float32, device=device)
            trans = torch.as_tensor(trans, dtype=torch.float32, device=device)[None]
            base_t = torch.as_tensor(row["base"], dtype=torch.float32, device=device)[None]
            cand_t = torch.as_tensor(candidate, dtype=torch.float32, device=device)[None]
            baseline_surface.append(float(surface_train.surface_chamfer(
                base_t, triangle_ids, bary, rot, scale, trans, target_surface, face_tensor).cpu()))
            candidate_surface.append(float(surface_train.surface_chamfer(
                cand_t, triangle_ids, bary, rot, scale, trans, target_surface, face_tensor).cpu()))
        balanced = global_train.balanced_score(candidate_rows, baseline_rows)
        surface_ratio = float(np.mean(candidate_surface) / max(np.mean(baseline_surface), 1e-8))
        results.append({"alphaSurfaceModel": float(alpha), "balancedRelativeScore": balanced,
                        "earlySurfaceChamferRatio": surface_ratio,
                        "selectionScore": (balanced + surface_ratio) / 2.})

    best = min(results, key=lambda row: row["selectionScore"])
    output = {"method": "linear blend of global-image and global-image-plus-surface residuals",
              "selectionFold": "46 RealDenseFace early-stop identities only",
              "validationAndExternalUse": "not loaded by this selector",
              "globalCheckpoint": str(args.global_checkpoint),
              "surfaceCheckpoint": str(args.surface_checkpoint),
              "best": best, "grid": results}
    output_path = args.output if args.output.is_absolute() else root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

"""Select a spatial gate between general-surface and nasal-surface correctors.

The radius grid uses only the 46 RealDenseFace early-stop subjects. It does
not load the 11-person validation fold or either external cohort.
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
                        default=out_dir / "global-image-surface-shape-weight0p05-best.pt")
    parser.add_argument("--nose-checkpoint", type=Path,
                        default=out_dir / "global-image-surface-nose-weight0p05-best.pt")
    parser.add_argument("--output", type=Path,
                        default=out_dir / "global-nasal-region-gate-selection.json")
    parser.add_argument("--radii-iod", type=float, nargs="+", default=[.2, .3, .4, .5, .65, .8, 1.0])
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
    for checkpoint in (args.global_checkpoint, args.nose_checkpoint):
        model = global_train.GlobalFeatureCorrector().to(device).eval()
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        models.append(model)
    per_subject = {}
    with torch.inference_mode():
        for batch in loader:
            maps, position, base, target, subjects, indices = batch[:6]
            maps, position = maps.to(device), position.to(device)
            deltas = [m(maps, position).cpu().numpy() * global_train.SCALE_MM for m in models]
            for i, raw_sid in enumerate(subjects):
                sid = int(raw_sid)
                record = records[int(indices[i])]
                per_subject[sid] = {"base": base.numpy()[i], "target": target.numpy()[i],
                                    "referenceRatio": float(record["reference_ratio"]),
                                    "generalDelta": deltas[0][i], "noseDelta": deltas[1][i]}
    baseline_rows = [{"subject": sid, **global_train.mesh_metrics(
        row["base"], row["target"], row["referenceRatio"])} for sid, row in per_subject.items()]
    results = []
    for radius in args.radii_iod:
        if radius <= 0:
            raise ValueError("Gate radius must be positive")
        candidates, candidate_surface, baseline_surface = [], [], []
        for sid, row in per_subject.items():
            base = row["base"]
            iod = float(np.linalg.norm(base[133] - base[362]))
            distance = np.linalg.norm(base - base[4][None], axis=1)
            gate = np.exp(-.5 * (distance / max(radius * iod, 1e-6)) ** 2)[:, None]
            delta = row["generalDelta"] + gate * (row["noseDelta"] - row["generalDelta"])
            candidate = base + delta
            candidates.append({"subject": sid, **global_train.mesh_metrics(
                candidate, row["target"], row["referenceRatio"])})
            triangle_ids, bary = surface_train.sample_prediction_surface(base, faces, 256, 150_000 + sid)
            surface = surface_map[sid]
            rot, scale, trans = surface["baselineTransform"]
            target_surface = torch.as_tensor(surface["targetSurface"], dtype=torch.float32, device=device)[None]
            triangle_ids = torch.as_tensor(triangle_ids, dtype=torch.long, device=device)[None]
            bary = torch.as_tensor(bary, dtype=torch.float32, device=device)[None]
            rot = torch.as_tensor(rot, dtype=torch.float32, device=device)[None]
            scale = torch.tensor([scale], dtype=torch.float32, device=device)
            trans = torch.as_tensor(trans, dtype=torch.float32, device=device)[None]
            base_t = torch.as_tensor(base, dtype=torch.float32, device=device)[None]
            cand_t = torch.as_tensor(candidate, dtype=torch.float32, device=device)[None]
            baseline_surface.append(float(surface_train.surface_chamfer(
                base_t, triangle_ids, bary, rot, scale, trans, target_surface, face_tensor).cpu()))
            candidate_surface.append(float(surface_train.surface_chamfer(
                cand_t, triangle_ids, bary, rot, scale, trans, target_surface, face_tensor).cpu()))
        balanced = global_train.balanced_score(candidates, baseline_rows)
        surface_ratio = float(np.mean(candidate_surface) / max(np.mean(baseline_surface), 1e-8))
        results.append({"noseGateRadiusIod": float(radius), "balancedRelativeScore": balanced,
                        "earlySurfaceChamferRatio": surface_ratio,
                        "selectionScore": (balanced + surface_ratio) / 2.})
    best = min(results, key=lambda row: row["selectionScore"])
    output = {"method": "Gaussian spatial gate between general-surface and nose-surface DINO correctors",
              "gate": "exp(-0.5 * (vertex distance from baseline nose-tip vertex 4 / (radius * inner-eye distance))^2)",
              "selectionFold": "46 RealDenseFace early-stop identities only",
              "globalCheckpoint": str(args.global_checkpoint), "noseCheckpoint": str(args.nose_checkpoint),
              "best": best, "grid": results}
    out_path = args.output if args.output.is_absolute() else root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

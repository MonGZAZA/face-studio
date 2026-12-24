"""Matched 128px normal-map comparison on the current RealDenseFace development set."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from evaluate_pixel3dmm_normals_realdenseface import (  # noqa: E402
    DATA, SEED, face_to_scan_alignments, target_view_anchor_aligned, unit,
)
from train_realdenseface_camera_normal_predictor import FaceViews  # noqa: E402
from train_realdenseface_generic_dinov2_camera_normal_predictor import (  # noqa: E402
    CachedViews18, CHECKPOINT, FEATURES, DinoNormalDecoder, camera_aux,
)


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required by the available normal decoder")

    cache = np.load(DATA / "pixel3dmm-realdenseface-normals-128.npz", allow_pickle=False)
    pixel_report = json.loads((DATA / "pixel3dmm-realdenseface-normal-eval.json").read_text(encoding="utf-8"))
    pixel_rotation = np.asarray(pixel_report["channelRotationRowVector"], dtype=np.float64)
    pixel_ids = sorted({int(s) for split, s in zip(cache["split"], cache["subject"], strict=True)
                        if str(split) == "validation"})
    pixel_lookup = {(int(s), int(v)): i for i, (split, s, v) in enumerate(
        zip(cache["split"], cache["subject"], cache["view"], strict=True)) if str(split) == "validation"}

    base_root = DATA / "skullptor-realdenseface"
    train_dirs = sorted(base_root.glob("atrain-*"), key=lambda p: int(p.name.split("-")[-1]))
    val_dirs = sorted(base_root.glob("zvalidation-*"), key=lambda p: int(p.name.split("-")[-1]))
    all_dirs = train_dirs + val_dirs
    base = FaceViews(all_dirs, augment=False)
    features = np.load(FEATURES, mmap_mode="r")
    val_offset = len(train_dirs) * 5
    val_indices = [val_offset + i * 5 + v for i, folder in enumerate(val_dirs)
                   if int(folder.name.split("-")[-1]) in pixel_ids for v in range(5)]
    val_dataset = CachedViews18(base, features, val_indices)
    loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)

    model = DinoNormalDecoder().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    model.eval()
    alignments = face_to_scan_alignments()
    dino_per_subject: dict[int, list[float]] = {sid: [] for sid in pixel_ids}
    pixel_per_subject: dict[int, list[float]] = {sid: [] for sid in pixel_ids}
    with torch.inference_mode():
        for features_batch, aux, _, _, names in loader:
            predicted_world = model(features_batch.to(device), aux.to(device)).float()
            predicted_world = F.normalize(F.avg_pool2d(predicted_world, 2, 2), dim=1, eps=1e-8)
            predicted_world = predicted_world.permute(0, 2, 3, 1).cpu().numpy()
            for i, name in enumerate(names):
                sid = int(str(name).split("-")[-1])
                view = len(dino_per_subject[sid])
                q, mask = target_view_anchor_aligned("validation", sid, view, alignments[("validation", sid)])
                dino = unit(predicted_world[i] @ alignments[("validation", sid)].T)
                dino_angles = np.degrees(np.arccos(np.clip(np.sum(dino * q, axis=-1), -1, 1)[mask]))
                pixel = unit(cache["normals"][pixel_lookup[(sid, view)]].astype(np.float32) @ pixel_rotation)
                pixel_angles = np.degrees(np.arccos(np.clip(np.sum(pixel * q, axis=-1), -1, 1)[mask]))
                dino_per_subject[sid].append(float(dino_angles.mean()))
                pixel_per_subject[sid].append(float(pixel_angles.mean()))

    dino_scores = np.asarray([np.mean(dino_per_subject[sid]) for sid in pixel_ids])
    pixel_scores = np.asarray([np.mean(pixel_per_subject[sid]) for sid in pixel_ids])
    delta = pixel_scores - dino_scores
    rng = np.random.default_rng(SEED + 404)
    boot_dino = dino_scores[rng.integers(0, len(dino_scores), (50_000, len(dino_scores)))].mean(axis=1)
    boot_pixel = pixel_scores[rng.integers(0, len(pixel_scores), (50_000, len(pixel_scores)))].mean(axis=1)
    boot_delta = delta[rng.integers(0, len(delta), (50_000, len(delta)))].mean(axis=1)
    result = {
        "metric": "subject-macro mean angular error, degrees; both predictors and scan targets compared at 128x128",
        "cohort": "same 11 RealDenseFace development-validation subjects and 55 scan-valid views",
        "alignment": "four fixed scan/input-mesh eye anchors; candidate channel map fit on the same 16 training identities",
        "pixel3dmm": {"meanDegrees": float(pixel_scores.mean()),
                      "ci95": [float(x) for x in np.quantile(boot_pixel, [.025, .975])]},
        "genericDinoScanTrained": {"meanDegrees": float(dino_scores.mean()),
                                  "ci95": [float(x) for x in np.quantile(boot_dino, [.025, .975])]},
        "pixelMinusGenericDino": {"meanDegrees": float(delta.mean()),
                                  "pairedCi95": [float(x) for x in np.quantile(boot_delta, [.025, .975])],
                                  "pixelBetterSubjects": int((delta < 0).sum()),
                                  "pixelWorseSubjects": int((delta > 0).sum())},
        "perSubject": {str(sid): {"pixel3dmmDegrees": float(pixel_scores[i]),
                                  "genericDinoDegrees": float(dino_scores[i]),
                                  "pixelMinusGenericDino": float(delta[i])}
                       for i, sid in enumerate(pixel_ids)},
        "limitations": [
            "This compares normal-map prediction only, not reconstructed mesh or facial measurement accuracy.",
            "The generic DINO decoder was trained on the RealDenseFace training split; this is an in-domain development comparison, not an external baseline claim.",
            "The 11 validation identities have been reused during prior research and are not a locked final test.",
            "The Pixel3DMM frame map is fit on training scan labels and the anchor-aligned metric is an evaluation diagnostic.",
        ],
    }
    out = DATA / "pixel3dmm-vs-generic-dinov2-normal-128.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "perSubject"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

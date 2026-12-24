"""Evaluate the saved cross-view DINOv2 normal checkpoint against its paired baseline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_realdenseface_crossview_dinov2_normal_predictor import (  # noqa: E402
    CHECKPOINT, REPORT, CrossViewDecoder, SubjectViews, feature_cache,
)
from train_realdenseface_camera_normal_predictor import ROOT  # noqa: E402

BASELINE = Path("research-data/skullptor-normal-estimator/generic-dinov2-vitb14-normal-predictor-report.json")
OUTPUT = REPORT.with_name("crossview-generic-dinov2-normal-paired-evaluation.json")


def paired_delta(candidate: dict, baseline: dict, seed: int) -> dict:
    ids = sorted(candidate.keys() & baseline.keys())
    delta = np.asarray([candidate[sid]["meanAngularErrorDeg"] - baseline[sid]["meanAngularErrorDeg"]
                        for sid in ids], dtype=np.float64)
    draws = np.random.default_rng(seed).choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return {"n": len(ids), "meanDifferenceDeg": float(delta.mean()),
            "subjectBootstrapCi95Deg": [float(v) for v in np.quantile(draws, [.025, .975])],
            "candidateBetterSubjects": int((delta < 0).sum()),
            "candidateWorseSubjects": int((delta > 0).sum()),
            "perSubjectDeltaDeg": {sid: float(candidate[sid]["meanAngularErrorDeg"] -
                                              baseline[sid]["meanAngularErrorDeg"])
                                   for sid in ids}}


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Cross-view evaluation requires CUDA")
    train_dirs = sorted((p for p in ROOT.glob("atrain-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[-1]))
    validation_dirs = sorted((p for p in ROOT.glob("zvalidation-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[-1]))
    base, features = feature_cache(train_dirs + validation_dirs, device)
    train_count = len(train_dirs)
    early_ids = [i for i, p in enumerate(train_dirs) if int(p.name.split("-")[-1]) % 5 == 0]
    validation_ids = list(range(train_count, train_count + len(validation_dirs)))
    early_loader = DataLoader(SubjectViews(base, features, early_ids), batch_size=1, shuffle=False, num_workers=0)
    validation_loader = DataLoader(SubjectViews(base, features, validation_ids), batch_size=1,
                                   shuffle=False, num_workers=0)
    model = CrossViewDecoder().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    from train_realdenseface_crossview_dinov2_normal_predictor import score_subjects
    early = score_subjects(model, early_loader, device)
    validation = score_subjects(model, validation_loader, device)
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    paired = {
        "earlyStop": paired_delta(early, baseline["earlyStopPerSubject"], 202612241),
        "validation": paired_delta(validation, baseline["validationPerSubject"], 202612242),
    }
    result = {
        "candidateMethod": "generic DINOv2 frozen features with five-view normalized-grid cross-attention before normal decoding",
        "checkpoint": str(CHECKPOINT),
        "baseline": str(BASELINE),
        "pairedProtocol": "Same cached features, subject split, camera inputs, normal targets and per-subject macro angular error; lower is better. Subject-bootstrap intervals are paired.",
        "crossviewMacroAngleDeg": {"earlyStop": float(np.mean([v["meanAngularErrorDeg"] for v in early.values()])),
                                    "validation": float(np.mean([v["meanAngularErrorDeg"] for v in validation.values()]))},
        "independentViewMacroAngleDeg": {"earlyStop": float(np.mean([v["meanAngularErrorDeg"] for v in baseline["earlyStopPerSubject"].values()])),
                                          "validation": float(np.mean([v["meanAngularErrorDeg"] for v in baseline["validationPerSubject"].values()]))},
        "pairedComparison": paired,
        "crossviewPerSubject": {"earlyStop": early, "validation": validation},
        "limitation": "Normal angular error is a proxy; this result alone cannot establish improved reconstructed-mesh accuracy.",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "crossviewPerSubject"}, indent=2))


if __name__ == "__main__":
    main()

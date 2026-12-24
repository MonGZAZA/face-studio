"""Paired subject-level comparison of normal predictors on fixed validation IDs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


DATA = Path("research-data/skullptor-normal-estimator")
SCRATCH = DATA / "camera_normal_unet_report.json"
PIXEL3DMM = DATA / "dino_camera_normal_predictor_report.json"
GENERIC = DATA / "generic-dinov2-vitb14-normal-predictor-report.json"
OUTPUT = DATA / "normal-predictor-paired-comparison.json"


def load_scores(path: Path, key: str, score_key: str) -> dict[str, float]:
    report = json.loads(path.read_text(encoding="utf-8"))
    return {name: float(row[score_key]) for name, row in report[key].items()}


def compare(candidate: dict[str, float], baseline: dict[str, float], seed: int) -> dict:
    common = sorted(set(candidate) & set(baseline))
    delta = np.asarray([candidate[name] - baseline[name] for name in common], dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(100_000, len(delta)))
    boots = delta[indices].mean(axis=1)
    return {
        "nSubjects": len(common), "subjects": common,
        "candidateMacroDeg": float(np.mean([candidate[name] for name in common])),
        "baselineMacroDeg": float(np.mean([baseline[name] for name in common])),
        "candidateMinusBaselineMeanDeg": float(delta.mean()),
        "candidateMinusBaselineBootstrap95CI": [float(v) for v in np.quantile(boots, [.025, .975])],
        "candidateImprovedSubjects": int((delta < 0).sum()),
        "pairedSubjectDeltasDeg": {name: float(candidate[name] - baseline[name]) for name in common},
    }


def main() -> None:
    scratch = load_scores(SCRATCH, "official_validation_per_subject", "mean_angular_error_deg")
    generic = load_scores(GENERIC, "validationPerSubject", "meanAngularErrorDeg")
    pixel = load_scores(PIXEL3DMM, "validationPerSubject", "meanAngularErrorDeg")
    result = {
        "metric": "macro mean angular error of predicted world-space normals, lower is better",
        "comparisons": {
            "genericDinoV2MinusScratch": compare(generic, scratch, 20281222),
            "pixel3dmmDinoMinusScratchExploratory": compare(pixel, scratch, 20281223),
        },
        "caveat": "Pixel3DMM DINO is potentially contaminated because its official training data include Ava256. Generic DINOv2 is not face-task-finetuned, but exact image overlap in its broad LVD-142M pretraining corpus is unknown.",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Compare median-subset correction with the strongest five-view dense corrector."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
NEW = DATA / "realdenseface-median-dense-correction-predictions.json"
BASELINE = DATA / "realdenseface-anchor-corrected-dense-shape-cues-predictions.json"
OUT = DATA / "realdenseface-median-dense-correction-nasal-metric-comparison.json"
MEASUREMENTS = ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")
SEED = 20261223
BOOTSTRAPS = 50_000


def measures(flat: list[float]) -> dict[str, float]:
    p = np.asarray(flat, dtype=np.float64).reshape(468, 3)
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))
    return {"alarWidthCm": d(129, 358), "noseLengthCm": d(168, 4),
            "nasalHeightCm": d(168, 2), "noseDepthCm": float(abs(p[4, 2] - p[168, 2]))}


def bootstrap(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    means = np.asarray([rng.choice(values, len(values), replace=True).mean()
                        for _ in range(BOOTSTRAPS)])
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def main() -> None:
    new = json.loads(NEW.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    new_rows = {int(r["subject"]): r for r in new["rows"]}
    old_rows = {int(r["subject"]): r for r in baseline["rows"]}
    subjects = sorted(set(new_rows) & set(old_rows))
    results = {}
    for offset, metric in enumerate(MEASUREMENTS):
        per_subject = []
        for sid in subjects:
            nr, br = new_rows[sid], old_rows[sid]
            new_target = measures(nr["targetPositionsCm"])[metric]
            old_target = measures(br["targetPositionsCm"])[metric]
            new_ape = abs(measures(nr["blendedPositionsCm"])[metric] / new_target - 1) * 100
            old_ape = abs(measures(br["blendedPositionsCm"])[metric] / old_target - 1) * 100
            per_subject.append({"subject": sid, "medianSubsetApePercent": new_ape,
                                "fiveViewDenseCorrectionApePercent": old_ape,
                                "pairedDifferencePp": new_ape - old_ape})
        deltas = np.asarray([r["pairedDifferencePp"] for r in per_subject])
        results[metric] = {"medianSubsetMeanApePercent": float(np.mean([
            r["medianSubsetApePercent"] for r in per_subject])),
            "fiveViewDenseCorrectionMeanApePercent": float(np.mean([
                r["fiveViewDenseCorrectionApePercent"] for r in per_subject])),
            "medianSubsetMinusFiveViewMeanPp": float(deltas.mean()),
            "pairedSubjectBootstrap95Pp": bootstrap(deltas, SEED + offset),
            "perSubject": per_subject}
    result = {
        "dataset": "RealDenseFace-Ava256 held-out validation",
        "subjects": subjects,
        "comparison": "Median of all 26 two-or-more-view Face Studio meshes plus dense-shape correction versus the strongest existing five-view dense-shape correction.",
        "metricProtocol": "For each method, absolute percentage error is computed for a mesh-derived measurement against measurements of that row's scan-mapped 468-point target in the same source frame. These endpoint correspondences remain exploratory; each method is compared on the same held-out identities. CI is paired subject bootstrap.",
        "metrics": results,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {x: v for x, v in m.items() if x != "perSubject"}
                      for k, m in results.items()}, indent=2))


if __name__ == "__main__":
    main()

"""Apply a RealDenseFace-train-only nose-component ratio model to 3dMDLab."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MODEL_PATH = DATA / "dense-benchmark" / "realdenseface-face-studio-same-domain-ratio.json"
MESHES = DATA / "3dmdlab-face-studio-meshes.json"
REFERENCE = DATA / "dense-benchmark" / "3dmdlab-face-studio-surface-comparison.json"
OUTPUT = DATA / "dense-benchmark" / "3dmdlab-realdenseface-component-ratio-transfer.json"


def ci_subject(delta: np.ndarray) -> list[float]:
    rng = np.random.default_rng(20261227)
    boot = rng.choice(delta, size=(50_000, len(delta)), replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(boot, [.025, .975])]


def main() -> None:
    model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))["validation"]["preselectedComponentTransferModel"]
    mesh = json.loads(MESHES.read_text(encoding="utf-8"))
    scan = json.loads(REFERENCE.read_text(encoding="utf-8"))
    predictions = {}
    for row in mesh["rows"]:
        points = np.asarray(row["geometry"]["positionsCm"], dtype=float).reshape(-1, 3)
        dist = lambda a, b: float(np.linalg.norm(points[a] - points[b]))
        eye = dist(133, 362)
        features = np.log(np.asarray([[dist(168, 4) / eye,
                                       dist(168, 2) / eye,
                                       abs(points[4, 2] - points[168, 2]) / eye]], dtype=float))
        z = (features - np.asarray(model["mean"])) / np.asarray(model["scale"])
        prediction = float(np.exp(np.column_stack((np.ones(len(z)), z)) @ np.asarray(model["beta"]))[0])
        predictions[int(row["subject"])] = prediction

    by_subject: dict[int, dict[str, list[float]]] = {}
    for row in scan["rows"]:
        subject = int(row["subject"])
        record = by_subject.setdefault(subject, {name: [] for name in ("raw", "transferred", "uv")})
        truth = float(row["scanRatio"])
        record["raw"].append(abs(float(row["predictedRatios"]["Face Studio"]) / truth - 1) * 100)
        record["transferred"].append(abs(predictions[subject] / truth - 1) * 100)
        record["uv"].append(abs(float(row["predictedRatios"]["UVFaceFusion"]) / truth - 1) * 100)

    summary = {}
    for method in ("raw", "transferred", "uv"):
        per_subject = np.asarray([np.mean(values[method]) for _, values in sorted(by_subject.items())])
        summary[method] = {"subjects": len(per_subject), "scans": len(scan["rows"]), "mapePercent": float(per_subject.mean())}
    delta = np.asarray([np.mean(values["transferred"]) - np.mean(values["uv"]) for _, values in sorted(by_subject.items())])
    output = {"dataset": "iBUG 3dMDLab_real", "training": "RealDenseFace-Ava256 official train; 232 complete Face Studio five-view subjects; no 3dMDLab labels used in fit or feature selection",
              "model": "component_ridge lambda=1 on log(noseLength/IWD), log(nasalHeight/IWD), log(noseDepth/IWD); selected within this feature family by RealDenseFace five-fold subject CV",
              "aggregation": "score repeated scan captures within subject before subject-level MAPE and bootstrap",
              "results": summary,
              "transferredMinusUVFaceFusionMeanDeltaPp": float(delta.mean()),
              "transferredMinusUVFaceFusionSubjectBootstrapCi95Pp": ci_subject(delta),
              "predictedRatiosBySubject": predictions,
              "limitations": ["Only four independent people and eight registered scan captures.",
                              "This is a ratio-transfer test, not a full-surface mesh score.",
                              "The component-only model family was not the overall RealDenseFace training-CV winner; this is a preselected secondary transfer pilot, not a model-selection claim."]}
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"results": summary, "transferredMinusUVFaceFusionMeanDeltaPp": output["transferredMinusUVFaceFusionMeanDeltaPp"],
                      "ci95Pp": output["transferredMinusUVFaceFusionSubjectBootstrapCi95Pp"], "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()

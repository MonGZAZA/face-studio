"""Score the Python scan-anchor PCA/ridge correction on frozen Pan Shot meshes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_realdenseface_anchor_corrected_shape import ratio
from score_realdenseface_calibrated_uv_triangulation import DATA, TARGETS_PATH
from score_realdenseface_dense_uv_correction import fit_model, predict


def bootstrap(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draw = values[rng.integers(0, len(values), size=(30_000, len(values)))].mean(axis=1)
    return [float(v) for v in np.quantile(draw, [.025, .975])]


def main() -> None:
    targets = json.loads((DATA / "realdenseface-anchor-corrected-training-targets.json").read_text())
    raw_data = json.loads((DATA / "realdenseface-anchor-corrected-panshot-raw-inputs.json").read_text())
    train_rows = targets["rows"]
    x = np.asarray([row["observedPositionsCm"] for row in train_rows], dtype=np.float64)
    y = np.asarray([row["targetPositionsCm"] for row in train_rows], dtype=np.float64)
    selected = targets["ratioSelected"]
    model = fit_model(x, y, np.zeros((len(x), 468, 4), dtype=np.float64),
                      float(selected["ridge"]), "coordinates", int(selected["rank"]))

    old_report = json.loads((DATA / "realdenseface-shape-correction-panshot-transfer.json").read_text())
    datasets = {}
    for dataset_index, (dataset, rows) in enumerate(raw_data["rows"].items()):
        old_rows = {int(row["subject"]): row for row in old_report["datasets"][dataset]["rows"]}
        scored = []
        for row in rows:
            subject = int(row["subject"])
            observed = np.asarray(row["rawPositionsCm"], dtype=np.float64).reshape(1, 468 * 3)
            corrected = predict(model, observed, np.zeros((1, 468, 4), dtype=np.float64))[0]
            raw_ratio = ratio(observed[0])
            corrected_ratio = ratio(corrected)
            reference = float(row["referenceRatio"])
            old_raw = float(old_rows[subject]["rawRatio"])
            if abs(raw_ratio - old_raw) > 1e-10:
                raise ValueError(f"{dataset}/{subject}: raw mesh mismatch vs established transfer scorer")
            displacement = np.linalg.norm((corrected - observed[0]).reshape(468, 3), axis=1) * 10
            scored.append({"subject": subject, "referenceRatio": reference,
                           "referenceInterval": row["referenceInterval"],
                           "rawRatio": float(raw_ratio), "correctedRatio": float(corrected_ratio),
                           "rawApePercent": float(abs(raw_ratio / reference - 1) * 100),
                           "correctedApePercent": float(abs(corrected_ratio / reference - 1) * 100),
                           "meanMeshDisplacementMm": float(displacement.mean())})
        delta = np.asarray([row["correctedApePercent"] - row["rawApePercent"] for row in scored])
        interval_draws = np.empty(30_000, dtype=np.float64)
        rng = np.random.default_rng(20261231 + dataset_index)
        for draw in range(len(interval_draws)):
            errors = []
            for row in scored:
                lo, hi = row["referenceInterval"]
                truth = rng.uniform(lo, hi)
                errors.append((abs(row["correctedRatio"] / truth - 1) -
                               abs(row["rawRatio"] / truth - 1)) * 100)
            interval_draws[draw] = np.mean(errors)
        datasets[dataset] = {
            "subjects": len(scored),
            "rawMapePercent": float(np.mean([row["rawApePercent"] for row in scored])),
            "correctedMapePercent": float(np.mean([row["correctedApePercent"] for row in scored])),
            "correctedMinusRawMapePp": float(delta.mean()),
            "pairedBootstrap95CiPp": bootstrap(delta, 20261232 + dataset_index),
            "intervalSampledDelta95CiPp": [float(v) for v in np.quantile(interval_draws, [.025, .975])],
            "subjectsImproved": int(np.sum(delta < 0)),
            "meanMeshDisplacementMm": float(np.mean([row["meanMeshDisplacementMm"] for row in scored])),
            "perSubject": scored,
        }
    result = {
        "method": "RealDenseFace scan-anchor-corrected PCA/ridge mesh supervision, frozen on Pan Shot; ratios measured from returned 468-point meshes",
        "trainingSubjects": targets["subjects"], "selected": selected,
        "protocol": "Rank and ridge selected by five-fold subject-held-out CV on the official RealDenseFace train split. Fit the exact Python PCA/ridge scorer on all 232 training subjects; score two disjoint Pan Shot cohorts. Five-view image hashes were checked, raw fusion meshes match the established phone-transfer scorer exactly, and no phone labels entered fitting or selection.",
        "datasets": datasets,
    }
    output = DATA / "realdenseface-anchor-corrected-panshot-transfer.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "datasets"} |
        {"datasets": {key: {name: value[name] for name in ("subjects", "rawMapePercent", "correctedMapePercent", "correctedMinusRawMapePp", "pairedBootstrap95CiPp", "intervalSampledDelta95CiPp", "subjectsImproved", "meanMeshDisplacementMm")}
                       for key, value in datasets.items()}}, indent=2))


if __name__ == "__main__":
    main()

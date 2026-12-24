"""Paired validation comparison for the frozen local nose/mouth residual."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import experiment_uvfacefusion_three_view_vertex_corrector as exp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
LOCAL = DATA / "uvfacefusion-three-view-local-region-residual.json"
GLOBAL = DATA / "uvfacefusion-3-view-vertex-corrector-0-1-2.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
OUT = DATA / "uvfacefusion-three-view-local-region-residual-score.json"


def errors(meshes: np.ndarray, source: np.ndarray, target: np.ndarray,
           rows: list[dict]) -> dict[str, np.ndarray]:
    aligned, truth = exp.aligned_for_score(meshes, source, target, rows)
    values = {"whole468": np.linalg.norm(aligned - truth, axis=2).mean(axis=1) * 10.0,
              "nose12": np.linalg.norm(aligned[:, exp.NOSE] - truth[:, exp.NOSE], axis=2).mean(axis=1) * 10.0,
              "mouth2": np.linalg.norm(aligned[:, exp.MOUTH] - truth[:, exp.MOUTH], axis=2).mean(axis=1) * 10.0}
    return values


def paired(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = candidate - baseline
    rng = np.random.default_rng(seed)
    draws = delta[rng.integers(0, len(delta), size=(30_000, len(delta)))].mean(axis=1)
    return {"candidateMinusBaselineMeanMm": float(delta.mean()),
            "subjectBootstrap95Mm": [float(v) for v in np.quantile(draws, [.025, .975])],
            "subjectsImproved": int(np.sum(delta < 0)),
            "subjectsWorsened": int(np.sum(delta > 0))}


def main() -> None:
    exp.VIEWS = (0, 1, 2)
    local_data = json.loads(LOCAL.read_text(encoding="utf-8"))
    global_data = json.loads(GLOBAL.read_text(encoding="utf-8"))
    rows = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]
    local_rows = local_data["validationPredictions"]
    global_rows = global_data["predictions"]
    if [int(r["subject"]) for r in local_rows] != [int(r["subject"]) for r in rows]:
        raise ValueError("Local validation predictions do not match the frozen validation split")
    global_by_id = {int(r["subject"]): r for r in global_rows}
    source = np.asarray([np.asarray(r["baselinePositionsCm"]).reshape(468, 3) for r in local_rows])
    local = np.asarray([np.asarray(r["localizedPositionsCm"]).reshape(468, 3) for r in local_rows])
    guarded = np.asarray([np.asarray(global_by_id[int(r["subject"])]
                                    ["topologyGuardedPositionsCm"]).reshape(468, 3) for r in local_rows])
    target = np.asarray([exp.corrected_target(row).reshape(468, 3) for row in rows])
    baseline_errors = errors(source, source, target, rows)
    local_errors = errors(local, source, target, rows)
    global_errors = errors(guarded, source, target, rows)
    comparisons = {}
    for metric in ("whole468", "nose12", "mouth2"):
        comparisons[metric] = {
            "localizedVsFaceStudio": paired(local_errors[metric], baseline_errors[metric], 20261251),
            "localizedVsGlobalGuarded": paired(local_errors[metric], global_errors[metric], 20261252),
        }
    output = {"dataset": "Reused 11-subject RealDenseFace registered-scan validation",
              "subjects": len(rows), "selectedConfig": local_data["finalRegionConfig"],
              "meansMaeMm": {"faceStudio": {k: float(v.mean()) for k, v in baseline_errors.items()},
                             "localized": {k: float(v.mean()) for k, v in local_errors.items()},
                             "globalTopologyGuarded": {k: float(v.mean()) for k, v in global_errors.items()}},
              "pairedComparisons": comparisons,
              "limitations": ["The validation identities have prior project reuse and were not used for local-region selection.",
                              "Targets are registered scan-derived 468-point correspondences, not raw scan surfaces.",
                              "The paired intervals summarize this small reused cohort and are not independent final-test evidence."]}
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()

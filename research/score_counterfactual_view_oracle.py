"""Score the RealDenseFace five-view subset oracle.

This is an analysis-only upper bound.  It searches all 26 subsets of the same
five captured views and uses the held-out registered target to choose the best
subset per subject.  The target is never used by a deployable model; the oracle
quantifies whether view selection has enough signal to justify a learned
counterfactual-view method.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SUBSETS = DATA / "realdenseface-view-subset-scan-ablation.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
ANCHOR_IDS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def ratio(vertices: np.ndarray) -> float:
    return float(np.linalg.norm(vertices[ANCHOR_IDS[0]] - vertices[ANCHOR_IDS[1]]) /
                 np.linalg.norm(vertices[ANCHOR_IDS[2]] - vertices[ANCHOR_IDS[3]]))


def ape_percent(prediction: float, reference: float) -> float:
    return float(abs(prediction / reference - 1.0) * 100.0)


def bootstrap(values: np.ndarray, seed: int = 20261217) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(50_000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def summarise(values: np.ndarray) -> dict[str, object]:
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "bootstrap95": bootstrap(values)}


def main() -> None:
    subset_doc = json.loads(SUBSETS.read_text(encoding="utf-8"))
    target_doc = json.loads(TARGETS.read_text(encoding="utf-8"))
    target_rows = {}
    for split, block in target_doc["datasets"].items():
        for row in block["rows"]:
            target_rows[(split, str(row["subject"]))] = row

    report = {
        "protocol": {
            "description": "All 26 subsets of the same five photos are evaluated; fixed five-view output is the baseline.",
            "baselineId": "0-1-2-3-4",
            "oracleSelection": "per-subject minimum error using the registered scan target",
            "oracleIsDeployable": False,
            "anchorIds": ANCHOR_IDS.tolist(),
            "units": {"meshError": "mm", "ratioError": "absolute percentage error"},
        },
        "datasets": {},
    }

    for split, block in subset_doc["datasets"].items():
        rows_out = []
        for item in block["rows"]:
            target = target_rows[(split, str(item["subject"]))]
            target_vertices = np.asarray(target["targetPositionsCm"], dtype=float).reshape(-1, 3)
            reference_ratio = float(item["referenceRatio"])
            evaluated = []
            for candidate in item["predictions"]:
                vertices = np.asarray(candidate["positionsCm"], dtype=float).reshape(-1, 3)
                vertex_rmse_mm = float(np.sqrt(np.mean(np.sum((vertices - target_vertices) ** 2, axis=1))) * 10.0)
                vertex_mean_mm = float(np.mean(np.linalg.norm(vertices - target_vertices, axis=1)) * 10.0)
                predicted_ratio = ratio(vertices)
                evaluated.append({
                    "id": candidate["id"], "views": candidate["views"],
                    "ratio": predicted_ratio, "ratioApePercent": ape_percent(predicted_ratio, reference_ratio),
                    "vertexRmseMm": vertex_rmse_mm, "vertexMeanErrorMm": vertex_mean_mm,
                })
            baseline = next(row for row in evaluated if row["id"] == "0-1-2-3-4")
            ratio_oracle = min(evaluated, key=lambda row: row["ratioApePercent"])
            geometry_oracle = min(evaluated, key=lambda row: row["vertexRmseMm"])
            rows_out.append({
                "subject": item["subject"], "referenceRatio": reference_ratio,
                "baseline": baseline, "ratioOracle": ratio_oracle, "geometryOracle": geometry_oracle,
                "ratioOracleGainPp": baseline["ratioApePercent"] - ratio_oracle["ratioApePercent"],
                "geometryOracleGainMm": baseline["vertexRmseMm"] - geometry_oracle["vertexRmseMm"],
                "evaluated": evaluated,
            })

        def values(key: str, which: str = "baseline") -> np.ndarray:
            return np.asarray([row[which][key] for row in rows_out], dtype=float)

        base_ratio = values("ratioApePercent")
        oracle_ratio = values("ratioApePercent", "ratioOracle")
        base_geom = values("vertexRmseMm")
        oracle_geom = values("vertexRmseMm", "geometryOracle")
        report["datasets"][split] = {
            "subjects": len(rows_out),
            "baseline": {"ratioApePercent": summarise(base_ratio), "vertexRmseMm": summarise(base_geom)},
            "ratioOracle": {"ratioApePercent": summarise(oracle_ratio),
                            "gainPp": summarise(base_ratio - oracle_ratio),
                            "subjectsImproved": int(np.sum(oracle_ratio < base_ratio)),
                            "selectedIds": {k: sum(r["ratioOracle"]["id"] == k for r in rows_out)
                                            for k in sorted({r["ratioOracle"]["id"] for r in rows_out})}},
            "geometryOracle": {"vertexRmseMm": summarise(oracle_geom),
                               "gainMm": summarise(base_geom - oracle_geom),
                               "subjectsImproved": int(np.sum(oracle_geom < base_geom)),
                               "selectedIds": {k: sum(r["geometryOracle"]["id"] == k for r in rows_out)
                                               for k in sorted({r["geometryOracle"]["id"] for r in rows_out})}},
            "rows": rows_out,
        }

    output = DATA / "realdenseface-counterfactual-view-oracle.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for split, block in report["datasets"].items():
        print(split, "n=", block["subjects"],
              "baseline_ratio_mape=", round(block["baseline"]["ratioApePercent"]["mean"], 4),
              "ratio_oracle=", round(block["ratioOracle"]["ratioApePercent"]["mean"], 4),
              "ratio_gain_pp=", round(block["ratioOracle"]["gainPp"]["mean"], 4),
              "baseline_rmse_mm=", round(block["baseline"]["vertexRmseMm"]["mean"], 4),
              "geometry_oracle_rmse_mm=", round(block["geometryOracle"]["vertexRmseMm"]["mean"], 4),
              "geometry_gain_mm=", round(block["geometryOracle"]["gainMm"]["mean"], 4))
    print(output)


if __name__ == "__main__":
    main()

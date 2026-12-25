"""Score the actual five-photo alternatives from 24 RealDenseFace cameras."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
INPUT = DATA / "realdenseface-validation-alternative-five.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
ANCHOR_IDS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def ratio(vertices: np.ndarray) -> float:
    return float(np.linalg.norm(vertices[ANCHOR_IDS[0]] - vertices[ANCHOR_IDS[1]]) /
                 np.linalg.norm(vertices[ANCHOR_IDS[2]] - vertices[ANCHOR_IDS[3]]))


def ape(predicted: float, reference: float) -> float:
    return float(abs(predicted / reference - 1.0) * 100.0)


def bootstrap(values: np.ndarray, seed: int = 20261218) -> list[float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, (50_000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def stats(values: list[float] | np.ndarray) -> dict[str, object]:
    x = np.asarray(values, dtype=float)
    return {"mean": float(x.mean()), "median": float(np.median(x)),
            "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "bootstrap95": bootstrap(x)}


def main() -> None:
    doc = json.loads(INPUT.read_text(encoding="utf-8"))
    target_doc = json.loads(TARGETS.read_text(encoding="utf-8"))
    target_rows = {str(row["subject"]): row for row in target_doc["datasets"]["validation"]["rows"]}
    scored = []
    for row in doc["datasets"]["validation"]["rows"]:
        target = target_rows[str(row["subject"])]
        target_vertices = np.asarray(target["targetPositionsCm"], dtype=float).reshape(-1, 3)
        candidates = []
        for candidate in row["predictions"]:
            vertices = np.asarray(candidate["positionsCm"], dtype=float).reshape(-1, 3)
            predicted_ratio = ratio(vertices)
            candidates.append({"id": candidate["id"], "views": candidate["views"],
                               "ratio": predicted_ratio,
                               "ratioApePercent": ape(predicted_ratio, row["referenceRatio"]),
                               "vertexRmseMm": float(np.sqrt(np.mean(np.sum((vertices - target_vertices) ** 2, axis=1))) * 10),
                               "vertexMeanErrorMm": float(np.mean(np.linalg.norm(vertices - target_vertices, axis=1)) * 10)})
        baseline = next(c for c in candidates if c["id"] == "baseline")
        ratio_oracle = min(candidates, key=lambda c: c["ratioApePercent"])
        geometry_oracle = min(candidates, key=lambda c: c["vertexRmseMm"])
        scored.append({"subject": row["subject"], "baseline": baseline,
                       "ratioOracle": ratio_oracle, "geometryOracle": geometry_oracle,
                       "ratioOracleGainPp": baseline["ratioApePercent"] - ratio_oracle["ratioApePercent"],
                       "geometryOracleGainMm": baseline["vertexRmseMm"] - geometry_oracle["vertexRmseMm"],
                       "candidates": candidates})
    base_ratio = [r["baseline"]["ratioApePercent"] for r in scored]
    oracle_ratio = [r["ratioOracle"]["ratioApePercent"] for r in scored]
    base_geom = [r["baseline"]["vertexRmseMm"] for r in scored]
    oracle_geom = [r["geometryOracle"]["vertexRmseMm"] for r in scored]
    report = {
        "protocol": {"candidateCount": doc["candidateCount"],
                     "baseline": "same original five camera IDs, rerun with the same production fusion",
                     "oracle": "best five-photo candidate per subject after reading registered target",
                     "oracleIsDeployable": False, "anchorIds": ANCHOR_IDS.tolist()},
        "validation": {
            "subjects": len(scored),
            "baseline": {"ratioApePercent": stats(base_ratio), "vertexRmseMm": stats(base_geom)},
            "ratioOracle": {"ratioApePercent": stats(oracle_ratio),
                            "gainPp": stats(np.asarray(base_ratio) - np.asarray(oracle_ratio)),
                            "subjectsImproved": int(np.sum(np.asarray(oracle_ratio) < np.asarray(base_ratio))),
                            "selectedIds": {k: sum(r["ratioOracle"]["id"] == k for r in scored)
                                            for k in sorted({r["ratioOracle"]["id"] for r in scored})}},
            "geometryOracle": {"vertexRmseMm": stats(oracle_geom),
                               "gainMm": stats(np.asarray(base_geom) - np.asarray(oracle_geom)),
                               "subjectsImproved": int(np.sum(np.asarray(oracle_geom) < np.asarray(base_geom))),
                               "selectedIds": {k: sum(r["geometryOracle"]["id"] == k for r in scored)
                                               for k in sorted({r["geometryOracle"]["id"] for r in scored})}},
            "rows": scored,
        },
    }
    output = DATA / "realdenseface-validation-alternative-five-oracle.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    v = report["validation"]
    print(json.dumps({"subjects": v["subjects"],
                      "baselineRatioApe": v["baseline"]["ratioApePercent"]["mean"],
                      "ratioOracleApe": v["ratioOracle"]["ratioApePercent"]["mean"],
                      "ratioGainPp": v["ratioOracle"]["gainPp"]["mean"],
                      "baselineGeometryMm": v["baseline"]["vertexRmseMm"]["mean"],
                      "geometryOracleMm": v["geometryOracle"]["vertexRmseMm"]["mean"],
                      "geometryGainMm": v["geometryOracle"]["gainMm"]["mean"]}, indent=2))
    print(output)


if __name__ == "__main__":
    main()

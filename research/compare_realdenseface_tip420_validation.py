from __future__ import annotations
import itertools, json
import argparse
from pathlib import Path
import numpy as np
from topology_guard import topology_guard_blend

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SOURCE = DATA / "realdenseface-two-view-learned-local-nasal-residual-tip420-predictions.json"
OUTPUT = DATA / "realdenseface-two-view-tip420-validation-comparison.json"


def measurements(points: np.ndarray, tip: int) -> dict[str, float]:
    p = points.reshape(468, 3)
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))
    return {"alarWidthCm": d(129, 358), "noseLengthCm": d(168, tip),
            "nasalHeightCm": d(168, 2), "noseDepthCm": float(abs(p[tip, 2] - p[168, 2])),
            "noseWidthRatio": d(129, 358) / max(d(133, 362), 1e-12)}


def tip_projection(points: np.ndarray, target: np.ndarray, tip: int) -> float:
    pred = points.reshape(468, 3)
    truth = target.reshape(468, 3)
    eye = truth[np.asarray((33, 133, 362, 263))]
    center = eye.mean(axis=0)
    _, _, vh = np.linalg.svd(eye - center, full_matrices=False)
    normal = vh[-1]
    if np.dot(truth[tip] - center, normal) < 0:
        normal = -normal
    return float(abs(abs(np.dot(pred[tip] - center, normal)) - abs(np.dot(truth[tip] - center, normal))))


def summarize(deltas: np.ndarray) -> dict:
    boot = np.random.default_rng(90421).choice(deltas, (30_000, len(deltas)), replace=True).mean(axis=1)
    exact = [abs(float(np.mean(deltas * np.asarray(s)))) for s in itertools.product((-1., 1.), repeat=len(deltas))]
    return {"meanCandidateMinusRaw": float(deltas.mean()),
            "subjectDeltas": deltas.tolist(),
            "subjectBootstrapCi95": [float(x) for x in np.quantile(boot, (.025, .975))],
            "exactTwoSidedSignFlipP": float(np.mean(np.asarray(exact) >= abs(float(deltas.mean())) - 1e-12))}


def main(source: Path = SOURCE, output: Path = OUTPUT, candidate_key: str = "jointSelectedPositionsCm") -> None:
    data = json.loads(source.resolve().read_text(encoding="utf-8"))
    rows = []
    for r in data["rows"]:
        raw = np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3)
        candidate = np.asarray(r[candidate_key], dtype=np.float64).reshape(468, 3)
        target = np.asarray(r["targetPositionsCm"], dtype=np.float64).reshape(468, 3)
        guarded, guard_scale, guard_diagnostics = topology_guard_blend(raw, candidate, np.asarray(r["triangles"], dtype=np.int64))
        per = {"subject": int(r["subject"]), "topologyGuardScale": guard_scale,
               "topologyGuardDiagnostics": guard_diagnostics, "raw": {}, "candidate": {}, "topologyGuarded": {}}
        for method, pred in (("raw", raw), ("candidate", candidate), ("topologyGuarded", guarded)):
            per[method]["wholeVertexMaeMm"] = float(np.linalg.norm(pred - target, axis=1).mean() * 10)
            mm = measurements(pred, 420); truth = measurements(target, 420)
            for key in ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm"):
                per[method][key + "MaeMm"] = abs(mm[key] - truth[key]) * 10
            per[method]["tipProjectionMaeMm"] = tip_projection(pred, target, 420) * 10
            per[method]["ratioApePercent"] = abs(mm["noseWidthRatio"] / truth["noseWidthRatio"] - 1) * 100
        rows.append(per)
    metric_names = tuple(k for k in rows[0]["raw"])
    summary = {}
    for metric in metric_names:
        raw_values = np.asarray([r["raw"][metric] for r in rows])
        cand_values = np.asarray([r["candidate"][metric] for r in rows])
        guarded_values = np.asarray([r["topologyGuarded"][metric] for r in rows])
        summary[metric] = {"rawMean": float(raw_values.mean()), "candidateMean": float(cand_values.mean()),
                          **summarize(cand_values - raw_values),
                          "topologyGuardedMean": float(guarded_values.mean()),
                          "topologyGuardedMinusRaw": summarize(guarded_values - raw_values)}
    report = {"dataset": "RealDenseFace-Ava256 official validation split", "subjects": len(rows),
              "method": f"Frozen two-view low-rank nasal corrector selected only on RealDenseFace train folds; {candidate_key}; endpoint 420 sensitivity",
              "tipVertex": 420,
        "limitations": ["The 11 validation identities have appeared in earlier project development; this is not a fresh untouched cohort.", "Only the endpoint correspondence and selected correction parameters changed; this is not a production model change.", "Validation cannot resolve cross-capture transfer, which is evaluated separately on the small reused 3dMDLab cohort."],
              "summary": summary, "perSubject": rows}
    output = output.resolve()
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "summary": summary}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--candidate-key", default="jointSelectedPositionsCm")
    args = parser.parse_args()
    main(args.input, args.output, args.candidate_key)

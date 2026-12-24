"""Apply a scan-independent topology gate to nested 3DWF corrections."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SCORE_FILE = DATA / "3dwf-nested-sensor-shape-correction.json"
MESH_FILE = DATA / "3dwf-full-fusion-meshes.json"
EXPORT_FILE = DATA / "3dwf-nested-sensor-shape-correction-meshes" / "meshes-and-measurements.json"
TOPOLOGY = DATA / "3dwf-dense-pilot-meshes.json"
ARCHIVE = DATA / "3dwf-2k.zip"
OUTPUT = DATA / "3dwf-topology-gated-sensor-correction.json"
sys.path.insert(0, str(ROOT / "research"))
from evaluate_3dwf_nested_sensor_shape_correction import score  # noqa: E402
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402


def topology_ok(base: np.ndarray, candidate: np.ndarray, faces: np.ndarray,
                min_area_ratio: float = .2, max_area_ratio: float = 5.) -> tuple[bool, dict]:
    b, c = base[faces], candidate[faces]
    bn = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
    cn = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    ba = np.linalg.norm(bn, axis=1)
    ca = np.linalg.norm(cn, axis=1)
    ratios = ca / np.maximum(ba, 1e-12)
    flips = int(((np.einsum("ij,ij->i", bn, cn) < 0) & (ba > 1e-10)).sum())
    degenerate = int((ca <= 1e-10).sum())
    valid = (flips == 0 and degenerate == 0 and float(ratios.min()) >= min_area_ratio
             and float(ratios.max()) <= max_area_ratio)
    return valid, {"triangleFlips": flips, "degenerateTriangles": degenerate,
                   "areaRatioMin": float(ratios.min()), "areaRatioMax": float(ratios.max())}


def paired_ci(delta: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    sample = rng.choice(delta, (20_000, len(delta)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(sample, [.025, .975])]


def main() -> None:
    report = json.loads(SCORE_FILE.read_text(encoding="utf-8"))
    original = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    exported = json.loads(EXPORT_FILE.read_text(encoding="utf-8"))
    faces = np.asarray(exported["topology"], dtype=np.int64)
    base_rows = {int(r["subject"]): np.asarray(r["positionsCm"], dtype=np.float64).reshape(-1, 3)
                 for r in original["rows"]}
    candidates = {int(r["subject"]): np.asarray(r["positionsCm"], dtype=np.float64)
                  for r in exported["meshes"]}
    clouds, marks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in base_rows:
            clouds[sid] = parse_cloud(archive, sid)
            marks[sid] = parse_landmarks(archive, sid)

    rows = []
    for sid in sorted(base_rows):
        base, full = base_rows[sid], candidates[sid]
        delta = full - base
        selected = None
        for alpha in np.linspace(1., 0., 41):
            candidate = base + alpha * delta
            ok, quality = topology_ok(base, candidate, faces)
            if ok:
                selected = (float(alpha), candidate, quality)
                break
        if selected is None:
            raise RuntimeError(f"No valid line-search value found for subject {sid}")
        alpha, candidate, quality = selected
        baseline_score = score(base, faces, clouds[sid], marks[sid], sid)
        gated_score = score(candidate, faces, clouds[sid], marks[sid], sid)
        rows.append({"subject": sid, "topologyGateAlpha": alpha,
                     "nestedCorrectionAlpha": float(report["selectedCandidatePerSubject"][str(sid)]["candidateAlpha"]),
                     "topology": quality, "baseline": baseline_score,
                     "topologyGated": gated_score})

    summary = {}
    for i, metric in enumerate(("symmetricMeanPercentIod", "scanToMeshMeanPercentIod",
                                "meshToScanMeanPercentIod", "noseTipErrorPercentIod",
                                "oppositeMouthCornerErrorPercentIod")):
        before = np.asarray([r["baseline"][metric] for r in rows])
        after = np.asarray([r["topologyGated"][metric] for r in rows])
        delta = after - before
        summary[metric] = {"baselineMean": float(before.mean()), "candidateMean": float(after.mean()),
                           "candidateMinusBaseline": float(delta.mean()),
                           "subjectBootstrap95": paired_ci(delta, 202612240 + i),
                           "subjectsImproved": int((delta < 0).sum()),
                           "subjectsWorsened": int((delta > 0).sum())}
    output = {"dataset": "3DWF low-resolution Kinect 2K point clouds",
              "method": "nested train-only median sensor correction with a label-free per-mesh triangle validity line search",
              "topologyGate": "largest alpha in [0,1] on 0.025 grid with zero flipped/degenerate triangles and all triangle area ratios in [0.2,5]",
              "n": len(rows), "summary": summary,
              "gateAlphaMean": float(np.mean([r["topologyGateAlpha"] for r in rows])),
              "gateAlphaMedian": float(np.median([r["topologyGateAlpha"] for r in rows])),
              "subjectsReducedBelowFullCorrection": int(sum(r["topologyGateAlpha"] < 1 for r in rows)),
              "meshRatioAccuracyScored": False, "rows": rows}
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "n": len(rows), "summary": summary,
                      "gateAlphaMean": output["gateAlphaMean"],
                      "gateAlphaMedian": output["gateAlphaMedian"],
                      "subjectsReducedBelowFullCorrection": output["subjectsReducedBelowFullCorrection"]}, indent=2))


if __name__ == "__main__":
    main()

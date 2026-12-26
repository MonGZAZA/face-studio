"""Evaluate a fixed PN triangle intervention and exact ratio gap ledgers on RDF."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "artifacts/paper_studies"
OUT = ROOT / "artifacts/external_benchmarks/ratio_secant_gap.json"
ANCHORS = np.array([129, 358, 133, 362])
SPLITS = {"oof": ("tr", 232), "locked": ("va", 11)}


def ratio(points):
    return np.linalg.norm(points[..., 0, :] - points[..., 1, :], axis=-1) / np.linalg.norm(
        points[..., 2, :] - points[..., 3, :], axis=-1
    )


def ape(prediction, reference):
    return 100 * np.abs(prediction / reference - 1)


def cross_faces(mesh, faces):
    a, b, c = np.moveaxis(mesh[faces], 1, 0)
    return np.cross(b - a, c - a)


def anchor_charts(template, faces):
    charts = []
    for anchor, direction in zip(ANCHORS, (-1, 1, 1, -1), strict=True):
        incident = faces[np.any(faces == anchor, axis=1)]
        face = max(incident, key=lambda f: direction * template[f, 0].mean())
        charts.append(np.roll(face, -int(np.flatnonzero(face == anchor)[0])))
    return np.stack(charts)


def pn_anchors(mesh, faces, charts):
    normals = np.zeros_like(mesh)
    for corner in faces.T:
        np.add.at(normals, corner, cross_faces(mesh, faces))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    points = mesh[charts]
    n = normals[charts]
    edges = {}
    for i, j in ((0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)):
        a, b = points[:, i], points[:, j]
        tangent_offset = ((b - a) * n[:, i]).sum(axis=1, keepdims=True) * n[:, i]
        edges[i, j] = (2 * a + b - tangent_offset) / 3
    edge_mean = np.mean(list(edges.values()), axis=0)
    center = 1.5 * edge_mean - 0.5 * points.mean(axis=1)

    def pn(w):
        return (np.einsum("i,eij->ej", w**3, points)
                + sum(3 * w[i]**2 * w[j] * edge for (i, j), edge in edges.items())
                + 6 * np.prod(w) * center)

    w = np.array([0.8, 0.1, 0.1])
    curved = pn(w)
    # Test orientation at the evaluated patch coordinates. No remeshing occurs.
    eps = 1e-5
    u, v = np.array([-eps, eps, 0]), np.array([-eps, 0, eps])
    normal = np.cross(pn(w+u)-pn(w-u), pn(w+v)-pn(w-v))
    if np.any(np.sum(normal * cross_faces(mesh, charts), axis=1) <= 0):
        raise AssertionError("PN endpoint chart orientation reversal")
    return np.einsum("i,eij->ej", w, points), curved


def ledger(scan, target_vertex, target_flat, target_pn, pred_vertex, pred_flat, pred_pn):
    gap = ape(pred_vertex, scan) - ape(pred_vertex, target_vertex)
    flat_gap = ape(pred_flat, scan) - ape(pred_flat, target_flat)
    curved_gap = ape(pred_pn, scan) - ape(pred_pn, target_pn)
    coarse = ape(target_vertex, scan)
    recovery = (ape(target_pn, scan) - coarse) + (flat_gap - curved_gap)
    reconstruction = curved_gap - ape(target_pn, scan)
    chart_shift = gap - flat_gap
    assert abs(gap - (coarse + recovery + reconstruction + chart_shift)) < 1e-10
    return {
        "vertexDirectApe": ape(pred_vertex, scan), "vertexMappedApe": ape(pred_vertex, target_vertex),
        "observedVertexTargetSwapGapPp": gap, "coarseTargetDiscrepancyPp": coarse,
        "curvatureTermPp": recovery, "curvedReconstructionInteractionPp": reconstruction,
        "endpointChartShiftPp": chart_shift, "curvatureAndChartTermPp": recovery + chart_shift,
        "signedScanMinusTargetPp": 100 * (scan-target_vertex),
        "targetChartShiftPp": 100 * (target_flat-target_vertex),
        "targetPnMinusFlatPp": 100 * (target_pn-target_flat),
        "predictionPnMinusFlatPp": 100 * (pred_pn-pred_flat),
        "targetFlatApeAgainstScan": ape(target_flat, scan),
        "targetPnApeAgainstScan": ape(target_pn, scan),
        "targetPnRecoveryPp": ape(target_flat, scan)-ape(target_pn, scan),
        "predictionFlatApeAgainstScan": ape(pred_flat, scan),
        "predictionPnApeAgainstScan": ape(pred_pn, scan),
        "predictionPnRecoveryPp": ape(pred_flat, scan)-ape(pred_pn, scan),
    }


def main():
    rows = {}
    with np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False) as cache:
        faces = cache["triangles"].astype(np.int64)
        charts = anchor_charts(cache["template"], faces)
        for split, (prefix, expected) in SPLITS.items():
            b0 = json.loads((PAPER / f"b0_{split}_predictions.json").read_text(encoding="utf-8"))["rows"]
            index = {int(subject): i for i, subject in enumerate(cache[f"{prefix}_b_subject"])}
            base = {int(row["subject"]): row for row in b0}
            assert len(index) == len(base) == expected and index.keys() == base.keys()
            result = {}
            for path in sorted(PAPER.glob(f"*_{split}_predictions.json")):
                model = path.name.removesuffix(f"_{split}_predictions.json")
                predictions = json.loads(path.read_text(encoding="utf-8"))["rows"]
                assert len(predictions) == expected and {int(row["subject"]) for row in predictions} == index.keys()
                samples = []
                for row in predictions:
                    sid = int(row["subject"])
                    i = index[sid]
                    pred = np.asarray(row["depth4Positions"], dtype=float).reshape(468, 3)
                    baseline = np.asarray(base[sid]["depth4Positions"], dtype=float).reshape(468, 3)
                    assert np.all(np.sum(cross_faces(pred, faces) * cross_faces(baseline, faces), axis=1) > 0), (model, split, sid)
                    target = cache[f"{prefix}_b_target"][i].astype(float)
                    tf, tp = pn_anchors(target, faces, charts)
                    pf, pp = pn_anchors(pred, faces, charts)
                    scan = float(cache[f"{prefix}_b_ref_ratio"][i])
                    sample = ledger(scan, ratio(target[ANCHORS]), ratio(tf), ratio(tp),
                                    ratio(pred[ANCHORS]), ratio(pf), ratio(pp))
                    samples.append({"subject": sid, **sample})
                rng = np.random.default_rng(1713)
                ids = rng.integers(expected, size=(10_000, expected))
                summary = {}
                for key in samples[0].keys() - {"subject"}:
                    values = np.array([row[key] for row in samples])
                    summary[key] = {"mean": float(values.mean()),
                                    "ci95": np.quantile(values[ids].mean(axis=1), [.025, .975]).tolist()}
                result[model] = {"n": expected, "summary": summary, "rows": samples}
            rows[split] = result
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"bootstrapResamples": 10_000, "endpointCharts": charts.tolist(),
        "chartWeights": [.8, .1, .1], "triangleFlipsInEvaluatedPredictions": 0,
        "pnOrientationCheck": "At evaluated points in each of the four endpoint patches",
        "additiveLedger": "Observed gap = coarse target discrepancy + curvature and chart term + curved reconstruction interaction.",
        "interpretation": "The chart is fixed without scan fitting. Vertex-interpolating PN preserves the original endpoint vertices exactly. Interior samples are a changed readout; the flat control isolates cubic curvature. The accounting is path-dependent and is not a unique causal allocation.",
        "splits": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()

"""Nested selection of a mouth-local RealDenseFace residual on 3DWF OOF meshes."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
from evaluate_3dwf_multiobjective_sensor_shape_correction import score_fast, largest_topology_safe_alpha
from evaluate_3dwf_nested_sensor_shape_correction import ARCHIVE, FACE_TOPOLOGY, MESH_FILE
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks

OUT = DATA / "3dwf-oof-mouth-local-realdense-residual.json"
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
SIGMAS_IOD = (-1.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00)


def paired(candidate: np.ndarray, reference: np.ndarray, seed: int) -> dict:
    delta = candidate - reference
    rng = np.random.default_rng(seed)
    draws = delta[rng.integers(0, len(delta), size=(30000, len(delta)))].mean(axis=1)
    return {"referenceMean": float(reference.mean()), "candidateMean": float(candidate.mean()),
            "deltaCandidateMinusReference": float(delta.mean()),
            "subjectBootstrap95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "subjectsImproved": int(np.sum(delta < 0))}


def main() -> None:
    topology = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topology["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    baseline_rows = json.loads(MESH_FILE.read_text(encoding="utf-8"))["rows"]
    baseline = {int(r["subject"]): np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3)
                for r in baseline_rows}
    domain_data = json.loads((DATA / "3dwf-input-mesh-only-shape-conditioned-oof-meshes.json").read_text(encoding="utf-8"))
    domain = {int(sid): np.asarray(r["predictedPositionsCm"], dtype=np.float64).reshape(468, 3)
              for sid, r in domain_data["predictions"].items()}
    dense_report = json.loads((DATA / "dense-benchmark" /
                               "uvfacefusion-realdenseface-corrector-3dwf-transfer.json").read_text(encoding="utf-8"))
    dense = {int(r["subject"]): np.asarray(r["learnedResidualPositionsCm"], dtype=np.float64).reshape(468, 3)
             for r in dense_report["rows"]}
    ids = sorted(baseline)
    if set(ids) != set(domain) or set(ids) != set(dense):
        raise ValueError("Baseline, nested-domain and RealDenseFace residual identities differ")
    fold = {int(sid): int(r["outerFold"]) for sid, r in domain_data["predictions"].items()}

    mean_mesh = np.mean([baseline[sid] for sid in ids], axis=0)
    mean_iod = float(np.linalg.norm(mean_mesh[133] - mean_mesh[362]))
    graph_edges = {}
    for tri in faces:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            a, b = int(a), int(b)
            graph_edges[(min(a, b), max(a, b))] = float(np.linalg.norm(mean_mesh[a] - mean_mesh[b]))
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    ij, vv = [], []
    for (a, b), length in graph_edges.items():
        ij.extend(((a, b), (b, a))); vv.extend((length, length))
    graph = coo_matrix((vv, np.asarray(ij).T), shape=(468, 468)).tocsr()
    geodesic_cm = np.asarray(dijkstra(graph, directed=False, indices=291), dtype=np.float64)

    clouds, marks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in ids:
            clouds[sid] = parse_cloud(archive, sid)
            marks[sid] = parse_landmarks(archive, sid)

    baseline_score, domain_score = {}, {}
    candidate_scores: dict[tuple[float, float], dict[int, dict]] = {}
    topology_rows: dict[tuple[float, float], list[dict]] = {}
    for sid in ids:
        baseline_score[sid] = score_fast(baseline[sid], faces, clouds[sid], marks[sid], sid)
        domain_score[sid] = score_fast(domain[sid], faces, clouds[sid], marks[sid], sid)
        iod = float(np.linalg.norm(baseline[sid][133] - baseline[sid][362]))
        raw_residual = dense[sid] - baseline[sid]
        for weight in WEIGHTS:
            for sigma in ((0.15,) if weight == 0.0 else SIGMAS_IOD):
                key = (weight, sigma)
                mask = (np.ones(468, dtype=np.float64) if sigma < 0 else
                        np.exp(-0.5 * (geodesic_cm / (sigma * iod)) ** 2))
                proposal = domain[sid] + (weight * mask[:, None]) * raw_residual
                safe_scale, quality = largest_topology_safe_alpha(
                    baseline[sid], proposal - baseline[sid], 1.0, faces)
                safe = baseline[sid] + safe_scale * (proposal - baseline[sid])
                candidate_scores.setdefault(key, {})[sid] = score_fast(
                    safe, faces, clouds[sid], marks[sid], sid)
                topology_rows.setdefault(key, []).append({"subject": sid, "scale": float(safe_scale),
                                                          "quality": quality})
        if len(candidate_scores) and sid == ids[0]:
            print(f"Scoring {len(WEIGHTS) * len(SIGMAS_IOD)} local candidate fields per identity", flush=True)

    nested = {}
    choices = []
    metric_keys = ("symmetricMeanPercentIod", "noseTipErrorPercentIod",
                   "oppositeMouthCornerErrorPercentIod")
    for outer in range(5):
        train_ids = [sid for sid in ids if fold[sid] != outer]
        test_ids = [sid for sid in ids if fold[sid] == outer]
        objectives = {}
        for key in candidate_scores:
            values = candidate_scores[key]
            ratios = []
            for metric in metric_keys:
                base_mean = float(np.mean([baseline_score[sid][metric] for sid in train_ids]))
                cand_mean = float(np.mean([values[sid][metric] for sid in train_ids]))
                ratios.append(cand_mean / max(base_mean, 1e-9))
            objectives[key] = float(np.mean(ratios))
        selected = min(objectives, key=lambda key: (objectives[key], key[0], key[1]))
        choices.append({"outerFold": outer, "heldOutSubjects": test_ids,
                        "trainingSubjects": len(train_ids), "weight": selected[0],
                        "sigmaIod": selected[1], "trainingObjective": objectives[selected]})
        for sid in test_ids:
            nested[sid] = candidate_scores[selected][sid]

    def pack(values: dict[int, dict], reference: dict[int, dict], metric: str, seed: int) -> dict:
        return paired(np.asarray([values[sid][metric] for sid in ids]),
                      np.asarray([reference[sid][metric] for sid in ids]), seed)

    report = {
        "dataset": "3DWF Marker1 three-view RGB and paired low-resolution Kinect 2K sensor clouds",
        "identities": len(ids),
        "method": "For each nested outer-fold 3DWF shape-model prediction, add a Gaussian geodesic residual field centered on Face Studio vertex 291; select field amplitude and geodesic radius on other outer folds only; apply the input-only topology gate.",
        "selection": {"folds": choices, "weights": list(WEIGHTS), "sigmasIod": list(SIGMAS_IOD),
                      "objective": "equal mean of candidate/Face-Studio ratios for symmetric surface, nose-tip and opposite-mouth errors",
                      "geodesicCenterVertex": 291, "sigmaIodMinusOneMeans": "exact global field, mask=1 at all vertices",
                      "geodesicGraph": "Face Studio triangle graph weighted by mean staged Face Studio edge lengths"},
        "nestedPairedAgainstFaceStudio": {metric: pack(nested, baseline_score, metric, 20261340+i)
                                           for i, metric in enumerate(metric_keys)},
        "nestedPairedAgainstThreeDwfOnly": {metric: pack(nested, domain_score, metric, 20261350+i)
                                             for i, metric in enumerate(metric_keys)},
        "fullResidualCompositionReference": {"artifact": "research-data/3dwf-oof-plus-realdense-vertex-correction-composition.json",
                                             "allFoldSelectedWeight": 1.0},
        "topology": {"allSubjectsPass": all(x["quality"]["flips"] == 0 and x["quality"]["degenerates"] == 0
                                               for rows in topology_rows.values() for x in rows),
                     "minimumAcceptedScale": float(min(x["scale"] for rows in topology_rows.values() for x in rows)),
                     "candidateRows": sum(len(x) for x in topology_rows.values())},
        "perSubject": {str(sid): {"outerFold": fold[sid], "selectedWeight": next(c["weight"] for c in choices if c["outerFold"] == fold[sid]),
                                   "selectedSigmaIod": next(c["sigmaIod"] for c in choices if c["outerFold"] == fold[sid]),
                                   "scores": nested[sid]} for sid in ids},
        "limitations": ["3DWF clouds are low-resolution sensor geometry, not high-resolution scans.",
                        "The 3DWF corpus has prior project use; this nested prediction protocol excludes each test identity's scan from shape-model fitting and local-field selection.",
                        "The RealDenseFace residual is frozen and trained only on the RealDenseFace train split."]}
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selection": choices,
                      "nestedPairedAgainstFaceStudio": report["nestedPairedAgainstFaceStudio"],
                      "nestedPairedAgainstThreeDwfOnly": report["nestedPairedAgainstThreeDwfOnly"],
                      "topology": report["topology"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

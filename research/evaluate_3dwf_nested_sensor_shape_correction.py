"""Nested subject-held-out test of a learned template-coordinate mesh residual.

Training targets are the paired 3DWF 2K RGB-D point clouds. This is explicitly
a low-resolution sensor-supervised experiment, not a Faro-scan benchmark.
Only the two eye centers and one mouth corner are used for evaluation alignment;
the nose tip and opposite mouth corner remain held out.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MESH_FILE = DATA / "3dwf-full-fusion-meshes.json"
ARCHIVE = DATA / "3dwf-2k.zip"
OUTPUT = DATA / "3dwf-nested-sensor-shape-correction.json"
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
FACE_TOPOLOGY = DATA / "3dwf-dense-pilot-meshes.json"
sys.path.insert(0, str(ROOT / "research"))
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402


def similarity(source: np.ndarray, target: np.ndarray):
    a, b = source.mean(axis=0), target.mean(axis=0)
    x, y = source - a, target - b
    u, singular, vh = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vh))
    rotation = u @ correction @ vh
    scale = float(np.sum(singular * np.diag(correction)) / np.sum(x * x))
    return scale, rotation, b - scale * a @ rotation


def transform(points: np.ndarray, sim) -> np.ndarray:
    scale, rotation, translation = sim
    return scale * points @ rotation + translation


def anchors(vertices: np.ndarray) -> np.ndarray:
    return np.stack((vertices[[33, 133]].mean(axis=0),
                     vertices[[362, 263]].mean(axis=0), vertices[61]))


def estimate_template_residual(ids: list[int], records: dict, clouds: dict,
                               landmarks: dict) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    valid: list[np.ndarray] = []
    for sid in ids:
        base = records[sid]
        points = base["vertices"]
        iod = float(np.linalg.norm(landmarks[sid][0] - landmarks[sid][1]))
        sim = similarity(anchors(points), landmarks[sid][[0, 1, 3]])
        aligned = transform(points, sim)
        distance, index = cKDTree(clouds[sid]).query(aligned, k=1)
        delta_target = clouds[sid][index] - aligned
        delta_local = (delta_target @ sim[1].T) / sim[0]
        rows.append(delta_local)
        # Ignore vertices with no nearby measured support. The 8%-IOD cutoff
        # is fixed before outer-fold scoring and applies identically per person.
        valid.append(distance <= 0.08 * iod)
    values = np.stack(rows)
    masks = np.stack(valid)
    count = masks.sum(axis=0)
    residual = np.zeros_like(values[0])
    support = count >= max(3, int(np.ceil(0.25 * len(ids))))
    for vertex in np.flatnonzero(support):
        residual[vertex] = np.median(values[masks[:, vertex], vertex], axis=0)
    return residual, support


def score(vertices: np.ndarray, faces: np.ndarray, cloud: np.ndarray,
          marks: np.ndarray, sid: int) -> dict:
    sim = similarity(anchors(vertices), marks[[0, 1, 3]])
    aligned = transform(vertices, sim)
    mesh = trimesh.Trimesh(vertices=aligned, faces=faces, process=False)
    scan_to_mesh = trimesh.proximity.closest_point_naive(mesh, cloud)[1]
    samples, _ = trimesh.sample.sample_surface(mesh, 6000, seed=20261222 + sid)
    mesh_to_scan = cKDTree(cloud).query(samples, k=1)[0]
    iod = float(np.linalg.norm(marks[0] - marks[1]))
    return {
        "scanToMeshMeanPercentIod": float(scan_to_mesh.mean() / iod * 100),
        "meshToScanMeanPercentIod": float(mesh_to_scan.mean() / iod * 100),
        "symmetricMeanPercentIod": float((scan_to_mesh.mean() + mesh_to_scan.mean()) / (2 * iod) * 100),
        "noseTipErrorPercentIod": float(np.linalg.norm(aligned[1] - marks[2]) / iod * 100),
        "oppositeMouthCornerErrorPercentIod": float(np.linalg.norm(aligned[291] - marks[4]) / iod * 100),
        "meshAlarWidthToIodRatio": float(np.linalg.norm(aligned[129] - aligned[358]) /
                                           np.linalg.norm(aligned[133] - aligned[362])),
    }


def fold_for(sid: int) -> int:
    digest = hashlib.sha256(f"facestudio-3dwf-shape-v1:{sid}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 5


def main() -> None:
    mesh_data = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    topo_data = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topo_data["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(r["subject"]): {"vertices": np.asarray(r["positionsCm"], dtype=np.float64).reshape(-1, 3)}
               for r in mesh_data["rows"]}
    clouds, landmarks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid] = parse_cloud(archive, sid)
            landmarks[sid] = parse_landmarks(archive, sid)

    folds = {k: sorted(sid for sid in records if fold_for(sid) == k) for k in range(5)}
    if any(not folds[k] for k in range(5)):
        raise ValueError("Hash split produced an empty fold")
    baseline = {sid: score(records[sid]["vertices"], faces, clouds[sid], landmarks[sid], sid)
                for sid in records}
    held_rows = []
    fold_reports = []
    for outer in range(5):
        test_ids = folds[outer]
        validation_fold = (outer + 1) % 5
        validation_ids = folds[validation_fold]
        inner_train_ids = [sid for fold, ids in folds.items()
                           if fold not in (outer, validation_fold) for sid in ids]
        inner_residual, inner_support = estimate_template_residual(
            inner_train_ids, records, clouds, landmarks)
        validation_scores = {}
        for alpha in ALPHAS:
            vals = [score(records[sid]["vertices"] + alpha * inner_residual, faces,
                          clouds[sid], landmarks[sid], sid)["symmetricMeanPercentIod"]
                    for sid in validation_ids]
            validation_scores[alpha] = float(np.mean(vals))
        selected_alpha = min(ALPHAS, key=lambda a: (validation_scores[a], a))
        outer_train_ids = [sid for fold, ids in folds.items() if fold != outer for sid in ids]
        residual, support = estimate_template_residual(outer_train_ids, records, clouds, landmarks)
        for sid in test_ids:
            for alpha in sorted(set((0.0, selected_alpha))):
                candidate = records[sid]["vertices"] + alpha * residual
                metric = score(candidate, faces, clouds[sid], landmarks[sid], sid)
                held_rows.append({"subject": sid, "outerFold": outer,
                                  "selectedAlpha": selected_alpha, "candidateAlpha": alpha,
                                  **metric})
        fold_reports.append({"outerFold": outer, "testSubjects": test_ids,
                             "innerValidationFold": validation_fold,
                             "innerTrainSubjects": len(inner_train_ids),
                             "selectedAlpha": selected_alpha,
                             "innerValidationSurfaceScore": validation_scores,
                             "supportedTemplateVerticesInner": int(inner_support.sum()),
                             "supportedTemplateVerticesOuter": int(support.sum())})

    baseline_by_id = baseline
    candidate_by_id = {r["subject"]: r for r in held_rows if r["candidateAlpha"] == r["selectedAlpha"]}
    # Alpha zero can appear twice in the rows above; selectedAlpha zero remains
    # the baseline and is deduplicated by the subject mapping.
    metrics = ("symmetricMeanPercentIod", "scanToMeshMeanPercentIod",
               "meshToScanMeanPercentIod", "noseTipErrorPercentIod",
               "oppositeMouthCornerErrorPercentIod")
    summary = {}
    rng = np.random.default_rng(20261224)
    for metric in metrics:
        base = np.asarray([baseline_by_id[sid][metric] for sid in sorted(records)])
        candidate = np.asarray([candidate_by_id[sid][metric] for sid in sorted(records)])
        delta = candidate - base
        boot = rng.choice(delta, size=(20_000, len(delta)), replace=True).mean(axis=1)
        summary[metric] = {
            "baselineMean": float(base.mean()), "candidateMean": float(candidate.mean()),
            "candidateMinusBaseline": float(delta.mean()),
            "subjectBootstrap95": [float(x) for x in np.quantile(boot, [.025, .975])],
            "subjectsImproved": int((delta < 0).sum()), "subjectsWorsened": int((delta > 0).sum()),
        }
    output = {
        "dataset": "3DWF paired RGB and low-resolution Kinect 2K point clouds",
        "method": "nested five-fold training-only median template-coordinate nearest-cloud residual",
        "n": len(records), "outerFolds": fold_reports, "alphaGrid": list(ALPHAS),
        "evaluation": "same 3DWF sensor-cloud protocol as 3dwf-full-coarse-surface-score.json; scale+alignment from two eye centers and one mouth corner; nose tip and opposite mouth corner held out",
        "limitations": [
            "2K Kinect clouds are coarse sensor references, not high-resolution Faro scans.",
            "Per-subject evaluation alignment uses sparse 3D sensor landmarks and fitted scale.",
            "No ground-truth alar width is provided, so the ratio is not an accuracy metric.",
            "This postprocessor is trained on the 3DWF dataset; results do not establish cross-dataset transfer."
        ],
        "summary": summary,
        "baselinePerSubject": {str(sid): baseline[sid] for sid in sorted(records)},
        "selectedCandidatePerSubject": {str(sid): candidate_by_id[sid] for sid in sorted(records)},
        "allHeldoutRows": held_rows,
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "n": len(records), "summary": summary,
                      "selectedAlphas": [r["selectedAlpha"] for r in fold_reports]}, indent=2))


if __name__ == "__main__":
    main()

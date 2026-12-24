"""Re-score the ratio hybrid against scan-derived 468-vertex targets.

Meshes are projected to the shared Face Studio 468 topology and mapped into
the observed Face Studio frame using seven non-nasal stable anchors. This keeps
the nose out of the alignment used for the nose-vertex geometry score.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import canonical_fs, project_template
from dense_ply_io import read_ply
from score_3dmdlab_surface import transform_mesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
CANDIDATE_ROOT = DATA / "3dwf-ratio-realdenseface-train-calibrated-validation-meshes"
OUT = DATA / "3dwf-ratio-realdenseface-train-calibrated-correspondence-score.json"
STABLE = np.asarray([33, 133, 362, 263, 61, 291, 152], dtype=np.int64)
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)


def error_mm(prediction: np.ndarray, target: np.ndarray, ids: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(prediction[ids] - target[ids], axis=1)) * 10.0)


def paired(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, (100_000, len(delta)), replace=True).mean(axis=1)
    signs = np.asarray([[1 if mask & (1 << i) else -1 for i in range(len(delta))]
                        for mask in range(1 << len(delta))], dtype=np.float64)
    p = float(np.mean(np.abs((signs * delta).mean(axis=1)) >= abs(delta.mean()) - 1e-12))
    return {"candidateMinusBaselineMm": float(delta.mean()),
            "bootstrap95Mm": [float(x) for x in np.quantile(draws, [.025, .975])],
            "exactSignFlipP": p, "candidateLowerSubjects": int((delta < 0).sum()),
            "subjects": int(len(delta)), "perSubjectDeltaMm": delta.tolist()}


def main() -> None:
    target_data = json.loads(TARGETS.read_text(encoding="utf-8"))
    rows = target_data["datasets"]["validation"]["rows"]
    fs_template, _ = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    measurements = {"faceStudio": {"whole": [], "nose12": []},
                    "uvfacefusion": {"whole": [], "nose12": []},
                    "candidate": {"whole": [], "nose12": []}}
    per_subject = []
    for row in rows:
        sid = int(row["subject"])
        raw = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
        target = np.asarray(row["targetPositionsCm"], dtype=np.float64).reshape(468, 3)
        uv, uv_topology = read_ply(UV_ROOT / str(sid) / "result.ply")
        candidate, candidate_topology = read_ply(CANDIDATE_ROOT / f"subject-{sid:03d}.ply")
        if not np.array_equal(uv_topology, candidate_topology):
            raise ValueError(f"subject {sid}: candidate topology differs from UV baseline")
        if len(uv) != len(uv_template) or not np.array_equal(uv_topology, uv_faces):
            raise ValueError(f"subject {sid}: UVFaceFusion topology differs from canonical transfer")

        aligned_methods = {"faceStudio": raw}
        for label, dense in (("uvfacefusion", uv), ("candidate", candidate)):
            mapped = np.einsum("ij,ijk->ik", bary, dense[uv_faces[face_ids]])
            aligned_methods[label] = transform_mesh(mapped, mapped[STABLE], raw[STABLE])
        errors = {}
        for label, prediction in aligned_methods.items():
            whole = error_mm(prediction, target, np.arange(468))
            nose = error_mm(prediction, target, NOSE)
            measurements[label]["whole"].append(whole)
            measurements[label]["nose12"].append(nose)
            errors[label] = {"wholeVertexMaeMm": whole, "nose12VertexMaeMm": nose}
        per_subject.append({"subject": sid, "errors": errors,
                            "candidateMinusUvWholeMm": errors["candidate"]["wholeVertexMaeMm"] - errors["uvfacefusion"]["wholeVertexMaeMm"],
                            "candidateMinusUvNose12Mm": errors["candidate"]["nose12VertexMaeMm"] - errors["uvfacefusion"]["nose12VertexMaeMm"]})

    summary = {label: {metric: float(np.mean(values)) for metric, values in scores.items()}
               for label, scores in measurements.items()}
    whole_delta = np.asarray([r["candidateMinusUvWholeMm"] for r in per_subject])
    nose_delta = np.asarray([r["candidateMinusUvNose12Mm"] for r in per_subject])
    output = {
        "dataset": "RealDenseFace-Ava256 registered scan validation split, matched 11 subjects",
        "metric": "Corresponding-vertex Euclidean error after fixed UV-to-Face-Studio topology projection and seven non-nasal stable-anchor similarity alignment.",
        "targetProtocol": target_data["protocol"],
        "alignmentVertexIds": STABLE.tolist(), "noseVertexIds": NOSE.tolist(),
        "uvToFaceStudioMeanProjectionDistanceCanonicalUnits": float(np.mean(mapping_distance)),
        "meanErrorsMm": summary,
        "pairedCandidateMinusUv": {
            "wholeVertex": paired(np.asarray(measurements["candidate"]["whole"]), np.asarray(measurements["uvfacefusion"]["whole"]), 20261295),
            "nose12Vertices": paired(np.asarray(measurements["candidate"]["nose12"]), np.asarray(measurements["uvfacefusion"]["nose12"]), 20261296)},
        "rows": per_subject,
        "limitations": [
            "The 468 reference points are closest-point projections onto registered FLAME scan meshes, not manually annotated anatomical correspondences.",
            "The seven alignment anchors use the observed Face Studio mesh and are outside the 12-point nose score; the comparison is scale-normalized by the similarity transform.",
            "Only 11 validation subjects have complete candidate, UVFaceFusion, and Face Studio meshes; this is a reused development holdout, not a final untouched test set.",
            "The fixed UV-to-468 projection is shared by candidate and UVFaceFusion and may smooth detail finer than the 468-point target topology."],
    }
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "meanErrorsMm": summary,
                      "pairedCandidateMinusUv": output["pairedCandidateMinusUv"]}, indent=2))


if __name__ == "__main__":
    main()

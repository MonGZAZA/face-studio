"""Project UVFaceFusion surfaces to Face Studio topology and test a fold-selected blend.

This research benchmark uses existing matched UVFaceFusion and Face Studio
outputs. It projects Face Studio's canonical 468 points onto the UVFaceFusion
canonical surface once, transfers those barycentric coordinates to each
predicted UV mesh, aligns only by seven non-nasal semantic anchors, then
selects a surface blend weight on AST-Face training identities. The frozen
weight is transferred to the independent iBUG 3dMDLab pilot.
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
from dense_ply_io import read_ply  # noqa: E402
from score_3dmdlab_surface import transform_mesh, read_obj  # noqa: E402
from score_3dmdlab_face_studio_surface import (  # noqa: E402
    surface_error, face_region_surface_error, uniform_surface,
)

N = 468
N3 = N * 3
STABLE = np.asarray([33, 133, 362, 263, 61, 291, 152])
AST_ALIGNMENT = np.asarray([33, 133, 263, 362, 2, 61, 291])
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])
EYES = np.asarray([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
                   263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466])
LOWER = np.asarray([175, 199, 200, 18, 172, 397, 58, 288])
ALPHA = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1]
GATE_SCALES = {"uniform": [1e6], "template": [.02, .04, .06, .10, .20, 1e6],
               "agreement": [1, 2, 3, 4, 6, 8, 12, 20, 1e6]}


def blend_surface(fusion: np.ndarray, uv_on_fs: np.ndarray, alpha: float,
                  gate: str, scale: float, projection_distance: np.ndarray) -> np.ndarray:
    if gate == "uniform":
        trust = np.ones(len(fusion), dtype=np.float64)
    elif gate == "template":
        trust = np.exp(-0.5 * (projection_distance / scale) ** 2)
    elif gate == "agreement":
        disagreement_mm = np.linalg.norm(uv_on_fs - fusion, axis=1) * 10
        trust = np.exp(-0.5 * (disagreement_mm / scale) ** 2)
    else:
        raise ValueError(f"Unknown blend trust gate: {gate}")
    return fusion + alpha * trust[:, None] * (uv_on_fs - fusion)


def canonical_fs() -> tuple[np.ndarray, np.ndarray]:
    text = (ROOT / "src/data/canonicalFace.ts").read_text(encoding="utf-8")
    pos = re.search(r"CANONICAL_POSITIONS\s*=\s*new Float32Array\(\[([^\]]+)", text)
    tri = re.search(r"CANONICAL_TRIANGLES\s*=\s*new Uint16Array\(\[([^\]]+)", text)
    if pos is None or tri is None:
        raise RuntimeError("Cannot parse Face Studio canonical template")
    return (np.fromstring(pos.group(1), sep=",").reshape(N, 3),
            np.fromstring(tri.group(1), sep=",", dtype=np.int64).reshape(-1, 3))


def project_template(fs_template: np.ndarray, uv_template: np.ndarray, uv_faces: np.ndarray):
    """Map 468 FS template vertices to nearest points on canonical UVFaceFusion surface."""
    fs_anchors = fs_template[[129, 358, 133, 362]]
    # UVFaceFusion canonical anchors, determined in advance from its documented UV template.
    uv_model = np.load(DATA / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchor_uv = np.asarray([[-.171, -.142], [.171, -.142], [-.170, .202], [.170, .202]])
    uv_anchor_points = []
    for point in uv_anchor_uv:
        triangles = uv_template[uv_faces, :2]
        a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        d = point - triangles[:, 0]
        det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        valid = np.abs(det) > 1e-12
        w1 = np.zeros(len(det)); w2 = np.zeros(len(det))
        w1[valid] = (d[valid, 0] * b[valid, 1] - d[valid, 1] * b[valid, 0]) / det[valid]
        w2[valid] = (a[valid, 0] * d[valid, 1] - a[valid, 1] * d[valid, 0]) / det[valid]
        weights = np.column_stack((1 - w1 - w2, w1, w2))
        found = np.flatnonzero(valid & np.all(weights >= -1e-7, axis=1))
        if not len(found):
            raise RuntimeError("Canonical alar/eye anchor fell outside UVFaceFusion UV mesh")
        f = found[np.argmax(np.einsum("ij,ij->i", uv_template[uv_faces[found], 2], weights[found]))]
        uv_anchor_points.append(weights[f] @ uv_template[uv_faces[f]])
    uv_anchor_points = np.asarray(uv_anchor_points)
    fs_in_uv = transform_mesh(fs_template, fs_anchors, uv_anchor_points)
    template_mesh = trimesh.Trimesh(vertices=uv_template, faces=uv_faces, process=False)
    closest, distances, face_ids = trimesh.proximity.closest_point_naive(template_mesh, fs_in_uv)
    tris = uv_template[uv_faces[face_ids]]
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e0, e1, q = v1 - v0, v2 - v0, closest - v0
    d00 = np.einsum("ij,ij->i", e0, e0); d01 = np.einsum("ij,ij->i", e0, e1)
    d11 = np.einsum("ij,ij->i", e1, e1); d20 = np.einsum("ij,ij->i", q, e0)
    d21 = np.einsum("ij,ij->i", q, e1)
    denom = np.maximum(d00 * d11 - d01 * d01, 1e-15)
    w1 = (d11 * d20 - d01 * d21) / denom
    w2 = (d00 * d21 - d01 * d20) / denom
    weights = np.column_stack((1 - w1 - w2, w1, w2))
    return face_ids, weights, distances


def transfer_uv(uv_vertices: np.ndarray, uv_faces: np.ndarray, face_ids: np.ndarray, weights: np.ndarray,
                fs_prediction: np.ndarray) -> np.ndarray:
    projected = np.einsum("ij,ijk->ik", weights, uv_vertices[uv_faces[face_ids]])
    return transform_mesh(projected, projected[STABLE], fs_prediction[STABLE])


def rigid_align(prediction: np.ndarray, reference: np.ndarray) -> np.ndarray:
    source, target = prediction[AST_ALIGNMENT], reference[AST_ALIGNMENT]
    a, b = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    fix = np.eye(3); fix[-1, -1] = np.linalg.det(u @ vt)
    rot = u @ fix @ vt
    return (prediction - a) @ rot + b


def metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    aligned = rigid_align(prediction, reference)
    error = np.linalg.norm(aligned - reference, axis=1) * 10
    alar = np.linalg.norm(aligned[129] - aligned[358]) * 10
    icd = np.linalg.norm(aligned[133] - aligned[362]) * 10
    ref_alar = np.linalg.norm(reference[129] - reference[358]) * 10
    ref_icd = np.linalg.norm(reference[133] - reference[362]) * 10
    return {"wholeVertexMm": float(error.mean()), "noseRegionMm": float(error[NOSE].mean()),
            "eyeRegionMm": float(error[EYES].mean()), "lowerFaceRegionMm": float(error[LOWER].mean()),
            "alarWidthAbsErrorMm": float(abs(alar - ref_alar)),
            "ratioMapePercent": float(abs((alar / icd) / (ref_alar / ref_icd) - 1) * 100)}


def bootstrap_ci(values: np.ndarray, seed: int = 91373) -> list[float]:
    rng = np.random.default_rng(seed)
    draw = values[rng.integers(0, len(values), size=(20_000, len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(draw, [.025, .975])]


def main() -> None:
    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, mapping_error = project_template(fs_template, uv_template, uv_faces)
    prediction_data = json.loads((DATA / "five-view-mesh-predictions.json").read_text())
    ast_truth = np.fromfile(DATA / "ast-face/registered.f32", dtype=np.float32).reshape(-1, N, 3)
    uv_ast = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    ast_rows = []
    for row in prediction_data["rows"]:
        subject = int(row["subject"])
        fs = np.asarray(row["currentFiveViewFusion"], dtype=np.float64).reshape(N, 3)
        uvv, uvf = read_ply(uv_ast / str(subject) / "result.ply")
        if not np.array_equal(uvf, uv_faces):
            raise ValueError(f"AST UVFaceFusion topology changed for subject {subject}")
        uv_on_fs = transfer_uv(uvv, uv_faces, face_ids, bary, fs)
        ref = ast_truth[subject].astype(np.float64)
        metric_grid, displacement_grid = {}, {}
        for gate, scales in GATE_SCALES.items():
            for alpha in ALPHA:
                for scale in scales:
                    key = f"{gate}/{alpha:g}/{scale:g}"
                    prediction = blend_surface(fs, uv_on_fs, alpha, gate, scale, mapping_error)
                    metric_grid[key] = metrics(prediction, ref)
                    displacement_grid[key] = float(np.mean(np.linalg.norm(prediction - fs, axis=1) * 10))
        ast_rows.append({"subject": subject, "fold": subject % 7, "metrics": metric_grid,
                         "displacementMm": displacement_grid})
    selected = []
    settings = [(gate, alpha, scale) for gate, scales in GATE_SCALES.items()
                for alpha in ALPHA for scale in scales]
    for fold in range(7):
        train = [r for r in ast_rows if r["fold"] != fold]
        test = [r for r in ast_rows if r["fold"] == fold]
        gate, alpha, scale = min(settings, key=lambda x: np.mean([
            r["metrics"][f"{x[0]}/{x[1]:g}/{x[2]:g}"]["wholeVertexMm"] for r in train]))
        for row in test:
            key = f"{gate}/{alpha:g}/{scale:g}"
            selected.append({"subject": row["subject"], "fold": fold, "gate": gate, "alpha": alpha, "scale": scale,
                             "selected": row["metrics"][key],
                             "supportDisplacementMm": row["displacementMm"][key],
                             "fusion": row["metrics"]["uniform/0/1e+06"]})
    gate_full, alpha_full, scale_full = min(settings, key=lambda x: np.mean([
        r["metrics"][f"{x[0]}/{x[1]:g}/{x[2]:g}"]["wholeVertexMm"] for r in ast_rows]))

    # Frozen transfer to the iBUG 3dMDLab scan pilot. Scans are never used for selection.
    fs_data = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text())
    fs_by_id = {int(r["subject"]): r for r in fs_data["rows"]}
    uv_dir = DATA / "dense-benchmark/uvfacefusion/3dmdlab-real-all/subjects"
    external = []
    external_scans = []
    manifest = json.loads((DATA / "3dmdlab-real/input-manifest.json").read_text())["rows"]
    with (ROOT / "research/external/itwmm/evaluation/lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm_indices = np.asarray(pickle.load(stream), dtype=np.int64)
    scan_stable_ids = np.asarray([36, 39, 42, 45, 48, 54, 8])
    for manifest_row in manifest:
        subject = int(manifest_row["subject"])
        fs = np.asarray(fs_by_id[subject]["geometry"]["positionsCm"], dtype=np.float64).reshape(N, 3)
        uvv, uvf = read_ply(uv_dir / str(subject) / "result.ply")
        uv_on_fs = transfer_uv(uvv, uv_faces, face_ids, bary, fs)
        candidate = blend_surface(fs, uv_on_fs, alpha_full, gate_full, scale_full, mapping_error)
        external.append({"subject": subject, "gate": gate_full, "alpha": alpha_full, "gateScale": scale_full,
                         "meanBlendDisplacementMm": float(np.mean(np.linalg.norm(candidate - fs, axis=1) * 10)),
                         "baseline": fs.reshape(-1).tolist(), "candidate": candidate.reshape(-1).tolist()})
        for scan_row in manifest_row["reference_scans"]:
            scan_path = DATA / "3dmdlab-real" / scan_row["scan"]
            scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
            scan_landmarks = np.asarray(scan_mesh.vertices)[lsfm_indices]
            scan_stable = scan_landmarks[scan_stable_ids]
            scan_ratio_anchors = scan_landmarks[np.asarray([31, 35, 39, 42])]
            scan_ratio = float(np.linalg.norm(scan_ratio_anchors[0] - scan_ratio_anchors[1]) /
                               np.linalg.norm(scan_ratio_anchors[2] - scan_ratio_anchors[3]))
            aligned_base = transform_mesh(fs, fs[STABLE], scan_stable)
            aligned_candidate = transform_mesh(candidate, candidate[STABLE], scan_stable)
            scan_vertices = np.asarray(scan_mesh.vertices)
            scan_sample = uniform_surface(scan_vertices, np.asarray(scan_mesh.faces), 7182 + subject)
            base_sample = uniform_surface(aligned_base, fs_faces, 20261222 + subject)
            cand_sample = uniform_surface(aligned_candidate, fs_faces, 20261222 + subject)
            iwd = float(np.linalg.norm(scan_ratio_anchors[2] - scan_ratio_anchors[3]))
            nose = scan_ratio_anchors[:2].mean(axis=0)
            base_ratio = float(np.linalg.norm(fs[129] - fs[358]) / np.linalg.norm(fs[133] - fs[362]))
            candidate_ratio = float(np.linalg.norm(candidate[129] - candidate[358]) /
                                    np.linalg.norm(candidate[133] - candidate[362]))
            external_scans.append({"subject": subject, "captureKey": scan_row["capture_key"], "scanRatio": scan_ratio,
                                   "baselineRatio": base_ratio, "candidateRatio": candidate_ratio,
                                   "baselineRatioErrorPercent": abs(base_ratio / scan_ratio - 1) * 100,
                                   "candidateRatioErrorPercent": abs(candidate_ratio / scan_ratio - 1) * 100,
                                   "baselineNoseSurface": surface_error(base_sample, scan_sample, nose, iwd),
                                   "candidateNoseSurface": surface_error(cand_sample, scan_sample, nose, iwd),
                                   "baselineFaceSurface": face_region_surface_error(base_sample, scan_sample, scan_landmarks, iwd),
                                   "candidateFaceSurface": face_region_surface_error(cand_sample, scan_sample, scan_landmarks, iwd)})

    # Save mapped outputs so the established independent scan scorer can evaluate them.
    output = DATA / "uv-surface-projection-benchmark.json"
    report = {"method": "canonical nearest-surface transfer to MediaPipe 468 topology, seven-anchor similarity alignment, AST-selected convex surface blend",
              "mappingDistanceCanonicalUnits": {"mean": float(mapping_error.mean()), "median": float(np.median(mapping_error)),
                                                  "p90": float(np.quantile(mapping_error, .9)), "max": float(mapping_error.max())},
              "astSubjects": len(ast_rows), "outerProtocol": "seven subject-disjoint folds; blend gate, alpha and scale selected on training subjects by whole-mesh error; fixed seven-landmark rigid test alignment; no ICP or scale",
              "alphaGrid": ALPHA, "gateScaleGrids": GATE_SCALES,
              "fullAstSelected": {"gate": gate_full, "alpha": alpha_full, "gateScale": scale_full},
              "astFoldSelections": {str(f): {"gate": next(r["gate"] for r in selected if r["fold"] == f),
                                                   "alpha": next(r["alpha"] for r in selected if r["fold"] == f),
                                                   "gateScale": next(r["scale"] for r in selected if r["fold"] == f)}
                                    for f in range(7)},
              "supportDisplacementMm": {
                  "astOutOfFold": {"mean": float(np.mean([r["supportDisplacementMm"] for r in selected])),
                                   "p90": float(np.quantile([r["supportDisplacementMm"] for r in selected], .9)),
                                   "max": float(np.max([r["supportDisplacementMm"] for r in selected]))},
                  "3dMDLab": {"mean": float(np.mean([r["meanBlendDisplacementMm"] for r in external])),
                              "p90": float(np.quantile([r["meanBlendDisplacementMm"] for r in external], .9)),
                              "max": float(np.max([r["meanBlendDisplacementMm"] for r in external]))}},
              "astSelected": {}, "astPairedSelectedMinusFusion": {},
              "external": {"dataset": "iBUG 3dMDLab real", "independentSubjects": len(external),
                           "scanReferences": len(external_scans), "selectionUsesScans": False,
                           "surfaceProtocol": "Same non-nasal seven-landmark similarity alignment and nose/central-face sampled Chamfer used in the prior 3dMDLab report; ratio from the LSFM scan; no test-scan tuning.",
                           "rows": external, "scanRows": external_scans, "summary": {}}}
    for key in selected[0]["selected"]:
        values = np.asarray([r["selected"][key] for r in selected])
        base = np.asarray([r["fusion"][key] for r in selected])
        delta = values - base
        report["astSelected"][key] = float(values.mean())
        report["astPairedSelectedMinusFusion"][key] = {"meanDelta": float(delta.mean()), "ci95": bootstrap_ci(delta),
                                                         "improved": int((delta < 0).sum()), "worse": int((delta > 0).sum())}
    for metric in ("baselineRatioErrorPercent", "candidateRatioErrorPercent"):
        values = np.asarray([r[metric] for r in external_scans], dtype=np.float64)
        report["external"]["summary"][metric] = float(np.mean([np.mean([r[metric] for r in external_scans if r["subject"] == s])
                                                                   for s in sorted({r["subject"] for r in external_scans})]))
    for metric in ("symmetricChamferMeanPercentIwd",):
        for region, field in (("nose", "NoseSurface"), ("face", "FaceSurface")):
            for method, prefix in (("baseline", "baseline"), ("candidate", "candidate")):
                report["external"]["summary"][f"{method}{region.title()}Surface"] = float(np.mean([
                    np.mean([r[f"{prefix}{field}"][metric] for r in external_scans if r["subject"] == s])
                    for s in sorted({r["subject"] for r in external_scans})]))
    for key in ("candidateRatioErrorPercent",):
        delta = np.asarray([r[key] - r["baselineRatioErrorPercent"] for r in external_scans], dtype=np.float64)
        per_subject = np.asarray([np.mean([r[key] - r["baselineRatioErrorPercent"] for r in external_scans if r["subject"] == s])
                                  for s in sorted({r["subject"] for r in external_scans})])
        report["external"]["summary"]["ratioErrorCandidateMinusBaselineSubjectMean"] = float(per_subject.mean())
        report["external"]["summary"]["ratioErrorCandidateMinusBaselineCi95"] = bootstrap_ci(per_subject, 8873)
    for region, field in (("nose", "NoseSurface"), ("face", "FaceSurface")):
        deltas = np.asarray([r[f"candidate{field}"]["symmetricChamferMeanPercentIwd"] -
                             r[f"baseline{field}"]["symmetricChamferMeanPercentIwd"] for r in external_scans])
        per_subject = np.asarray([np.mean([r[f"candidate{field}"]["symmetricChamferMeanPercentIwd"] -
                                           r[f"baseline{field}"]["symmetricChamferMeanPercentIwd"]
                                           for r in external_scans if r["subject"] == s])
                                  for s in sorted({r["subject"] for r in external_scans})])
        report["external"]["summary"][f"{region}SurfaceCandidateMinusBaselineSubjectMean"] = float(per_subject.mean())
        report["external"]["summary"][f"{region}SurfaceCandidateMinusBaselineCi95"] = bootstrap_ci(per_subject, 9411)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "mappingDistanceCanonicalUnits": report["mappingDistanceCanonicalUnits"],
                      "fullAstSelected": report["fullAstSelected"], "astFoldSelections": report["astFoldSelections"],
                      "astSelected": report["astSelected"], "astPairedSelectedMinusFusion": report["astPairedSelectedMinusFusion"],
                      "externalSubjects": len(external), "externalSummary": report["external"]["summary"]}, indent=2))


if __name__ == "__main__":
    main()

"""Export and compare frozen mixed-domain and rank-100 meshes on Multiface."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from benchmark_uv_surface_projection import project_template
from score_3dmdlab_surface import transform_mesh
from score_multiface_fixed_frame import load_template
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_realdenseface_shape_correction_surface import similarity_transform
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_spiga_ratio import reference

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "mixed-vs-rank100-multiface-mesh-transfer.json"
MESH_DIR = DATA / "mixed-multiface-corrected-meshes"


def ci(delta: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(delta, size=(50_000, len(delta)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(samples, [.025, .975])]


def main() -> None:
    mixed = json.loads((DATA / "realdenseface-shape-correction-multiface-predictions.json").read_text())
    rank = json.loads((DATA / "realdenseface-rank100-multiface-transfer-score.json").read_text())
    rank_by = {(r["dataset"], str(r["subject"])): r for r in rank["rows"]}
    fs_template, fs_faces = canonical_fs()
    baseline_by = {(r["dataset"], str(r["subject"])): r for r in mixed["rows"]}
    mapped_models = {}
    # The calibrated anchor-UV mapping is defined for UVFaceFusion's canonical
    # atlas. VGGTFace has a different UV parameterization, so it is not silently
    # forced through this map.
    for label in ("uvfacefusion",):
        template, faces, uvs = load_template(DATA, label)
        mapped_models[label] = (*project_template(fs_template, template, faces)[:2], faces)
    rows = []
    MESH_DIR.mkdir(exist_ok=True)
    for item in mixed["rows"]:
        key = (item["dataset"], str(item["subject"]))
        r100 = rank_by[key]
        root = DATA / item["dataset"]
        manifest = json.loads((root / "input-manifest.json").read_text())
        capture = next(r for r in manifest["rows"] if str(r["subject"]) == str(item["subject"]))
        marks_by_identity = json.loads((root / "reference-marks.json").read_text())
        marks = [marks_by_identity[item["identity"]][p["camera"]] for p in capture["annotation_photos"]]
        points = reference(capture["annotation_photos"], marks)
        ref_ratio = float(np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3]))
        mixed_mesh = np.asarray(item["mixedCorrectedPositionsCm"], dtype=float).reshape(468, 3)
        raw_mesh = np.asarray(item["rawPositionsCm"], dtype=float).reshape(468, 3)
        mixed_ratio = float(np.linalg.norm(mixed_mesh[129] - mixed_mesh[358]) / np.linalg.norm(mixed_mesh[133] - mixed_mesh[362]))
        raw_ratio = float(np.linalg.norm(raw_mesh[129] - raw_mesh[358]) / np.linalg.norm(raw_mesh[133] - raw_mesh[362]))
        stable = np.asarray([33, 133, 362, 263, 61, 291, 152])
        external_ratios = {}
        for label, (face_ids, bary, faces) in mapped_models.items():
            ply_path = DATA / "dense-benchmark" / label / f"{item['dataset']}-all/subjects/{item['subject']}/result.ply"
            vertices, actual_faces = read_ply(ply_path)
            if not np.array_equal(actual_faces, faces):
                raise ValueError(f"{label} topology mismatch for {key}")
            shape = np.einsum("ij,ijk->ik", bary, vertices[faces[face_ids]])
            r, s, t = similarity_transform(shape[stable] * 10, raw_mesh[stable] * 10)
            shape = (s * shape * 10 @ r + t) / 10
            external_ratios[label] = float(np.linalg.norm(shape[129] - shape[358]) / np.linalg.norm(shape[133] - shape[362]))
        uvff_mapped = shape
        uvff_hybrid = uvff_mapped + (mixed_mesh - raw_mesh)
        hybrid_ratio = float(np.linalg.norm(uvff_hybrid[129] - uvff_hybrid[358]) /
                             np.linalg.norm(uvff_hybrid[133] - uvff_hybrid[362]))
        mesh_path = MESH_DIR / f"{item['dataset']}-{item['subject']}.ply"
        write_ply(mesh_path, mixed_mesh, fs_faces)
        hybrid_dir = MESH_DIR / "uvfacefusion-plus-mixed-delta"
        hybrid_dir.mkdir(exist_ok=True)
        hybrid_path = hybrid_dir / f"{item['dataset']}-{item['subject']}.ply"
        write_ply(hybrid_path, uvff_hybrid, fs_faces)
        rows.append({"dataset": item["dataset"], "subject": int(item["subject"]), "identity": item["identity"],
            "referenceRatio": ref_ratio, "rawRatio": raw_ratio, "mixedCorrectedRatio": mixed_ratio,
            "rank100Ratio": r100["candidateRatio"],
            "uvfacefusionMappedRatio": external_ratios["uvfacefusion"],
            "uvfacefusionPlusMixedDeltaRatio": hybrid_ratio,
            "rawApePercent": abs(raw_ratio / ref_ratio - 1) * 100,
            "mixedApePercent": abs(mixed_ratio / ref_ratio - 1) * 100,
            "rank100ApePercent": r100["candidateApePercent"],
            "mixedMeshMeasurementsCm": measurements(mixed_mesh.reshape(-1)),
            "hybridMeasurementsCm": measurements(uvff_hybrid.reshape(-1)),
            "meshPly": str(mesh_path.relative_to(DATA)),
            "hybridMeshPly": str(hybrid_path.relative_to(DATA))})
    result = {"dataset": "six held-out Multiface identities across three five-view cohorts", "subjects": len(rows),
        "reference": "Manually marked alar and inner-eye landmarks triangulated from separate calibrated annotation views; no Multiface scans used to train or select either model.",
        "methods": "Mixed AST-Face plus RealDenseFace scan-supervised correction versus RealDenseFace-only rank-100/ridge-100 correction and raw Face Studio; exact same subjects and reference construction.",
        "metric": "Mesh ratio APE: absolute error of 3D mesh alar width (vertices 129-358) divided by inner-canthal distance (vertices 133-362).",
        "mapePercent": {name: float(np.mean([r[f"{name}ApePercent"] for r in rows])) for name in ("raw", "mixed", "rank100")},
        "pairedCandidateMinusRawMapePp": {}, "pairedMixedMinusRank100MapePp": {},
        "pairedMixedMinusBaselineMapePp": {},
        "rows": rows}
    for name in ("mixed", "rank100"):
        d = np.asarray([r[f"{name}ApePercent"] - r["rawApePercent"] for r in rows])
        result["pairedCandidateMinusRawMapePp"][name] = {"mean": float(d.mean()), "ci95": ci(d, 20261231 + len(result["pairedCandidateMinusRawMapePp"]))}
    d = np.asarray([r["mixedApePercent"] - r["rank100ApePercent"] for r in rows])
    result["pairedMixedMinusRank100MapePp"] = {"mean": float(d.mean()), "ci95": ci(d, 20261240),
        "mixedBetterCount": int(np.sum(d < 0)), "rank100BetterCount": int(np.sum(d > 0))}
    for label in ("uvfacefusion",):
        vals = [abs(r[f"{label}MappedRatio"] / r["referenceRatio"] - 1) * 100 for r in rows]
        result["mapePercent"][label] = float(np.mean(vals))
        d = np.asarray(vals) - np.asarray([r["mixedApePercent"] for r in rows])
        result.setdefault("pairedMixedMinusBaselineMapePp", {})[label] = {
            "mean": float(-d.mean()), "ci95": ci(-d, 20261250 + len(result["pairedMixedMinusBaselineMapePp"])),
            "mixedBetterCount": int(np.sum(d > 0)), "baselineBetterCount": int(np.sum(d < 0))}
    hybrid = np.asarray([abs(r["uvfacefusionPlusMixedDeltaRatio"] / r["referenceRatio"] - 1) * 100 for r in rows])
    uvff = np.asarray([abs(r["uvfacefusionMappedRatio"] / r["referenceRatio"] - 1) * 100 for r in rows])
    result["mapePercent"]["uvfacefusionPlusMixedDelta"] = float(hybrid.mean())
    d = hybrid - uvff
    result["pairedHybridMinusUvfacefusionMapePp"] = {"mean": float(d.mean()), "ci95": ci(d, 20261260),
        "subjectsImproved": int(np.sum(d < 0)), "subjectsWorse": int(np.sum(d > 0))}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("subjects", "mapePercent", "pairedCandidateMinusRawMapePp", "pairedMixedMinusRank100MapePp")}, indent=2))


if __name__ == "__main__":
    main()

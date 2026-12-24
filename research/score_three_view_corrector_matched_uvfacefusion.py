"""Compare a frozen three-view Face Studio candidate with matched UVFaceFusion.

UVFaceFusion's official fusion and mesh-export stages are applied to the same
cached BF16 per-view UV geometry consumed by the candidate. Both meshes are
mapped to the same 468-point template and scored under one seven-point
non-nasal similarity alignment against the reused registered-scan targets.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
REPORT = DATA / "uvfacefusion-3-view-vertex-corrector-0-1-2.json"
FUSION = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-three-view-matched-fusion-only" / "report.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
OUT = DATA / "uvfacefusion-three-view-matched-score.json"
ALIGN = np.asarray([33, 133, 263, 362, 61, 291, 152], dtype=np.int64)
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)

from benchmark_uv_surface_projection import canonical_fs, project_template  # noqa: E402
from dense_ply_io import read_ply  # noqa: E402
from score_3dmdlab_surface import transform_mesh  # noqa: E402
from score_realdenseface_anchor_corrected_shape import corrected_target  # noqa: E402
from score_realdenseface_dense_uv_correction import measurements  # noqa: E402
from score_realdenseface_shape_correction_surface import similarity_transform  # noqa: E402


def ratio(mesh: np.ndarray) -> float:
    return float(np.linalg.norm(mesh[129] - mesh[358]) /
                 max(np.linalg.norm(mesh[133] - mesh[362]), 1e-12))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def evaluate(mesh: np.ndarray, target: np.ndarray, reference_ratio: float) -> dict:
    rotation, scale, translation = similarity_transform(mesh[ALIGN], target[ALIGN])
    aligned = scale * mesh @ rotation + translation
    target_ratio = ratio(target)
    dims, target_dims = measurements(aligned.reshape(-1)), measurements(target.reshape(-1))
    return {
        "whole468MaeMm": float(np.linalg.norm(aligned - target, axis=1).mean() * 10.0),
        "nose12MaeMm": float(np.linalg.norm(aligned[NOSE] - target[NOSE], axis=1).mean() * 10.0),
        "ratioApePercent": float(abs(ratio(aligned) / reference_ratio - 1.0) * 100.0),
        "measuredRatio": ratio(aligned),
        "noseLengthMaeMm": float(abs(dims["noseLengthCm"] - target_dims["noseLengthCm"]) * 10.0),
        "nasalHeightMaeMm": float(abs(dims["nasalHeightCm"] - target_dims["nasalHeightCm"]) * 10.0),
        "alarWidthMaeMm": float(abs(dims["alarWidthCm"] - target_dims["alarWidthCm"]) * 10.0),
        "widthIodTargetRatio": target_ratio,
    }


def paired(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = candidate - baseline
    rng = np.random.default_rng(seed)
    draws = delta[rng.integers(0, len(delta), size=(30_000, len(delta)))].mean(axis=1)
    return {
        "candidateMinusBaselineMean": float(delta.mean()),
        "subjectBootstrap95": [float(x) for x in np.quantile(draws, [.025, .975])],
        "subjectsImproved": int(np.sum(delta < 0)),
        "subjectsWorsened": int(np.sum(delta > 0)),
    }


def main() -> None:
    targets = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]
    target_by_id = {int(row["subject"]): row for row in targets}
    candidate_report = json.loads(REPORT.read_text(encoding="utf-8"))
    if candidate_report.get("views") != [0, 1, 2]:
        raise ValueError("Frozen candidate does not declare the expected views 0/1/2")
    prediction_rows = candidate_report["predictions"]
    fusion_report = json.loads(FUSION.read_text(encoding="utf-8"))
    fusion_rows = fusion_report["rows"]
    fusion_by_id = {int(row["subject"]): row for row in fusion_rows}
    if set(fusion_by_id) != set(target_by_id):
        raise ValueError("Official fusion outputs do not cover the exact 11 validation subjects")

    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    fs_template, _ = canonical_fs()
    face_ids, bary, _ = project_template(fs_template, uv_template, uv_faces)
    input_manifest = json.loads((DATA / "dense-benchmark" / "vggtface" /
                                 "realdenseface-av256-validation-all" / "inputs.json").read_text(encoding="utf-8"))
    image_hash_by_view = {(int(row[0]), int(row[1])): row[2] for row in input_manifest["input_images"]}
    per_subject: dict[str, dict] = {}
    variants = ("faceStudio", "uvFaceFusionThreeView", "candidate", "topologyGuarded",
                "topologyGuardedLocalRatioWarp")
    for prediction in prediction_rows:
        sid = int(prediction["subject"])
        target_row = target_by_id[sid]
        fusion_row = fusion_by_id[sid]
        cache_path = DATA / "uvfacefusion-sparse-inputs" / "validation-views-0-1-2" / str(sid) / "input-uv.npz"
        actual_cache_hash = sha256(cache_path)
        if fusion_row.get("cachedInputSha256") != actual_cache_hash or fusion_row.get("sourceViews") != [0, 1, 2]:
            raise ValueError(f"Subject {sid}: UV fusion output did not use the frozen candidate's exact three-view cache")
        capture_root = DATA / "realdenseface-av256-validation" / "captures" / str(sid)
        image_hashes = [sha256(capture_root / f"{view}.png") for view in range(3)]
        expected_hashes = [image_hash_by_view.get((sid, view)) for view in range(3)]
        target_hashes = target_row.get("viewHashes", [])[:3]
        if image_hashes != expected_hashes or image_hashes != target_hashes:
            raise ValueError(f"Subject {sid}: source photo hashes differ across candidate and baseline provenance")
        target = corrected_target(target_row).reshape(468, 3)
        source = np.asarray(prediction["baselinePositionsCm"], dtype=np.float64).reshape(468, 3)
        uv_path = ROOT / fusion_row["mesh"]
        uv_vertices, uv_mesh_faces = read_ply(uv_path)
        if not np.array_equal(uv_mesh_faces, uv_faces):
            raise ValueError(f"UVFaceFusion topology mismatch on subject {sid}")
        mapped_uv = np.einsum("ij,ijk->ik", bary, uv_vertices[uv_faces[face_ids]])
        mapped_uv = transform_mesh(mapped_uv, mapped_uv[ALIGN], source[ALIGN])
        meshes = {
            "faceStudio": source,
            "uvFaceFusionThreeView": mapped_uv,
            "candidate": np.asarray(prediction["candidatePositionsCm"], dtype=np.float64).reshape(468, 3),
            "topologyGuarded": np.asarray(prediction["topologyGuardedPositionsCm"], dtype=np.float64).reshape(468, 3),
            "topologyGuardedLocalRatioWarp": np.asarray(
                prediction["topologyGuardedLocalRatioWarpPositionsCm"], dtype=np.float64).reshape(468, 3),
        }
        scores = {name: evaluate(mesh, target, float(target_row["referenceRatio"]))
                  for name, mesh in meshes.items()}
        per_subject[str(sid)] = {"scores": scores, "inputImageSha256": image_hashes,
                                 "cachedUvInputSha256": actual_cache_hash}

    subjects = sorted(target_by_id)
    summary = {name: {metric: float(np.mean([per_subject[str(sid)]["scores"][name][metric] for sid in subjects]))
                      for metric in ("whole468MaeMm", "nose12MaeMm", "ratioApePercent",
                                     "noseLengthMaeMm", "nasalHeightMaeMm", "alarWidthMaeMm")}
               for name in variants}
    paired_vs_uv = {}
    for vi, name in enumerate(variants):
        if name == "uvFaceFusionThreeView":
            continue
        paired_vs_uv[name] = {
            metric: paired(
                np.asarray([per_subject[str(sid)]["scores"][name][metric] for sid in subjects]),
                np.asarray([per_subject[str(sid)]["scores"]["uvFaceFusionThreeView"][metric] for sid in subjects]),
                20261240 + vi * 20 + mi,
            )
            for mi, metric in enumerate(("whole468MaeMm", "nose12MaeMm", "ratioApePercent",
                                         "noseLengthMaeMm", "nasalHeightMaeMm", "alarWidthMaeMm"))
        }
    result = {
        "dataset": "RealDenseFace-Ava256 reused 11-person validation",
        "candidateViews": [0, 1, 2],
        "baselineViews": [0, 1, 2],
        "alignment": "seven corresponding non-nasal vertices 33,133,263,362,61,291,152; each mesh aligned to the same registered scan-derived 468 target; global scale is fitted per mesh",
        "comparison": "UVFaceFusion uses its official fusion network and mesh export on the exact BF16 per-view canonical UV caches used by the frozen three-view candidate. Both outputs are mapped to the same 468 canonical vertices before scoring.",
        "inputHashVerification": {"subjects": len(subjects), "viewIndices": [0, 1, 2],
                                  "matchedPhotoHashes": 3 * len(subjects),
                                  "matchedUvCacheHashes": len(subjects),
                                  "source": "Each input photo hash matches the RealDenseFace validation target manifest and the staged VGGTFace validation input manifest; each UV output records the same cached per-view UV file consumed by the candidate."},
        "summary": summary,
        "pairedAgainstMatchedUVFaceFusion": paired_vs_uv,
        "perSubject": per_subject,
        "limitations": [
            "The 11-person validation split has been reused for research and is not an independent final test.",
            "The target is a registered scan-derived 468-point FLAME fit rather than raw scan-surface distance.",
            "UVFaceFusion and the candidate share the cached BF16-weight VGGT inputs; the FP32 end-to-end official runner could not complete on this 8 GB GPU due CUDA allocation failures.",
            "UVFaceFusion 6,986-vertex output is mapped to the 468-point template by the benchmark's fixed canonical barycentric mapping, so dense topology detail is not scored here.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "summary": summary,
                      "pairedAgainstMatchedUVFaceFusion": paired_vs_uv}, indent=2), flush=True)


if __name__ == "__main__":
    main()

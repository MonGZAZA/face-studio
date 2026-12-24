"""Test Pan Shot-fitted scalar adaptations on independent 3dMDLab scans."""
from __future__ import annotations

import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
COHORT = DATA / "3dmdlab-real"
BASE_TRANSFER = DATA / "3dwf-uv-input-ratio-panshot-transfer.json"
PAN_ADAPT = DATA / "3dwf-uv-ratio-interval-crosscapture-adaptation.json"
COMPARATOR = DATA / "dense-benchmark" / "3dmdlab-face-studio-surface-comparison.json"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all" / "subjects"
OUT = DATA / "panshot-interval-scalar-3dwf-3dmdlab-scan-test.json"
MESH_DIR = DATA / "panshot-interval-scalar-3dwf-3dmdlab-meshes"
STABLE_FS_IDS = (33, 133, 362, 263, 61, 291, 152)
STABLE_SCAN_IDS = (36, 39, 42, 45, 48, 54, 8)
RATIO_SCAN_IDS = (31, 35, 39, 42)
sys.path.insert(0, str(ROOT / "research"))

from benchmark_uv_surface_projection import project_template  # noqa: E402
from calibrate_3dwf_ratio_transfer_on_realdenseface_train import (  # noqa: E402
    ARCHIVE, FACE_TOPOLOGY, MESH_FILE, fit_fold_models, predict_ratio,
)
from dense_ply_io import read_ply, write_ply, TriangleMesh  # noqa: E402
from evaluate_3dwf_input_mesh_only_shape_conditioned_correction import prepare_photo_only  # noqa: E402
from experiment_native_uvfacefusion_ratio_warp_3dmdlab import local_width_warp  # noqa: E402
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality  # noqa: E402
from score_3dmdlab_face_studio_surface import (  # noqa: E402
    anchors, apply_landmarks, face_region_surface_error, surface_error,
    template_point_correspondences, uniform_surface,
)
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402
from score_3dmdlab_surface import read_obj, transform_mesh  # noqa: E402
from score_dense_benchmark import measure, reference_anchors  # noqa: E402
from score_realdenseface_dense_surface_shape_cues import canonical_fs  # noqa: E402


def compare_subject(rows: list[dict], candidate_key: str, baseline_key: str,
                    metric: tuple[str, ...], seed: int) -> dict:
    by_subject: dict[int, list[float]] = {}
    for row in rows:
        a, b = row[candidate_key], row[baseline_key]
        for key in metric[:-1]:
            a, b = a[key], b[key]
        by_subject.setdefault(int(row["subject"]), []).append(float(a[metric[-1]]) - float(b[metric[-1]]))
    subjects = sorted(by_subject)
    deltas = np.asarray([np.mean(by_subject[sid]) for sid in subjects])
    rng = np.random.default_rng(seed)
    boot = rng.choice(deltas, (50_000, len(deltas)), replace=True).mean(axis=1)
    signs = np.asarray([[1 if mask & (1 << i) else -1 for i in range(len(deltas))]
                        for mask in range(1 << len(deltas))], dtype=np.float64)
    return {
        "meanCandidateMinusBaseline": float(deltas.mean()),
        "subjectBootstrapCi95": [float(x) for x in np.quantile(boot, [.025, .975])],
        "exactTwoSidedSignFlipP": float(np.mean(np.abs((signs * deltas).mean(axis=1)) >= abs(deltas.mean()) - 1e-12)),
        "subjectsCandidateLower": int((deltas < 0).sum()),
        "independentSubjects": len(subjects),
        "perSubjectDeltas": {str(sid): float(delta) for sid, delta in zip(subjects, deltas)},
    }


def main() -> None:
    base = json.loads(BASE_TRANSFER.read_text(encoding="utf-8"))
    adaptation = json.loads(PAN_ADAPT.read_text(encoding="utf-8"))
    cal = base["trainingProtocol"]["selectedCalibrator"]
    blend_alpha = float(base["trainingProtocol"]["selectedBlendAlpha"])
    sigma = float(base["trainingProtocol"]["warpSupportSigmaEyeWidth"])
    factors = {
        "source_final_to_fresh": float(adaptation["cohorts"]["pan-shot-final_to_pan-shot-fresh"]["sourceScalar"]),
        "source_fresh_to_final": float(adaptation["cohorts"]["pan-shot-fresh_to_pan-shot-final"]["sourceScalar"]),
    }
    comparator = json.loads(COMPARATOR.read_text(encoding="utf-8"))
    comparator_by_key = {(int(row["subject"]), row["captureKey"]): row for row in comparator["rows"]}
    raw_warp = "UVFaceFusion native surface + frozen local scan-trained ratio warp"

    full = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    source_records = {int(row["subject"]): {"vertices": np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)}
                      for row in full["rows"]}
    with zipfile.ZipFile(ARCHIVE) as archive:
        clouds = {sid: parse_cloud(archive, sid) for sid in source_records}
        marks = {sid: parse_landmarks(archive, sid) for sid in source_records}
    examples = prepare_photo_only(source_records, clouds, marks)
    selection = json.loads((DATA / "3dwf-input-mesh-only-shape-conditioned-correction.json").read_text(encoding="utf-8"))
    models = fit_fold_models(examples, [row["selected"] for row in selection["outerFolds"]], sorted(source_records))

    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_tex = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv_tex)
    fs_template, _ = canonical_fs()
    map_faces, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    fs_faces = np.asarray(json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    fs_ratio_anchors = fs_template[np.asarray((129, 358, 133, 362))]
    _, uv_anchor_points = measure(uv_template, uv_anchors)
    stable_faces, stable_weights, _ = template_point_correspondences(
        fs_template, uv_template, uv_faces, fs_ratio_anchors, uv_anchor_points, STABLE_FS_IDS)
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm = np.asarray(pickle.load(stream), dtype=np.int64)
    manifest = json.loads((COHORT / "input-manifest.json").read_text(encoding="utf-8"))
    MESH_DIR.mkdir(exist_ok=True)
    rows = []
    quality_by_subject = {}
    for subject_row in manifest["rows"]:
        sid = int(subject_row["subject"])
        native, faces = read_ply(UV_ROOT / str(sid) / "result.ply")
        uv_ratio = float(measure(native, uv_anchors)[0])
        mapped = np.einsum("ij,ijk->ik", bary, native[faces[map_faces]])
        predicted, detail = predict_ratio(mapped, fs_faces, models)
        calibrated = float(np.exp(float(cal["intercept"]) + float(cal["slope"]) * np.log(predicted)))
        base_target = float(np.exp((1 - blend_alpha) * np.log(uv_ratio) + blend_alpha * np.log(calibrated)))
        stable_base = apply_landmarks(native, uv_faces, stable_faces, stable_weights)
        base_candidate, base_alpha = local_width_warp(native, faces, uv_anchors, base_target, sigma)
        target_meshes = {"raw_uv": native, "base_unscaled": base_candidate}
        write_ply(MESH_DIR / f"base_unscaled-subject-{sid:02d}.ply", TriangleMesh(base_candidate, faces))
        quality_by_subject.setdefault(str(sid), {})["base_unscaled"] = mesh_quality(native, base_candidate, faces)
        quality_by_subject[str(sid)]["base_unscaled"]["warpAlpha"] = float(base_alpha)
        for name, factor in factors.items():
            target_ratio = base_target * factor
            warped, alpha = local_width_warp(native, faces, uv_anchors, target_ratio, sigma)
            target_meshes[name] = warped
            write_ply(MESH_DIR / f"{name}-subject-{sid:02d}.ply", TriangleMesh(warped, faces))
            quality_by_subject.setdefault(str(sid), {})[name] = mesh_quality(native, warped, faces)
            quality_by_subject[str(sid)][name]["warpAlpha"] = float(alpha)

        for scan_row in subject_row["reference_scans"]:
            scan_path = COHORT / scan_row["scan"]
            scan = read_obj(scan_path)
            scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
            lm = scan[lsfm]
            scan_stable = anchors(lm, STABLE_SCAN_IDS)
            ratio_anchors = anchors(lm, RATIO_SCAN_IDS)
            iwd = float(np.linalg.norm(ratio_anchors[2] - ratio_anchors[3]))
            actual_ratio = float(np.linalg.norm(ratio_anchors[0] - ratio_anchors[1]) / iwd)
            nose = ratio_anchors[:2].mean(axis=0)
            scan_sample = uniform_surface(np.asarray(scan_mesh.vertices), np.asarray(scan_mesh.faces), seed=7182 + sid)
            aligned_by_key = {}
            for name, mesh in target_meshes.items():
                anchors_468 = apply_landmarks(mesh, uv_faces, stable_faces, stable_weights)
                aligned = transform_mesh(mesh, anchors_468, scan_stable)
                sample = uniform_surface(aligned, faces, seed=20261222 + sid)
                aligned_by_key[name] = {
                    "ratioErrorPercent": abs(float(measure(mesh, uv_anchors)[0]) - actual_ratio) / actual_ratio * 100,
                    "noseSurface": surface_error(sample, scan_sample, nose, iwd),
                    "faceSurface": face_region_surface_error(sample, scan_sample, lm, iwd),
                }
            comp = comparator_by_key[(sid, scan_row["capture_key"])]
            face_studio = {
                "ratioErrorPercent": float(comp["ratioErrorsPercent"]["Face Studio"]),
                "noseSurface": comp["surface"]["Face Studio"],
                "faceSurface": comp["faceSurface"]["Face Studio"],
            }
            rows.append({
                "subject": sid,
                "captureKey": scan_row["capture_key"],
                "referenceRatio": actual_ratio,
                "uvRatio": uv_ratio,
                "raw3dwfRatioOnUvMappedInput": predicted,
                "realdenseCalibratedRatio": calibrated,
                "baseBlendRatio": base_target,
                "faceStudio": face_studio,
                **aligned_by_key,
            })

    metrics = {
        "ratioErrorPercent": ("ratioErrorPercent",),
        "noseSurface": ("noseSurface", "symmetricChamferMeanPercentIwd"),
        "faceSurface": ("faceSurface", "symmetricChamferMeanPercentIwd"),
    }

    def means(key: str) -> dict:
        return {metric: float(np.mean([
            row[key][metric] if metric == "ratioErrorPercent" else row[key][metric]["symmetricChamferMeanPercentIwd"]
            for row in rows])) for metric in metrics}

    comparisons = {}
    for candidate_key in factors:
        comparisons[candidate_key] = {
            "candidateMinusFaceStudio": {metric: compare_subject(rows, candidate_key, "faceStudio", path, 20261321 + i)
                                          for i, (metric, path) in enumerate(metrics.items())},
            "candidateMinusRawUv": {metric: compare_subject(rows, candidate_key, "raw_uv", path, 20261331 + i)
                                    for i, (metric, path) in enumerate(metrics.items())},
            "candidateMinusBaseUnscaled": {metric: compare_subject(rows, candidate_key, "base_unscaled", path, 20261341 + i)
                                            for i, (metric, path) in enumerate(metrics.items())},
        }
    output = {
        "dataset": "iBUG 3dMDLab real, registered LSFM scans",
        "independentSubjects": len({row["subject"] for row in rows}),
        "scanRows": len(rows),
        "method": "Apply each Pan Shot source-cohort interval scalar to the same frozen UV-input 3DWF candidate and local UV mesh warp, then score on 3dMDLab scans.",
        "trainingAndSelection": {
            "3dwfPredictor": "3DWF only",
            "ratioCalibratorAndBlend": "RealDenseFace training only",
            "PanShotScalars": factors,
            "PanShotLabelsUsedFor": "Source-cohort scalar estimation only; never used for 3dMDLab prediction or selection.",
            "3dmdlabLabelsUsedFor": "Scoring only.",
            "meanCanonicalUvToFsMappingDistance": float(np.mean(mapping_distance)),
        },
        "meanMetrics": {key: means(key) for key in ("faceStudio", "raw_uv", "base_unscaled", *factors.keys())},
        "comparisons": comparisons,
        "meshQualityBySubject": quality_by_subject,
        "allCandidateMeshesPassTopologyChecks": all(
            quality["degenerate"] == 0 and quality["orientationFlips"] == 0 and
            quality["areaRatioBelow0_1"] == 0 and quality["areaRatioAbove10"] == 0
            for subject in quality_by_subject.values() for quality in subject.values()),
        "limitations": [
            "Four independent people and eight expression scans.",
            "Pan Shot source scalars were fit on small, interval-valued cohorts; this is a transfer stress test, not model selection on 3dMDLab.",
            "Surface scores are custom sampled Chamfer diagnostics, not official ITWMM ARMSE.",
            "The ratio calibration changes local alar width; it cannot establish phone photo surface accuracy without scans from the phone cohort.",
        ],
        "perScan": rows,
    }
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "meanMetrics": output["meanMetrics"],
                      "comparisons": {name: {"candidateMinusFaceStudio": block["candidateMinusFaceStudio"],
                                             "candidateMinusRawUv": block["candidateMinusRawUv"]}
                                      for name, block in comparisons.items()},
                      "topologyAllPassed": output["allCandidateMeshesPassTopologyChecks"]}, indent=2))


if __name__ == "__main__":
    main()

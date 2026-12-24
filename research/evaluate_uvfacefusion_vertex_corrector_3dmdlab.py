"""Frozen two-view UVFaceFusion corrector transfer to iBUG 3dMDLab.

No 3dMDLab scan is used by the prediction path. The existing paired scans are
loaded only for the post-hoc four-anchor aligned surface diagnostic.
"""
from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
import experiment_uvfacefusion_three_view_vertex_corrector as exp
import experiment_two_view_mesh_ratio_calibration as ratio_calibration
import experiment_two_view_joint_width_iod_calibration as joint_calibration
from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_dense_uv_correction import write_ply, measurements
from score_3dmdlab_surface import COHORT, surface_error, transform_mesh
from score_realdenseface_dense_surface_shape_cues import dense_shape
from score_3dmdlab_surface import read_obj


def main() -> None:
    exp.VIEWS = (0, 1)
    model_path = DATA / "uvfacefusion-2-view-vertex-corrector-0-4.json"
    model_report = json.loads(model_path.read_text(encoding="utf-8"))
    model = {key: np.asarray(value, dtype=np.float64) if isinstance(value, list) else value
             for key, value in model_report["model"].items()}
    ratio_report = json.loads((DATA / "two-view-mesh-ratio-calibration.json").read_text(encoding="utf-8"))
    ratio_head = ratio_report["ratioHead"]
    ratio_model = {"mean": np.asarray(ratio_head["featureMean"], dtype=np.float64),
                   "scale": np.asarray(ratio_head["featureScale"], dtype=np.float64),
                   "targetMean": float(ratio_head["targetMean"]),
                   "coef": np.asarray(ratio_head["coefficients"], dtype=np.float64)}
    face_ratio_report = json.loads((DATA / "two-view-face-mesh-ratio-calibration.json").read_text(encoding="utf-8"))
    face_ratio_head = face_ratio_report["ratioHead"]
    face_ratio_model = {"mean": np.asarray(face_ratio_head["featureMean"], dtype=np.float64),
                        "scale": np.asarray(face_ratio_head["featureScale"], dtype=np.float64),
                        "targetMean": float(face_ratio_head["targetMean"]),
                        "coef": np.asarray(face_ratio_head["coefficients"], dtype=np.float64)}
    joint_report = json.loads((DATA / "two-view-joint-width-iod-calibration.json").read_text(encoding="utf-8"))
    dimension_head = joint_report["dimensionModel"]
    joint_model = {"xMean": np.asarray(dimension_head["xMean"], dtype=np.float64),
                   "xScale": np.asarray(dimension_head["xScale"], dtype=np.float64),
                   "yMean": np.asarray(dimension_head["yMean"], dtype=np.float64),
                   "coef": np.asarray(dimension_head["coefficients"], dtype=np.float64)}
    mesh_report = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))
    endpoint_report = json.loads((DATA / "skullptor-normal-estimator" /
                                  "3dmdlab-multidomain-endpoint-ridge-fullresize.json").read_text(encoding="utf-8"))
    manifest = json.loads((COHORT / "input-manifest.json").read_text(encoding="utf-8"))
    fs_template, fs_faces = exp.canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    face_ids, bary, _ = project_template(fs_template, uv_template, uv_faces)
    matched_uv_report = json.loads((DATA / "dense-benchmark" / "uvfacefusion" /
                                    "3dmdlab-two-view-fusion-matched" / "report.json").read_text(encoding="utf-8"))
    matched_uv_by = {int(item["subject"]): item for item in matched_uv_report["rows"]}
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm_ids = np.asarray(pickle.load(stream), dtype=np.int64)
    scan_anchor_ids = lsfm_ids[np.asarray([31, 35, 39, 42])]
    rows = []
    output_mesh_dir = DATA / "dense-benchmark" / "uvfacefusion-two-view-ratio-calibrated-3dmdlab-meshes"
    output_mesh_dir.mkdir(parents=True, exist_ok=True)

    for subject_row in manifest["rows"]:
        sid = int(subject_row["subject"])
        mesh_row = next(row for row in mesh_report["rows"] if int(row["subject"]) == sid)
        base = np.asarray(mesh_row["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        multidomain = np.asarray(endpoint_report["predictedMeshes"][str(sid)]["refinedCm"],
                                 dtype=np.float64).reshape(468, 3)
        row = {"subject": sid, "positionsCm": base.reshape(-1).tolist()}
        proposals, support = exp.load_cues(row, face_ids, bary, uv_faces, uv_coords, split="external")
        x, _, iod = exp.make_features(base, proposals, support)
        raw = base + exp.predict(model, x[None])[0] * iod
        learned = base + (raw - base) * np.asarray(model["vertexGain"], dtype=np.float64)[:, None]
        smoothing = model["meshSmoothing"]
        learned = base + exp.smooth_displacement(learned - base, fs_faces,
                                                  float(smoothing["strength"]),
                                                  int(smoothing["steps"]))
        guard_scale, quality = exp.topology_safe_scale(base, learned, fs_faces)
        learned_safe = base + guard_scale * (learned - base)
        learned_ratio = exp.alar_ratio(learned_safe)
        ratio_delta = ratio_calibration.predict(
            ratio_model, ratio_calibration.ratio_features(learned_safe)[None])[0]
        calibrated_ratio = learned_ratio * float(np.exp(ratio_delta))
        calibrated_raw = exp.local_alar_ratio_warp(
            learned_safe, calibrated_ratio,
            float(ratio_report["selection"]["selected"]["beta"]),
            float(ratio_report["selection"]["selected"]["sigmaIod"]))
        calibrated_scale, calibrated_quality = exp.topology_safe_scale(base, calibrated_raw, fs_faces)
        ratio_adjusted = base + calibrated_scale * (calibrated_raw - base)
        raw_face_ratio = exp.alar_ratio(base)
        face_ratio_delta = ratio_calibration.predict(
            face_ratio_model, ratio_calibration.ratio_features(base)[None])[0]
        face_predicted_ratio = raw_face_ratio * float(np.exp(face_ratio_delta))
        face_ratio_raw_mesh = exp.local_alar_ratio_warp(
            base, face_predicted_ratio,
            float(face_ratio_report["trainingOnlySelection"]["selected"]["beta"]),
            float(face_ratio_report["trainingOnlySelection"]["selected"]["sigmaIod"]))
        face_ratio_scale, face_ratio_quality = exp.topology_safe_scale(base, face_ratio_raw_mesh, fs_faces)
        face_ratio_adjusted = base + face_ratio_scale * (face_ratio_raw_mesh - base)
        joint_factors = joint_calibration.predict(
            joint_model, ratio_calibration.ratio_features(base)[None])[0]
        joint_config = joint_report["selected"]
        joint_adjusted, joint_scale, joint_quality = joint_calibration.warp(
            base, joint_factors, float(joint_config["widthStrength"]),
            float(joint_config["iodStrength"]), float(joint_config["noseSigmaIod"]),
            float(joint_config["eyeSigmaIod"]), fs_faces)
        exported = {}
        for name, mesh in (("nativeFaceRatioHead", face_ratio_adjusted),
                           ("jointWidthIodHead", joint_adjusted)):
            mesh_path = output_mesh_dir / f"subject-{sid:03d}-{name}.ply"
            write_ply(mesh_path, mesh, fs_faces)
            exported[name] = {"meshPly": str(mesh_path.relative_to(DATA)),
                              "measurementsCm": measurements(mesh)}
        combined_raw = learned_safe + (multidomain - base)
        combined_scale, combined_quality = exp.topology_safe_scale(base, combined_raw, fs_faces)
        combined = base + combined_scale * (combined_raw - base)
        uv_row = matched_uv_by[sid]
        uv_vertices, uv_topology = read_ply(ROOT / uv_row["mesh"])
        if not np.array_equal(uv_topology, uv_faces):
            raise ValueError(f"UVFaceFusion topology mismatch for subject {sid}")
        uvff = np.einsum("ij,ijk->ik", bary, uv_vertices[uv_topology[face_ids]])
        uvff = transform_mesh(uvff, uvff[[33, 133, 362, 263, 61, 291, 152]],
                              base[[33, 133, 362, 263, 61, 291, 152]])
        warp_selection = model_report["trainingOofLocalRatioWarpSelection"]
        beta, sigma = float(warp_selection["selectedBeta"]), float(warp_selection["selectedSigmaIod"])
        warped = exp.local_alar_ratio_warp(learned_safe, exp.alar_ratio(uvff), beta, sigma)
        warp_scale, warp_quality = exp.topology_safe_scale(base, warped, fs_faces)
        candidate = base + warp_scale * (warped - base)
        ratio_only_raw = exp.local_alar_ratio_warp(base, exp.alar_ratio(uvff), beta, sigma)
        ratio_only_scale, ratio_only_quality = exp.topology_safe_scale(base, ratio_only_raw, fs_faces)
        ratio_only = base + ratio_only_scale * (ratio_only_raw - base)

        for scan_ref in subject_row["reference_scans"]:
            scan = read_obj(COHORT / scan_ref["scan"])
            target_anchors = scan[scan_anchor_ids]
            eye_span = float(np.linalg.norm(target_anchors[2] - target_anchors[3]))
            nose = target_anchors[:2].mean(axis=0)
            scored = {}
            for name, mesh in (("faceStudio", base), ("twoViewUVFaceFusion", uvff),
                               ("ratioWarpOnly", ratio_only), ("learnedResidualOnly", learned_safe),
                               ("frozenCorrector", candidate), ("multiDomainEndpoint", multidomain),
                               ("combinedResiduals", combined),
                               ("meshRatioCalibrated", ratio_adjusted),
                               ("faceStudioRatioCalibrated", face_ratio_adjusted),
                               ("faceStudioJointDimensionCalibrated", joint_adjusted)):
                aligned = transform_mesh(mesh, mesh[[129, 358, 133, 362]], target_anchors)
                scored[name] = surface_error(aligned, scan, nose, eye_span)
            ratios = {name: exp.alar_ratio(mesh) for name, mesh in
                      (("faceStudio", base), ("twoViewUVFaceFusion", uvff),
                       ("ratioWarpOnly", ratio_only), ("learnedResidualOnly", learned_safe),
                       ("frozenCorrector", candidate), ("multiDomainEndpoint", multidomain),
                       ("combinedResiduals", combined),
                       ("meshRatioCalibrated", ratio_adjusted),
                       ("faceStudioRatioCalibrated", face_ratio_adjusted),
                       ("faceStudioJointDimensionCalibrated", joint_adjusted))}
            truth_ratio = float(scan_ref["ratio"])
            for name in ratios:
                scored[name]["alarRatioApePercent"] = abs(ratios[name] / truth_ratio - 1) * 100
            rows.append({"subject": sid, "captureKey": scan_ref["capture_key"],
                         "topologyGuardScale": guard_scale, "warpGuardScale": warp_scale,
                         "topologyQuality": quality, "warpTopologyQuality": warp_quality,
                         "ratioOnlyGuardScale": ratio_only_scale,
                         "ratioOnlyTopologyQuality": ratio_only_quality,
                         "ratioHeadTopologyScale": calibrated_scale,
                         "ratioHeadTopologyQuality": calibrated_quality,
                         "predictedCalibratedRatio": calibrated_ratio,
                         "faceStudioRatioTopologyScale": face_ratio_scale,
                         "faceStudioRatioTopologyQuality": face_ratio_quality,
                         "faceStudioPredictedRatio": face_predicted_ratio,
                         "jointDimensionTopologyScale": joint_scale,
                         "jointDimensionTopologyQuality": joint_quality,
                         "jointDimensionPredictedLogFactors": joint_factors.tolist(),
                         "exportedCalibratedMeshes": exported,
                         "combinedGuardScale": combined_scale,
                         "combinedTopologyQuality": combined_quality,
                         "scores": scored})

    names = ("faceStudio", "twoViewUVFaceFusion", "ratioWarpOnly", "learnedResidualOnly",
             "frozenCorrector", "multiDomainEndpoint", "combinedResiduals",
             "meshRatioCalibrated", "faceStudioRatioCalibrated",
             "faceStudioJointDimensionCalibrated")
    by_subject = sorted({row["subject"] for row in rows})
    summary = {}
    for name in names:
        subject_values = []
        for sid in by_subject:
            rr = [r["scores"][name] for r in rows if r["subject"] == sid]
            subject_values.append({key: float(np.mean([item[key] for item in rr]))
                                   for key in ("normalized_chamfer_mean_percent_iwd", "alarRatioApePercent")})
        summary[name] = {key: float(np.mean([r[key] for r in subject_values]))
                         for key in subject_values[0]}
    paired = {}
    base_values = {}
    for sid in by_subject:
        rr = [r["scores"]["faceStudio"] for r in rows if r["subject"] == sid]
        base_values[sid] = {key: float(np.mean([item[key] for item in rr]))
                            for key in ("normalized_chamfer_mean_percent_iwd", "alarRatioApePercent")}
    rng = np.random.default_rng(20261224)
    for name in names[1:]:
        candidate = {}
        for sid in by_subject:
            rr = [r["scores"][name] for r in rows if r["subject"] == sid]
            candidate[sid] = {key: float(np.mean([item[key] for item in rr]))
                              for key in base_values[sid]}
        paired[name] = {}
        for metric in base_values[by_subject[0]]:
            delta = np.asarray([candidate[sid][metric] - base_values[sid][metric] for sid in by_subject])
            draws = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
            signs = np.asarray([[1 if (bits >> i) & 1 else -1 for i in range(len(delta))]
                                for bits in range(1 << len(delta))])
            null = (signs * delta).mean(axis=1)
            paired[name][metric] = {"meanDeltaCandidateMinusFaceStudio": float(delta.mean()),
                                    "subjectBootstrapCI95": [float(v) for v in np.quantile(draws, [.025, .975])],
                                    "subjectsImproved": int(np.sum(delta < 0)),
                                    "exactTwoSidedSignFlipP": float(np.mean(np.abs(null) >= abs(delta.mean())))}
    out = DATA / "dense-benchmark" / "uvfacefusion-two-view-corrector-3dmdlab-transfer.json"
    report = {"method": "Frozen RealDenseFace-trained two-view corrector and mesh-derived width/IOD heads. A five-view UV ratio cue is also included as an earlier exploratory comparator. All variants use two 3dMDLab photos and no scan input at inference. Training used source views 0/4 while this external cohort uses views 0/1, so this is matched view-count, not matched camera geometry.",
              "model": str(model_path.relative_to(ROOT)), "independentSubjects": len(by_subject),
              "scanReferences": len(rows), "alignmentAndMetric": "Four scan-defined alar/inner-canthal anchors; symmetric nearest-vertex distance within two IWD; normalized by IWD. Diagnostic, not official benchmark metric.",
              "summaryMeanOfSubjectMeans": summary, "pairedAgainstFaceStudio": paired, "rows": rows,
              "limitations": ["Only four independent subjects.", "Two scans per subject are averaged and are not independent units.", "Four-anchor alignment conditions placement on scan landmarks.", "Nearest-vertex distance approximates point-to-triangle surface distance.", "Corrector training used source views 0/4 while this external cohort uses views 0/1.", "The ratio heads are trained on scan-fitted RealDenseFace targets and were not independently tuned for 3dMDLab.", "Result is a small transfer diagnostic and does not establish natural-phone-photo generalization."]}
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()

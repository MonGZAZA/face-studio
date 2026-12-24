"""Frozen input-mesh-only 3DWF residual transfer check on iBUG 3dMDLab.

The 3DWF correction model and settings are frozen before scoring 3dMDLab.
Scan landmarks are used only for the shared evaluation alignment and metrics.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))

from evaluate_3dwf_input_mesh_only_shape_conditioned_correction import (  # noqa: E402
    ARCHIVE, FACE_TOPOLOGY, MESH_FILE, canonical_frame, prepare_photo_only,
)
from evaluate_3dwf_nested_sensor_shape_correction import fold_for  # noqa: E402
from evaluate_3dwf_multiobjective_sensor_shape_correction import largest_topology_safe_alpha  # noqa: E402
from evaluate_3dwf_shape_conditioned_sensor_correction import fit_predictor  # noqa: E402
from score_3dmdlab_face_studio_surface import (  # noqa: E402
    DATA as _DATA, COHORT, face_region_surface_error, surface_error, uniform_surface,
    anchors as take_anchors,
)
from score_3dmdlab_surface import transform_mesh, read_obj  # noqa: E402

OUTPUT = DATA / "3dwf-input-mesh-only-correction-3dmdlab-transfer.json"
FS_MESHES = DATA / "3dmdlab-face-studio-meshes.json"
FS_LANDMARKS = DATA / "3dmdlab-face-studio-landmarks.json"
MANIFEST = COHORT / "input-manifest.json"
SCAN_LANDMARK_INDEX = ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl"
STABLE_FS_IDS = (33, 133, 362, 263, 61, 291, 152)
STABLE_SCAN_IDS = (36, 39, 42, 45, 48, 54, 8)


def bootstrap_delta(raw: list[float], corrected: list[float]) -> dict:
    by_subject = sorted(set(r["subject"] for r in raw))
    def mean_by_subject(rows: list[float]) -> np.ndarray:
        return np.asarray([np.mean([r["value"] for r in rows if r["subject"] == sid]) for sid in by_subject])
    delta = mean_by_subject(corrected) - mean_by_subject(raw)
    boot = np.random.default_rng(720126).choice(delta, (30_000, len(delta)), replace=True).mean(axis=1)
    return {"meanCandidateMinusRaw": float(delta.mean()),
            "subjectDeltas": {str(s): float(v) for s, v in zip(by_subject, delta, strict=True)},
            "subjectBootstrapCi95": [float(v) for v in np.quantile(boot, [.025, .975])],
            "subjectsImproved": int((delta < 0).sum()), "subjectsWorsened": int((delta > 0).sum()),
            "independentSubjects": len(by_subject)}


def main() -> None:
    # Train only on the 90 3DWF identities, with the input-mesh-only features.
    mesh_data = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    records = {int(r["subject"]): {"vertices": np.asarray(r["positionsCm"], dtype=float).reshape(-1, 3)} for r in mesh_data["rows"]}
    from score_3dwf_dense_pilot import parse_cloud, parse_landmarks
    import zipfile
    clouds, marks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid] = parse_cloud(archive, sid)
            marks[sid] = parse_landmarks(archive, sid)
    train = prepare_photo_only(records, clouds, marks)
    model, support = fit_predictor(sorted(train), train, ridge=0.1)
    settings = {"ridge": 0.1, "strength": 1.0, "source": "mode among five nested 3DWF outer-fold choices; tie resolved to smaller ridge"}
    train_ids = sorted(train)
    train_features = np.stack([train[sid]["feature"] for sid in train_ids])
    def nearest_feature_distance(feature: np.ndarray, bank: np.ndarray) -> float:
        return float(np.sqrt(np.mean((bank - feature[None, :]) ** 2, axis=1)).min())
    loo_distances = [nearest_feature_distance(train_features[i], np.delete(train_features, i, axis=0))
                     for i in range(len(train_features))]
    # Prespecified 95th percentile of training-set leave-one-identity-out distances.
    # This threshold uses no 3dMDLab scan or score.
    domain_threshold = float(np.quantile(loo_distances, 0.95))
    # Cross-fold gate check: threshold is estimated only from each fold's
    # training identities, then used to accept/reject its held-out identities.
    nested_gate = {}
    for fold in range(5):
        fold_train = [sid for sid in train_ids if fold_for(sid) != fold]
        fold_test = [sid for sid in train_ids if fold_for(sid) == fold]
        bank = np.stack([train[sid]["feature"] for sid in fold_train])
        train_loo = [nearest_feature_distance(bank[i], np.delete(bank, i, axis=0))
                     for i in range(len(bank))]
        threshold = float(np.quantile(train_loo, 0.95))
        for sid in fold_test:
            dist = nearest_feature_distance(train[sid]["feature"], bank)
            nested_gate[sid] = {"distance": dist, "threshold": threshold, "accepted": dist <= threshold}
    prior_in_domain = json.loads((DATA / "3dwf-input-mesh-only-shape-conditioned-correction.json").read_text(encoding="utf-8"))
    gated_deltas = []
    for sid_text, row in prior_in_domain["perSubject"].items():
        sid = int(sid_text)
        raw = row["baseline"]["symmetricMeanPercentIod"]
        corrected_score = row["candidate"]["symmetricMeanPercentIod"]
        gated_deltas.append(float(corrected_score - raw) if nested_gate[sid]["accepted"] else 0.0)
    efficacy_by_gate = {}
    for metric in ("symmetricMeanPercentIod", "noseTipErrorPercentIod",
                   "oppositeMouthCornerErrorPercentIod"):
        efficacy_by_gate[metric] = {}
        for accepted in (True, False):
            deltas = []
            for sid_text, row in prior_in_domain["perSubject"].items():
                sid = int(sid_text)
                if nested_gate[sid]["accepted"] == accepted:
                    deltas.append(float(row["candidate"][metric] - row["baseline"][metric]))
            efficacy_by_gate[metric]["accepted" if accepted else "rejected"] = {
                "n": len(deltas), "meanCorrectionMinusRaw": float(np.mean(deltas)),
                "improved": int(sum(d < 0 for d in deltas)), "worsened": int(sum(d > 0 for d in deltas))}

    fs = json.loads(FS_MESHES.read_text(encoding="utf-8"))
    landmark_manifest = json.loads(FS_LANDMARKS.read_text(encoding="utf-8"))
    fs_by_id = {int(r["subject"]): r for r in fs["rows"]}
    marks_by_id = {int(r["subject"]): sorted([x for x in landmark_manifest["rows"] if int(x["subject"]) == int(r["subject"])], key=lambda x: x["view"]) for r in fs["rows"]}
    with SCAN_LANDMARK_INDEX.open("rb") as f:
        lsfm_indices = np.asarray(pickle.load(f), dtype=np.int64)
    topology = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topology["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    raw_scores, corr_scores, raw_face_scores, corr_face_scores = [], [], [], []
    gated_scores, gated_face_scores, per_scan = [], [], []
    for person in manifest["rows"]:
        sid = int(person["subject"])
        fsrow = fs_by_id[sid]
        vertices = np.asarray(fsrow["geometry"]["positionsCm"], dtype=float).reshape(-1, 3)
        feature, basis, iod = canonical_frame(vertices)
        domain_distance = nearest_feature_distance(feature, train_features)
        in_domain = domain_distance <= domain_threshold
        pred = model(feature)
        delta = (pred * iod) @ basis.T
        alpha, quality = largest_topology_safe_alpha(vertices, delta, 1.0, faces)
        corrected = vertices + settings["strength"] * alpha * delta
        # Validate all deformation outputs before scan scoring.
        if quality.get("flippedTriangles", 0) or quality.get("degenerateTriangles", 0):
            raise ValueError(f"Topology gate failed for subject {sid}: {quality}")
        for scan_ref in person["reference_scans"]:
            scan_path = COHORT / scan_ref["scan"]
            scan = read_obj(scan_path)
            scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
            scan_landmarks = scan[lsfm_indices]
            scan_stable = take_anchors(scan_landmarks, STABLE_SCAN_IDS)
            iwd = float(np.linalg.norm(scan_landmarks[39] - scan_landmarks[42]))
            nose = (scan_landmarks[31] + scan_landmarks[35]) * 0.5
            scan_sample = uniform_surface(np.asarray(scan_mesh.vertices), np.asarray(scan_mesh.faces), 87100 + sid)
            result = {"subject": sid, "captureKey": scan_ref["capture_key"]}
            gated = corrected if in_domain else vertices
            for name, source in (("raw", vertices), ("corrected", corrected), ("gated", gated)):
                aligned = transform_mesh(source, take_anchors(source, STABLE_FS_IDS), scan_stable)
                sampled = uniform_surface(aligned, faces, 98200 + sid)
                surf = surface_error(sampled, scan_sample, nose, iwd)
                face = face_region_surface_error(sampled, scan_sample, scan_landmarks, iwd)
                result[name] = {"noseSurface": surf, "faceSurface": face}
                raw_scores.append({"subject": sid, "value": surf["symmetricChamferMeanPercentIwd"]}) if name == "raw" else None
                corr_scores.append({"subject": sid, "value": surf["symmetricChamferMeanPercentIwd"]}) if name == "corrected" else None
                raw_face_scores.append({"subject": sid, "value": face["symmetricChamferMeanPercentIwd"]}) if name == "raw" else None
                corr_face_scores.append({"subject": sid, "value": face["symmetricChamferMeanPercentIwd"]}) if name == "corrected" else None
                gated_scores.append({"subject": sid, "value": surf["symmetricChamferMeanPercentIwd"]}) if name == "gated" else None
                gated_face_scores.append({"subject": sid, "value": face["symmetricChamferMeanPercentIwd"]}) if name == "gated" else None
            result["inputDomain"] = {"nearestTrainingRmsIod": domain_distance,
                                      "leaveOneOut95PercentThreshold": domain_threshold,
                                      "correctionApplied": bool(in_domain)}
            per_scan.append(result)
    output = {"dataset": "iBUG 3dMDLab real", "trainingDataset": "3DWF, 90 identities",
        "method": "Frozen 3DWF input-mesh-only canonical shape residual correction, applied to the Face Studio mesh; no 3dMDLab scan or landmark enters correction inference or model selection.",
        "settings": settings, "supportedVertices": int(support.sum()), "totalVertices": int(len(support)),
        "inputDomainGate": {"feature": "RMS distance between canonicalized input-mesh vertices, normalized by IOD",
            "thresholdSelection": "95th percentile of 90 3DWF leave-one-identity-out nearest-feature distances; fixed before 3dMDLab scoring",
            "threshold": domain_threshold, "trainingLooDistanceMedian": float(np.median(loo_distances)),
            "trainingLooDistance95Percent": domain_threshold,
            "3dmdlabSubjectsAccepted": int(sum(nearest_feature_distance(canonical_frame(np.asarray(fs_by_id[s]["geometry"]["positionsCm"], dtype=float).reshape(-1, 3))[0], train_features) <= domain_threshold for s in fs_by_id)),
            "3dmdlabSubjectsAbstained": int(sum(nearest_feature_distance(canonical_frame(np.asarray(fs_by_id[s]["geometry"]["positionsCm"], dtype=float).reshape(-1, 3))[0], train_features) > domain_threshold for s in fs_by_id)),
            "nested3dwfHeldOutAccepted": int(sum(v["accepted"] for v in nested_gate.values())),
            "nested3dwfHeldOutRejected": int(sum(not v["accepted"] for v in nested_gate.values())),
            "nested3dwfGatedSurfaceDeltaFor90": float(np.mean(gated_deltas)),
            "nested3dwfEfficacyByGate": efficacy_by_gate,
            "nested3dwfAcceptedBySubject": {str(s): v for s, v in nested_gate.items()}},
        "evaluation": "Same seven stable scan-aligned anchors for raw and corrected output; custom symmetric sampled surface distance inside 2 IWD nose mask and scan-defined central-face mask. Not official ITWMM metric.",
        "noseSurface": bootstrap_delta(raw_scores, corr_scores),
        "centralFaceSurface": bootstrap_delta(raw_face_scores, corr_face_scores),
        "gatedNoseSurface": bootstrap_delta(raw_scores, gated_scores),
        "gatedCentralFaceSurface": bootstrap_delta(raw_face_scores, gated_face_scores), "perScan": per_scan,
        "limitations": ["Four independent subjects and eight scans only.", "3DWF Kinect residual targets may not transfer to 3dMDLab multi-camera scans.", "Scan landmarks are used for scoring alignment and masks only.", "This is not phone-photo validation or a production change."]}
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT.relative_to(ROOT)), "noseSurface": output["noseSurface"],
                      "centralFaceSurface": output["centralFaceSurface"], "settings": settings}, indent=2))


if __name__ == "__main__":
    main()

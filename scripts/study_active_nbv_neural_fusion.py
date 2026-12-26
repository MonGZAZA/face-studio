"""Score selected fifth-view policies with frozen CGF-v3-Full neural fusion.

This independent study reuses the locked policy choices and 24-camera detector
outputs. The input-side baseline and leave-one-out meshes are rebuilt from the
five selected MediaPipe views, then the saved Full checkpoint's Stage 1, Stage
2, OOD gate, and topology guard are run without fitting or updating weights.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import (  # noqa: E402
    RIGID_UPPER_FACE,
    align_similarity_to_target,
    compute_view_geometry,
    landmarks_to_canonical_handed,
)
from cgf_net import (  # noqa: E402
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV3,
    TopologySafePCABiharmonicRefinerV3,
)
from run_cgf_phase3_external_transfer import build_view_features_from_lm  # noqa: E402
from run_cgf_v3_suite import DEVICE, infer_v3  # noqa: E402
from study_active_nbv_reconstruction import bootstrap_ci, paired_delta_ci, score  # noqa: E402

ARTIFACTS = ROOT / "artifacts" / "paper_studies"
CHECKPOINT = ROOT / "artifacts" / "cgf_v3_checkpoints" / "CGF-v3-Full.pt"
DETECTIONS = ARTIFACTS / "realdenseface_candidate_landmarks.json"
POLICY_RUN = ARTIFACTS / "active_nbv_reconstruction.json"
MANIFEST = ROOT / "research-data" / "realdenseface-av256-validation-24" / "input-manifest.json"
CACHE = ROOT / "research-data" / "cgf-geometric-cache.npz"
OUT = ARTIFACTS / "active_nbv_neural_fusion.json"
POLICIES = ("active_regional_gain", "active_learned_utility", "random", "max_yaw_spread", "oracle_geometry")
METRICS = ("wholeFaceRmseMm", "noseRmseMm", "tipProjectionErrorMm", "baryRefMapePercent")


def load_models() -> tuple:
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if ckpt.get("name") != "CGF-v3-Full" or not ckpt.get("use_stage2"):
        raise ValueError("Expected the frozen CGF-v3-Full Stage 1 + Stage 2 checkpoint")
    L_cot = torch.from_numpy(ckpt["L_cot"])
    alpha = torch.from_numpy(ckpt["region_alpha"]).to(DEVICE)
    faces = torch.from_numpy(ckpt["triangles"]).to(DEVICE)
    adj = torch.from_numpy(ckpt["adj_1ring"]).to(DEVICE)
    enc = CounterfactualUtilityEncoder(in_features=int(ckpt["in_features"]), n_regions=8, embed_dim=32).to(DEVICE)
    enc.load_state_dict(ckpt["enc_state"]); enc.eval()
    fusion = DiffAnisoCounterfactualFusionV3(468, 8, L_cot=L_cot, use_coalition=True).to(DEVICE)
    fusion.load_state_dict(ckpt["fusion_state"]); fusion.eval()
    ref_state = ckpt["refiner_state"]
    refiner = TopologySafePCABiharmonicRefinerV3(
        pca_basis=torch.from_numpy(ckpt["pca_basis"]),
        pca_scales=torch.from_numpy(ckpt["pca_scales"]),
        L_cot=L_cot,
        aperture_mask=torch.from_numpy(ckpt["aperture_mask"]),
        b_reg=ref_state["b_reg"], b_perp=ref_state["b_perp"], b_para=ref_state["b_para"],
        parallax_mean=ref_state["parallax_mean"], parallax_std=ref_state["parallax_std"],
        embed_dim=32, n_regions=8, parallax_dim=int(ckpt["parallax_dim"]), eta_ref=3.0,
    ).to(DEVICE)
    refiner.load_state_dict(ref_state); refiner.eval()
    return enc, fusion, refiner, alpha, faces, adj, ckpt


def build_neural_input(selected_views: list[int], photo_by_view: dict[int, dict], detections: dict[int, dict],
                       template: np.ndarray, faces_np: np.ndarray, regions: list[np.ndarray]) -> dict:
    views_lm = []
    for view in selected_views:
        photo = photo_by_view[view]
        result = detections[view]
        if not result["faces"]:
            raise ValueError(f"Selected camera {view} has no detector face")
        lm = np.asarray(result["faces"][0]["landmarks"], dtype=np.float32).reshape(-1, 3)
        views_lm.append((lm, float(photo["width"]), float(photo["height"])))

    # Estimate the canonical reference from these five views only. The target
    # scan is deliberately not read while constructing neural inputs.
    raw = [landmarks_to_canonical_handed(lm, width, height) for lm, width, height in views_lm]
    aligned = [align_similarity_to_target(points, template, RIGID_UPPER_FACE)[0] for points in raw]
    m_full = np.mean(aligned, axis=0).astype(np.float32)
    for _ in range(2):
        x_views, d_rays, visibility, _ = compute_view_geometry(views_lm, m_full, faces_np)
        m_full = x_views.mean(axis=0).astype(np.float32)
    x_views, d_rays, visibility, anchor_rmse_cm = compute_view_geometry(views_lm, m_full, faces_np)
    m_loo = np.stack([np.mean(x_views[[j for j in range(5) if j != i]], axis=0) for i in range(5)]).astype(np.float32)
    features = build_view_features_from_lm(views_lm, x_views, d_rays, m_full, m_loo, regions).astype(np.float32)
    return {"X": features[None], "X_views": x_views[None], "d_rays": d_rays[None], "vis": visibility[None],
            "m_full": m_full[None], "m_loo": m_loo[None], "anchorRmseCm": anchor_rmse_cm}


def main() -> None:
    policy_run = json.loads(POLICY_RUN.read_text(encoding="utf-8"))
    detection_doc = json.loads(DETECTIONS.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    detected_by_subject = {int(row["subject"]): {int(v["view"]): v for v in row["views"]} for row in detection_doc["rows"]}
    manifest_by_subject = {int(row["subject"]): row for row in manifest["rows"]}
    results_by_subject = {int(row["subject"]): row for row in policy_run["rows"]}
    with np.load(CACHE, allow_pickle=False) as cache:
        cache_index = {int(subject): i for i, subject in enumerate(cache["va_b_subject"])}
        template = cache["template"].astype(np.float32)
        faces_np = cache["triangles"].astype(np.int64)
        region_labels = cache["region_labels"]
        regions = [np.flatnonzero(region_labels == region) for region in range(8)]
        ref_ratios = cache["va_b_ref_ratio"]
        targets = cache["va_b_target"]

        enc, fusion, refiner, alpha, faces, adj, ckpt = load_models()
        outputs = []
        for subject in policy_run["subjectIds"]:
            subject = int(subject)
            if subject not in cache_index:
                raise ValueError(f"No locked target for active-study subject {subject}")
            selected_row = results_by_subject[subject]
            photo_by_view = {int(photo["view"]): photo for photo in manifest_by_subject[subject]["photos"]}
            detection_row = detected_by_subject[subject]
            per_policy = {}
            cache_i = cache_index[subject]
            for policy in POLICIES:
                picked = [*selected_row["initialViews"], int(selected_row["selected"][policy]["view"])]
                neural_input = build_neural_input(picked, photo_by_view, detection_row, template, faces_np, regions)
                predictions, retention, flips, confidence = infer_v3(
                    enc, fusion, refiner, neural_input, alpha, faces, adj,
                    torch.as_tensor(RIGID_UPPER_FACE, device=DEVICE), domain="rdf")
                if int(flips[0]) != 0:
                    raise AssertionError(f"Topology guard reported {int(flips[0])} flips for subject {subject}/{policy}")
                metrics = score(predictions[0], targets[cache_i].astype(float), float(ref_ratios[cache_i]), region_labels)
                per_policy[policy] = {**metrics, "selectedFifthView": picked[-1],
                                      "anchorRmseCm": float(neural_input["anchorRmseCm"]),
                                      "displacementRetention": float(retention[0]),
                                      "topologyFlips": int(flips[0]), "oodConfidence": float(confidence[0])}
            outputs.append({"subject": subject, "initialViews": selected_row["initialViews"], "policies": per_policy})
            means = [per_policy[p]["wholeFaceRmseMm"] for p in POLICIES]
            print(f"subject {subject}: neural whole RMSE " + ", ".join(f"{p}={v:.2f}" for p, v in zip(POLICIES, means, strict=True)), flush=True)

    rng = np.random.default_rng(20261231)
    summary = {policy: {metric: {"mean": float(np.mean([row["policies"][policy][metric] for row in outputs])),
                                 "bootstrap95Ci": bootstrap_ci(np.asarray([row["policies"][policy][metric] for row in outputs]), rng)}
                        for metric in METRICS} for policy in POLICIES}
    paired = {}
    for baseline in ("active_regional_gain", "random", "max_yaw_spread", "oracle_geometry"):
        paired[f"{baseline}_to_active_learned_utility"] = {
            metric: paired_delta_ci(
                np.asarray([row["policies"][baseline][metric] for row in outputs]),
                np.asarray([row["policies"]["active_learned_utility"][metric] for row in outputs]), rng)
            for metric in METRICS
        }
    result = {
        "study": "Frozen CGF-v3-Full neural five-view fusion under selected fifth-view policies",
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)), "checkpointUse": "frozen; no parameters or OOD gate were fitted on validation subjects",
        "subjects": len(outputs), "subjectIds": [row["subject"] for row in outputs], "policies": list(POLICIES),
        "bootstrapResamples": 10_000, "summary": summary, "pairedContrastsSecondMinusFirst": paired, "rows": outputs,
        "inputProtocol": "Use the five selected detector-valid 24-camera views. Transform normalized MediaPipe 468 landmarks to canonical handed coordinates; estimate m_full from the five views aligned to the saved canonical template; derive X_views, rays and visibility with the existing geometric-cache alignment; set m_loo to the four-view means; rebuild the frozen 20D features; run the exact saved CGF-v3-Full encoder, Stage 1 fusion, Stage 2 refiner with RDF domain and saved OOD gate, and topology guard. Target scans are used only for scoring.",
        "scoringProtocol": "For comparability with the DLT fifth-view benchmark, similarity-align the neural prediction to the same four upper-face anchors before computing whole-face/nose RMSE, nasal-tip projection error, and scan-reference bary ratio APE.",
        "limitations": ["The reconstructed m_full/m_loo inputs are means of selected per-view MediaPipe 3D landmarks, not a replay of the original FaceStudio baseline mesh generator; this is an explicit input-distribution approximation.", "The cameras are the staged calibrated 24-camera pool, not user phone captures.", "The 24-camera validation manifest has 13 held-out source identities; subjects 3 and 4 lack cached five-view replay targets/predictions. The source-identity audit confirms no overlap with the official training manifest, and the 11 available locked-validation targets are scored.", "The per-subject ground-truth-oracle fifth view is target-selected and remains non-deployable."],
    }
    OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} for {len(outputs)} subjects; frozen checkpoint {ckpt['name']}")


if __name__ == "__main__":
    main()

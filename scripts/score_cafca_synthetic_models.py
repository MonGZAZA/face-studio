"""Score B0 and available frozen CGF checkpoints on the staged CAFCA mini set.

CAFCA is synthetic and its seven endpoints are fitted-FLAME pseudo-ground-truth.
Results are auxiliary transfer measurements, not clinical accuracy estimates.
All five views are fused with the production TypeScript operator; scan geometry
is used only by the downstream evaluation scorer for alignment and distances.
"""
from __future__ import annotations

import json
import hashlib
import os
import pickle
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import factorized

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
DATASET = ROOT / "data/external_bench/cafca_mini"
MANIFEST = DATASET / "test_synthetic_manifest.json"
COHORT = DATASET / "test_synthetic_perspective.npz"
OUT = ROOT / "artifacts/external_benchmarks/cafca_mini_model_scores.json"
NODE_HOOK = ("data:text/javascript,import{registerHooks}from'node:module';"
             "registerHooks({resolve(s,c,n){try{return n(s,c)}catch(e){"
             "if(e.code==='ERR_MODULE_NOT_FOUND'&&s.startsWith('.'))return n(s+'.ts',c);throw e}}})")
NODE_RUNNER = r"""
import fs from 'node:fs';
const {fuseShape}=await import('./src/reconstruct/fusion.ts');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
const output=[];
for (const row of input) {
  const views=row.views.map(v=>({landmarks:Float32Array.from(v.landmarks.flat()),width:v.width,height:v.height}));
  const full=Array.from(fuseShape(views,{perspective:false}).positions);
  const loo=views.map((_,drop)=>Array.from(fuseShape(views.filter((__,i)=>i!==drop),{perspective:false}).positions));
  output.push({identity:row.identity,full,loo});
}
process.stdout.write(JSON.stringify(output));
"""


def production_fuse(rows: list[dict]) -> list[dict]:
    payload = json.dumps(rows, separators=(",", ":"))
    result = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "--import", NODE_HOOK,
         "-e", NODE_RUNNER], cwd=ROOT, input=payload, text=True,
        capture_output=True, check=True,
    )
    return json.loads(result.stdout)


def mica_four_anchor_predictions(manifest: dict, landmarks: np.ndarray,
                                 device: torch.device) -> np.ndarray:
    """Run the official MICA checkpoint on each staged view and return four anchors in mm."""
    sys.path.insert(0, str(ROOT / "research-data/MICA"))
    from models.arcface import Arcface
    from models.generator import Generator

    checkpoint_path = ROOT / "data/external_bench/model_weights/mica.tar"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Official MICA checkpoint required: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    flame_state = checkpoint["flameModel"]
    parents = flame_state["generator.parents"].numpy().astype(np.int64)
    flame_file = tempfile.NamedTemporaryFile(suffix=".pkl", delete=False)
    flame_path = flame_file.name
    try:
        pickle.dump({
            "f": flame_state["generator.faces_tensor"].numpy(),
            "v_template": flame_state["generator.v_template"].numpy(),
            "shapedirs": flame_state["generator.shapedirs"].numpy(),
            "posedirs": flame_state["generator.posedirs"].numpy().T.reshape(5023, 3, -1),
            "J_regressor": flame_state["generator.J_regressor"].numpy(),
            "kintree_table": np.stack((parents, np.arange(len(parents)))),
            "weights": flame_state["generator.lbs_weights"].numpy(),
        }, flame_file)
        flame_file.close()
        cfg = SimpleNamespace(n_shape=300, flame_model_path=flame_path,
                              flame_lmk_embedding_path=str(
                                  ROOT / "research-data/MICA/data/FLAME2020/landmark_embedding.npy"))
        generator = Generator(512, 300, 300, 3, cfg, device).eval()
        generator.load_state_dict(flame_state, strict=True)
        arcface = Arcface().eval().to(device)
        arcface.load_state_dict(checkpoint["arcface"], strict=True)
        template = np.float32([[38.2946, 51.6963], [73.5318, 51.5014],
                               [56.0252, 71.7366], [41.5493, 92.3655],
                               [70.7299, 92.2041]])
        predictions = []
        with torch.inference_mode():
            for subject_index, row in enumerate(manifest["rows"]):
                per_view = []
                for view_index, relative in enumerate(row["rgb"]):
                    image_path = DATASET / relative
                    image_bytes = image_path.read_bytes()
                    digest = hashlib.sha256(image_bytes).hexdigest()
                    if digest != row["rgbSha256"][view_index]:
                        raise ValueError(f"CAFCA image hash mismatch: {relative}")
                    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Could not decode CAFCA image: {relative}")
                    pts = landmarks[subject_index, view_index]
                    source = np.float32([
                        pts[[33, 133], :2].mean(axis=0),
                        pts[[362, 263], :2].mean(axis=0),
                        pts[1, :2], pts[61, :2], pts[291, :2],
                    ])
                    transform, _ = cv2.estimateAffinePartial2D(source, template, method=cv2.LMEDS)
                    if transform is None:
                        raise RuntimeError(f"MICA alignment failed for {relative}")
                    crop = cv2.warpAffine(image, transform, (112, 112))
                    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
                    crop = (crop / 255.0 - 0.5) / 0.5
                    tensor = torch.from_numpy(crop.transpose(2, 0, 1)).unsqueeze(0).to(device)
                    embedding = arcface(tensor)
                    shape = generator.regressor(embedding)
                    _, _, lmk68 = generator.generator(shape_params=shape)
                    per_view.append(lmk68[0, [31, 35, 39, 42]].cpu().numpy() * 1000.0)
                predictions.append(np.mean(per_view, axis=0))
        assert np.asarray(predictions).shape == (len(manifest["rows"]), 4, 3)
        return np.asarray(predictions, dtype=np.float64)
    finally:
        if not flame_file.closed:
            flame_file.close()
        if os.path.exists(flame_path):
            os.unlink(flame_path)


def bootstrap_mean_ci(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(10_000, len(values)))
    return [float(value) for value in np.quantile(values[draws].mean(axis=1), [.025, .975])]


def main() -> None:
    from build_cgf_geometric_cache import (  # repository feature definitions, read-only
        KEEP_IDX, compute_disagreement_features, compute_view_geometry, within_subject_normalize,
    )
    from build_counterfactual_8region_dataset import (
        REGION_NAMES, REGION_SEEDS, align_2d_residual, build_8region_partition,
        extract_view_region_features,
    )
    from score_rdf_locked_frozen_models import frozen_predictions
    from eval_m3dfb_dense_metrology import DEVICE, FLAME, score_row
    from cgf_net import local_jacobian_topology_guard
    from benchmark_external_sota import (BASE_SEED, UVGeoMLPFusion, WoodProb3DMMMV,
                                         vggtface_lap_ba_batch)
    from build_cgf_geometric_cache import compute_vertex_normals

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["evaluationOnly"] is True
    assert manifest["groundTruthStatus"].startswith("synthetic fitted FLAME")
    assert not manifest["knownTrainingIdentities"]
    with np.load(COHORT, allow_pickle=False) as cohort:
        identities = cohort["identity"].astype(str).tolist()
        lm_array = cohort["landmarks"].astype(np.float32)
        wh_array = cohort["image_wh"].astype(np.float32)
        scans = cohort["vertices_mm"].astype(np.float32)
        scan_faces = cohort["faces"].astype(np.int64)
        anchors = cohort["clinical_anchors_mm"].astype(np.float64)
    assert lm_array.shape == (5, 5, 478, 3) and scans.shape == (5, 5023, 3)
    assert anchors.shape == (5, 7, 3)
    view_rows = []
    for i, identity in enumerate(identities):
        view_rows.append({"identity": identity, "views": [
            {"landmarks": lm_array[i, j].tolist(), "width": int(wh_array[i, j, 0]),
             "height": int(wh_array[i, j, 1])} for j in range(5)]})
    fused = production_fuse(view_rows)
    assert [row["identity"] for row in fused] == identities
    base = np.asarray([row["full"] for row in fused], dtype=np.float32).reshape(5, 468, 3)
    loo = np.asarray([row["loo"] for row in fused], dtype=np.float32).reshape(5, 5, 468, 3)

    geometric = np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False)
    template = geometric["template"].astype(np.float64)
    faces = geometric["triangles"].astype(np.int64)
    labels = geometric["region_labels"].astype(np.int64)
    alpha = geometric["region_alpha"].astype(np.float32)
    region_idx = [np.flatnonzero(labels == r) for r in range(len(REGION_NAMES))]
    _, _, _, region_normals = build_8region_partition(template)
    X_views, d_rays, vis, X, = [], [], [], []
    for i in range(5):
        views = [(lm_array[i, j], float(wh_array[i, j, 0]), float(wh_array[i, j, 1]))
                 for j in range(5)]
        xv, dr, vs, _ = compute_view_geometry(views, base[i], faces)
        X_views.append(xv); d_rays.append(dr); vis.append(vs)
        raw = np.zeros((5, len(REGION_NAMES), 18), dtype=np.float32)
        manifest_row = manifest["rows"][i]
        for j, relative in enumerate(manifest_row["rgb"]):
            image_path = DATASET / relative
            gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            pts = lm_array[i, j].astype(np.float64)
            obs_xy = np.column_stack((pts[:468, 0], -pts[:468, 1]))
            reproj = align_2d_residual(obs_xy, base[i, :, :2])
            raw[j] = extract_view_region_features(pts, gray, reproj, region_idx, region_normals)
        disagreement = compute_disagreement_features(xv, dr, base[i], loo[i], region_idx)
        X.append(within_subject_normalize(np.concatenate((raw[:, :, KEEP_IDX], disagreement), axis=-1)))
    model_inputs = {"X": np.asarray(X, dtype=np.float32),
                    "X_views": np.asarray(X_views, dtype=np.float32),
                    "d_rays": np.asarray(d_rays, dtype=np.float32),
                    "vis": np.asarray(vis, dtype=np.float32),
                    "m_full": base, "m_loo": loo}

    if DEVICE.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, (2300 * 1024**2) / torch.cuda.get_device_properties(DEVICE).total_memory), 0)
        torch.cuda.reset_peak_memory_stats(DEVICE)
    models: dict[str, np.ndarray] = {"B0": base.copy()}
    model_flip_audit: dict[str, dict[str, int]] = {}
    adjacency = torch.as_tensor(geometric["adj_1ring"], device=DEVICE)
    face_tensor = torch.as_tensor(faces, device=DEVICE)

    def flip_count(candidate: np.ndarray, reference: np.ndarray) -> int:
        ref_faces = np.cross(reference[faces[:, 1]]-reference[faces[:, 0]],
                             reference[faces[:, 2]]-reference[faces[:, 0]])
        pred_faces = np.cross(candidate[faces[:, 1]]-candidate[faces[:, 0]],
                              candidate[faces[:, 2]]-candidate[faces[:, 0]])
        return int(np.count_nonzero(np.sum(ref_faces * pred_faces, axis=1) <= 0))

    available = []

    def add_guarded_model(model_name: str, prediction: np.ndarray) -> None:
        safe = np.asarray(prediction, dtype=np.float32).copy()
        original_flips = sum(flip_count(safe[i], base[i]) for i in range(5))
        fallbacks = 0
        retentions = []
        for i in range(5):
            if flip_count(safe[i], base[i]):
                base_t = torch.as_tensor(base[i:i+1], device=DEVICE)
                delta_t = torch.as_tensor(safe[i:i+1]-base[i:i+1], device=DEVICE)
                with torch.no_grad():
                    repaired, retention, _ = local_jacobian_topology_guard(
                        base_t, delta_t, face_tensor, adjacency, .10, 12)
                safe[i] = repaired[0].cpu().numpy()
                retentions.append(float(retention.mean().item()))
                if flip_count(safe[i], base[i]):
                    safe[i] = base[i]
                    fallbacks += 1
        final_flips = sum(flip_count(safe[i], base[i]) for i in range(5))
        assert final_flips == 0
        models[model_name] = safe
        model_flip_audit[model_name] = {"originalFlipsRelativeToB0": original_flips,
                                        "b0FallbackSubjects": fallbacks,
                                        "meanGuardRetentionOnRepairedSubjects":
                                            float(np.mean(retentions)) if retentions else 1.0,
                                        "retainedTriangleFlips": final_flips}

    for version in ("v6", "v8", "v9"):
        checkpoint = ROOT / "artifacts" / f"cgf_{version}_checkpoints" / f"CGF-{version}-Full.pt"
        if checkpoint.is_file():
            available.append(version)
            prediction, _, flips, _ = frozen_predictions(version, geometric, model_inputs)
            assert prediction.shape == (5, 468, 3) and int(np.asarray(flips).sum()) == 0
            add_guarded_model(f"CGF-{version}-Full", prediction)

    views_t = torch.as_tensor(model_inputs["X_views"], device=DEVICE)
    rays_t = torch.as_tensor(model_inputs["d_rays"], device=DEVICE)
    vis_t = torch.as_tensor(model_inputs["vis"], device=DEVICE)
    features_t = torch.as_tensor(model_inputs["X"], device=DEVICE)
    base_t = torch.as_tensor(base, device=DEVICE)
    laplacian = torch.as_tensor(geometric["L_cot"], device=DEVICE)
    with torch.no_grad():
        lapba = vggtface_lap_ba_batch(views_t, rays_t, vis_t, base_t, laplacian, n_iters=4)
    add_guarded_model("VGGTFace-LapBA", lapba.cpu().numpy())

    # Refit only the two repository comparator families on their established
    # 232-subject RealDenseFace training split, then transfer once to CAFCA.
    # CAFCA images and geometry are not visible to this training loop.
    train_cache = np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False)
    train = {key: torch.as_tensor(train_cache[f"tr_b_{key}"], device=DEVICE)
             for key in ("X", "X_views", "d_rays", "vis", "m_full")}
    target = torch.as_tensor(train_cache["tr_b_target"], device=DEVICE)
    train_alpha = torch.as_tensor(train_cache["region_alpha"], device=DEVICE)
    template_normals = torch.as_tensor(
        compute_vertex_normals(train_cache["template"].astype(np.float64), faces).astype(np.float32),
        device=DEVICE)
    uv_predictions = None
    for kind in ("wood", "uv"):
        torch.manual_seed(BASE_SEED)
        np.random.seed(BASE_SEED)
        comparator = (WoodProb3DMMMV(train["X"].shape[-1], n_modes=40)
                      if kind == "wood" else UVGeoMLPFusion(468, 48)).to(DEVICE)
        if kind == "wood":
            comparator.fit_pca(train_cache["tr_b_target"])
        optimizer = torch.optim.AdamW(comparator.parameters(), lr=.003, weight_decay=.0001)
        comparator.train()
        for _ in range(90):
            permutation = torch.randperm(len(target), device=DEVICE)
            for batch in permutation.split(64):
                if kind == "wood":
                    prediction = comparator(train["X"][batch], train["X_views"][batch],
                                            train["d_rays"][batch], train["vis"][batch], train_alpha)[0]
                else:
                    prediction = comparator(train["X_views"][batch], train["d_rays"][batch],
                                            train["vis"][batch], train["m_full"][batch], template_normals)
                loss = (prediction - target[batch]).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(comparator.parameters(), 1.0)
                optimizer.step()
        comparator.eval()
        with torch.no_grad():
            if kind == "wood":
                prediction = comparator(features_t, views_t, rays_t, vis_t,
                                        torch.as_tensor(geometric["region_alpha"], device=DEVICE))[0]
                name = "Wood-Prob3DMM-MV"
            else:
                prediction = comparator(views_t, rays_t, vis_t, base_t,
                                        torch.as_tensor(template_normals.cpu().numpy(), device=DEVICE))
                name = "UV-GeoMLP-Fusion"
        add_guarded_model(name, prediction.cpu().numpy())
        if kind == "uv":
            uv_predictions = models[name].copy()
        del comparator, optimizer
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    if uv_predictions is None or "CGF-v9-Full" not in models:
        raise RuntimeError("UV-GeoMLP and frozen CGF-v9 are required for the requested ray-cone pilot")
    edges = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                               faces[:, [2, 0]])), axis=1), axis=0)
    ei, ej = edges.T
    graph = sparse.csr_matrix((np.ones(2*len(edges)), (np.r_[ei, ej], np.r_[ej, ei])),
                              shape=(468, 468))
    graph_laplacian = sparse.diags(np.asarray(graph.sum(axis=1)).ravel()) - graph
    smooth = factorized((sparse.eye(468, format="csr") + .25*graph_laplacian).tocsc())
    cgf_meshes = models["CGF-v9-Full"]
    consensus_meshes = np.empty_like(cgf_meshes)
    consensus_audit = []
    for i in range(5):
        rays = model_inputs["d_rays"][i].astype(np.float64)
        rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
        visibility = model_inputs["vis"][i].mean(axis=1).astype(np.float64)
        visibility /= max(float(visibility.sum()), 1e-12)
        eigenvalues, axes = np.linalg.eigh(np.eye(3) - np.einsum("v,vi,vj->ij", visibility, rays, rays))
        axis = axes[:, 0]
        gain = float(np.clip(1.0 - eigenvalues[0] / max(eigenvalues[1], 1e-12), 0.0, 1.0))
        proposal = gain * smooth((uv_predictions[i] - cgf_meshes[i]) @ axis)[:, None] * axis
        retained = 1.0
        for retained in (1.0, .5, .25, .125, .0625, 0.0):
            candidate = cgf_meshes[i] + retained*proposal
            if flip_count(candidate, base[i]) == 0:
                break
        else:
            raise AssertionError(f"Ray consensus topology failed for {identities[i]}")
        consensus_meshes[i] = candidate
        assert np.max(np.abs((candidate-cgf_meshes[i]) @ axes[:, 1:])) < 1e-6
        consensus_audit.append({"identity": identities[i], "observabilityGain": gain,
                                "topologyRetention": retained,
                                "maxVertexDisplacementMm": float(np.linalg.norm(candidate-cgf_meshes[i], axis=1).max()*10)})
    add_guarded_model("CGF-v9-Full + UV-GeoMLP ray consensus", consensus_meshes)

    # MICA contributes only its four alar/inner-eye predictions. Its official
    # checkpoint is frozen; CAFCA pixels and pseudo-ground-truth do not update it.
    # The correction follows the same visibility-weighted weakest-ray procedure
    # as the UV pilot and is screened against B0 for face orientation.
    from eval_dense_scan_surface import similarity
    mica_anchors = mica_four_anchor_predictions(manifest, lm_array, DEVICE)
    mica_consensus = np.empty_like(cgf_meshes)
    mica_audit = []
    anchor_vertices = np.asarray([129, 358, 133, 362], dtype=np.int64)
    for i in range(5):
        mesh_mm = cgf_meshes[i].astype(np.float64) * 10.0
        rotation, scale, offset = similarity(mica_anchors[i], mesh_mm[anchor_vertices])
        aligned_mica = scale * mica_anchors[i] @ rotation + offset
        rays = model_inputs["d_rays"][i].astype(np.float64)
        rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
        weights = model_inputs["vis"][i][:, anchor_vertices].mean(axis=1).astype(np.float64)
        weights /= max(float(weights.sum()), 1e-12)
        information = np.eye(3) - np.einsum("v,vi,vj->ij", weights, rays, rays)
        eigenvalues, axes = np.linalg.eigh(information)
        axis = axes[:, 0]
        gain = float(np.clip(1.0 - eigenvalues[0] / max(eigenvalues[1], 1e-12), 0.0, 1.0))
        residual = (aligned_mica - mesh_mm[anchor_vertices]) @ axis
        depth = np.zeros(468, dtype=np.float64)
        depth[anchor_vertices] = gain * residual
        unknown = np.setdiff1d(np.arange(468), anchor_vertices)
        system = graph_laplacian + .1 * sparse.eye(468, format="csr")
        depth[unknown] = sparse.linalg.spsolve(
            system[unknown][:, unknown], -system[unknown][:, anchor_vertices] @ depth[anchor_vertices])
        proposal = depth[:, None] * axis / 10.0
        retained = 1.0
        for retained in (1.0, .5, .25, .125, .0625, 0.0):
            candidate = cgf_meshes[i] + retained * proposal
            if flip_count(candidate, base[i]) == 0:
                break
        else:
            raise AssertionError(f"MICA ray consensus topology failed for {identities[i]}")
        mica_consensus[i] = candidate
        mica_audit.append({"identity": identities[i], "observabilityGain": gain,
                           "topologyRetention": retained,
                           "maxVertexDisplacementMm": float(np.linalg.norm(retained*proposal*10, axis=1).max())})
    add_guarded_model("CGF-v9-Full + MICA ray consensus", mica_consensus)

    # Use the scorer's exact point-to-triangle surface metrics. Four evaluation
    # anchors initialize a similarity transform and are not exposed to inference.
    rows_by_model: dict[str, list[dict]] = {}
    dense = np.load(FLAME, allow_pickle=False)
    dense_faces = dense["faces"].astype(np.int64)
    anchor_map = np.asarray([0, 1, 2, 3])  # alar R/L, inner-eye R/L in the source anchor contract
    for name, predictions in models.items():
        rows = []
        for i, identity in enumerate(identities):
            reference = anchors[i, anchor_map]
            pred_mm = predictions[i].astype(np.float64) * 10.0
            row = {"subject": identity, "sourceSubject": identity, "sourceFrame": "five-view",
                   "depth4Positions": predictions[i].tolist(), "referencePointsWorld": reference.tolist()}
            metrics = score_row(row, scans[i].astype(np.float64), dense_faces, faces,
                                base[i].astype(np.float64) * 10.0, labels)
            alar = np.linalg.norm(reference[0] - reference[1])
            icd = np.linalg.norm(reference[2] - reference[3])
            pred_ratio = np.linalg.norm(pred_mm[129] - pred_mm[358]) / np.linalg.norm(pred_mm[133] - pred_mm[362])
            metrics["anchorRatioApePercent"] = float(abs(pred_ratio / (alar / icd) - 1) * 100)
            metrics["predictedAlarIcdRatio"] = float(pred_ratio)
            metrics["pseudoGroundTruthAlarIcdRatio"] = float(alar / icd)
            assert metrics["triangleFlips"] == 0
            rows.append(metrics)
        rows_by_model[name] = rows

    model_summary = {}
    for model, rows in rows_by_model.items():
        metrics = ("predToScanMeanMm", "scanToPredMeanMm", "symmetricMeanMm",
                   "centralSymmetricMeanMm", "centralMeanCurvatureAbsErrorPerMm", "anchorRatioApePercent")
        model_summary[model] = {key: {"mean": float(np.mean([row[key] for row in rows])),
                                        "bootstrap95Ci": bootstrap_mean_ci(np.asarray([row[key] for row in rows]), 611)}
                               for key in metrics}
    baseline = rows_by_model["B0"]
    paired = {}
    for model, rows in rows_by_model.items():
        if model == "B0":
            continue
        paired[model] = {}
        for metric in ("symmetricMeanMm", "centralSymmetricMeanMm", "anchorRatioApePercent"):
            delta = np.asarray([r[metric] - b[metric] for r, b in zip(rows, baseline, strict=True)])
            paired[model][metric] = {"meanDeltaModelMinusB0": float(delta.mean()),
                                     "bootstrap95Ci": bootstrap_mean_ci(delta, 611)}
    paired_v9 = {}
    for consensus_name in ("CGF-v9-Full + UV-GeoMLP ray consensus",
                           "CGF-v9-Full + MICA ray consensus"):
        if consensus_name not in rows_by_model:
            continue
        paired_v9[consensus_name] = {}
        for metric in ("symmetricMeanMm", "centralSymmetricMeanMm", "anchorRatioApePercent"):
            delta = np.asarray([
                consensus_row[metric] - v9_row[metric]
                for consensus_row, v9_row in zip(
                    rows_by_model[consensus_name],
                    rows_by_model["CGF-v9-Full"], strict=True)
            ])
            paired_v9[consensus_name][metric] = {
                "meanDeltaConsensusMinusCGFv9": float(delta.mean()),
                "bootstrap95Ci": bootstrap_mean_ci(delta, 612)}
    peak = float(torch.cuda.max_memory_allocated(DEVICE) / 1024**2) if DEVICE.type == "cuda" else 0.0
    assert peak < 2500
    output = {"study": "CAFCA mini synthetic perspective transfer; auxiliary pseudo-ground-truth only",
              "sourceRevision": manifest["source"]["revision"], "subjects": len(identities),
              "viewsPerSubject": 5, "landmarksPerView": 478, "vertexCount": 5023,
              "anchorProvenance": manifest["anchorProvenance"],
              "groundTruthStatus": manifest["groundTruthStatus"],
              "trainingIdentityOverlap": 0, "modelsScored": list(models),
              "bootstrapResamples": 10000, "peakCudaAllocatedMiB": peak,
              "inferenceProtocol": "Production fuseShape with perspective=false for B0 and exact four-view leave-one-out contexts; frozen RDF CGF checkpoints and locked RDF feature transforms; no CAFCA fitting or target access before scoring.",
              "surfaceProtocol": "Exact point-to-triangle distances in both directions after four pseudo-anchor similarity alignment; target geometry used only for evaluation; orientation checked against B0; zero flips required.",
              "uvRayConsensusAudit": consensus_audit,
              "micaRayConsensusAudit": mica_audit,
              "micaCheckpointSha256": hashlib.sha256((ROOT / "data/external_bench/model_weights/mica.tar").read_bytes()).hexdigest(),
              "micaInferenceProtocol": "Official frozen MICA ArcFace and bundled FLAME checkpoint; five SHA-256-verified selected CAFCA images per identity, aligned from MediaPipe eyes/nose/mouth to the standard 112px ArcFace template; four MICA landmarks averaged per identity; only their residual projected to CGF-v9's weakest visibility-weighted ray-information axis and graph-propagated. MICA weights, image alignment variant, and consensus settings are fixed; CAFCA target geometry is scoring-only.",
              "summary": model_summary, "pairedDeltasVsB0": paired,
              "pairedDeltasRayConsensusVsCGFv9": paired_v9,
              "flipAudit": {"B0": {"retainedTriangleFlips": 0}, **model_flip_audit},
              "rows": rows_by_model, "allTriangleFlips": 0}
    OUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()

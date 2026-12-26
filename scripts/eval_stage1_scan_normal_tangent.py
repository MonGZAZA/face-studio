"""Map canonical 468 UVs onto registered FLAME scans and decompose Stage1 residuals."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
from benchmark_uv_surface_projection import canonical_fs, project_template  # noqa: E402
from dense_ply_io import read_ply  # noqa: E402
from cgf_net import CounterfactualUtilityEncoder, DiffAnisoCounterfactualFusionV3  # noqa: E402

DATA = ROOT / "research-data"
CACHE = DATA / "cgf-geometric-cache.npz"
REG = DATA / "RealDenseFace-Ava256" / "registrations"
OUT = ROOT / "artifacts" / "paper_studies" / "stage1_scan_normal_tangent.json"
ANCHORS = np.asarray([129, 358, 133, 362])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def uv_surface_map() -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], np.ndarray]:
    fs, _ = canonical_fs()
    uv_model, uv_faces_model = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_atlas = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    canonical_face_ids, canonical_weights, _ = project_template(fs, uv_model, uv_faces_model)
    canonical_projected = np.einsum("ij,ijk->ik", canonical_weights, uv_model[uv_faces_model[canonical_face_ids]])
    uv = np.einsum("ij,ijk->ik", canonical_weights, uv_atlas[uv_faces_model[canonical_face_ids]])
    # Face Studio UVs use v=0 at the chin; registered FLAME vertex UVs use v=0 at the atlas bottom.
    uv[:, 1] = 1-uv[:, 1]
    assets = np.load(DATA / "dense-weights" / "realdenseface-flame-assets.npz", allow_pickle=False)
    surface_uv = assets["vertex_uvs"]
    faces = assets["faces"].astype(np.int64)
    triangles = surface_uv[faces]
    candidate_faces: list[np.ndarray] = []
    candidate_weights: list[np.ndarray] = []
    for i, point in enumerate(uv):
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        v0, v1, v2 = b-a, c-a, point-a
        d00 = np.sum(v0*v0, axis=1); d01 = np.sum(v0*v1, axis=1); d11 = np.sum(v1*v1, axis=1)
        d20 = np.sum(v2*v0, axis=1); d21 = np.sum(v2*v1, axis=1)
        den = d00*d11-d01*d01
        v = (d11*d20-d01*d21)/np.maximum(den, 1e-20)
        w = (d00*d21-d01*d20)/np.maximum(den, 1e-20)
        u = 1-v-w
        inside = (den > 1e-15) & (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        ix = np.flatnonzero(inside)
        if not len(ix):
            raise ValueError(f"Canonical UV {i} falls outside registered FLAME UV triangles")
        candidate_faces.append(ix)
        candidate_weights.append(np.column_stack((u[ix], v[ix], w[ix])))
    return faces, candidate_faces, candidate_weights, canonical_projected


def similarity_to_scan(pred: np.ndarray, mapped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source, target = pred[ANCHORS], mapped[ANCHORS]
    sc, tc = source.mean(axis=0), target.mean(axis=0)
    u, singular, vt = np.linalg.svd((source-sc).T @ (target-tc))
    fix = np.eye(3); fix[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ fix @ vt
    scale = np.sum(singular*np.diag(fix))/np.sum((source-sc)**2)
    aligned = scale*(pred-sc)@rotation+tc
    return aligned, rotation


def scan_row(reference: dict, faces: np.ndarray, candidate_faces: list[np.ndarray],
             candidate_weights: list[np.ndarray], canonical_projected: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    reg = np.load(REG / f"{reference['source_subject']}.npz", allow_pickle=False)
    match = np.flatnonzero(reg["frame_ids"].astype(str) == str(reference["source_frame"]))
    if len(match) != 1: raise ValueError(f"Expected one scan frame for {reference['source_subject']}")
    scan = reg["vertices_world"][int(match[0])].astype(float)
    expected_anchors = np.asarray(reference["reference_points_world"], dtype=float)
    canonical_anchors = canonical_projected[ANCHORS]
    canonical_center, target_center = canonical_anchors.mean(axis=0), expected_anchors.mean(axis=0)
    u, singular, vt = np.linalg.svd((canonical_anchors-canonical_center).T @ (expected_anchors-target_center))
    fix = np.eye(3); fix[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ fix @ vt
    scale = np.sum(singular*np.diag(fix))/np.sum((canonical_anchors-canonical_center)**2)
    expected = scale*(canonical_projected-canonical_center)@rotation+target_center
    mapped = np.empty((len(candidate_faces), 3), dtype=float)
    normals = np.empty_like(mapped)
    for i, (ids, bary) in enumerate(zip(candidate_faces, candidate_weights, strict=True)):
        triangles = scan[faces[ids]]
        points = np.einsum("ij,ijk->ik", bary, triangles)
        chosen = int(np.argmin(np.linalg.norm(points-expected[i], axis=1)))
        mapped[i] = points[chosen]
        triangle = triangles[chosen]
        normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
        normals[i] = normal/max(np.linalg.norm(normal), 1e-12)
    anchor_error = np.linalg.norm(mapped[ANCHORS]-expected_anchors, axis=1)
    return mapped, normals, anchor_error


def locked_val_prediction(cache: np.lib.npyio.NpzFile) -> np.ndarray:
    path = ROOT / "artifacts" / "cgf_v3_checkpoints" / "CGF-v3-Stage1.pt"
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    encoder = CounterfactualUtilityEncoder(int(ckpt["in_features"]), n_regions=8, embed_dim=32).to(DEVICE)
    encoder.load_state_dict(ckpt["enc_state"]); encoder.eval()
    fusion = DiffAnisoCounterfactualFusionV3(468, 8, L_cot=torch.from_numpy(ckpt["L_cot"]), use_coalition=True).to(DEVICE)
    fusion.load_state_dict(ckpt["fusion_state"]); fusion.eval()
    with torch.inference_mode():
        x = torch.from_numpy(cache["va_b_X"]).to(DEVICE)
        xv = torch.from_numpy(cache["va_b_X_views"]).to(DEVICE)
        rays = torch.from_numpy(cache["va_b_d_rays"]).to(DEVICE)
        vis = torch.from_numpy(cache["va_b_vis"]).to(DEVICE)
        base = torch.from_numpy(cache["va_b_m_full"]).to(DEVICE)
        loo = torch.from_numpy(cache["va_b_m_loo"]).to(DEVICE)
        utility = encoder(x)[1]
        prediction = fusion(xv, rays, vis, base, loo, utility, torch.from_numpy(ckpt["region_alpha"]).to(DEVICE))[0]
    return prediction.cpu().numpy()


def bootstrap(values: np.ndarray, rng: np.random.Generator, count: int) -> list[float]:
    n = len(values)
    samples = np.asarray([values[rng.integers(0, n, n)].mean() for _ in range(count)])
    return [float(v) for v in np.quantile(samples, [.025, .975])]


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=10_000)
    args = parser.parse_args()
    faces, candidate_faces, candidate_weights, canonical_projected = uv_surface_map()
    oof = json.loads((ROOT / "artifacts" / "paper_studies" / "oof_fuseshape_shapley.json").read_text(encoding="utf-8"))
    oof_rows = {int(r["subject"]): np.asarray(r["fullStage1Prediction"], dtype=float)
                for r in oof["models"]["CGF-v3"]["subjectResults"]}
    train_refs = json.loads((DATA / "realdenseface-av256-train" / "reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
    val_refs = json.loads((DATA / "realdenseface-av256-validation" / "reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
    with np.load(CACHE, allow_pickle=False) as cache:
        validation_predictions = locked_val_prediction(cache)
        val_ids = cache["va_b_subject"].astype(int)
    entries = []
    for sid, prediction in oof_rows.items():
        if str(sid) not in train_refs: raise KeyError(f"Missing train scan frame for subject {sid}")
        mapped, normals, anchor_error = scan_row(train_refs[str(sid)], faces, candidate_faces, candidate_weights, canonical_projected)
        aligned, rotation = similarity_to_scan(prediction, mapped)
        delta = mapped-aligned
        signed = np.sum(delta*normals, axis=1)
        tangent = delta-signed[:, None]*normals
        n_energy, t_energy = np.mean(signed**2), np.mean(np.sum(tangent**2, axis=1))
        entries.append({"split": "train_oof", "subject": sid,
                        "normalRmseMm": float(np.sqrt(n_energy)), "tangentRmseMm": float(np.sqrt(t_energy)),
                        "normalSquaredFraction": float(n_energy/max(n_energy+t_energy, 1e-12)),
                        "scanAnchorErrorsMm": anchor_error.tolist()})
    for i, sid in enumerate(val_ids):
        reference = val_refs[str(int(sid))]
        mapped, normals, anchor_error = scan_row(reference, faces, candidate_faces, candidate_weights, canonical_projected)
        aligned, rotation = similarity_to_scan(validation_predictions[i], mapped)
        delta = mapped-aligned
        signed = np.sum(delta*normals, axis=1)
        tangent = delta-signed[:, None]*normals
        n_energy, t_energy = np.mean(signed**2), np.mean(np.sum(tangent**2, axis=1))
        entries.append({"split": "locked_validation", "subject": int(sid),
                        "normalRmseMm": float(np.sqrt(n_energy)), "tangentRmseMm": float(np.sqrt(t_energy)),
                        "normalSquaredFraction": float(n_energy/max(n_energy+t_energy, 1e-12)),
                        "scanAnchorErrorsMm": anchor_error.tolist()})
    rng = np.random.default_rng(20261230)
    summary = {}
    for split in ("train_oof", "locked_validation", "all"):
        rows = entries if split == "all" else [x for x in entries if x["split"] == split]
        n_energy = np.asarray([x["normalRmseMm"]**2 for x in rows]); t_energy = np.asarray([x["tangentRmseMm"]**2 for x in rows])
        fractions = n_energy/(n_energy+t_energy)
        boot = np.empty(args.bootstrap)
        for j in range(args.bootstrap):
            ix = rng.integers(0, len(rows), len(rows)); ne, te = n_energy[ix].mean(), t_energy[ix].mean()
            boot[j] = ne/(ne+te)
        summary[split] = {"subjects": len(rows), "meanNormalRmseMm": float(np.sqrt(n_energy).mean()),
                          "meanTangentRmseMm": float(np.sqrt(t_energy).mean()),
                          "pooledNormalSquaredFraction": float(n_energy.mean()/(n_energy.mean()+t_energy.mean())),
                          "pooledNormalSquaredFractionBootstrap95Ci": [float(x) for x in np.quantile(boot, [.025, .975])],
                          "meanPerSubjectNormalSquaredFraction": float(fractions.mean()),
                          "scanAnchorErrorMmMean": float(np.mean([np.mean(x["scanAnchorErrorsMm"]) for x in rows])),
                          "scanAnchorErrorMmMax": float(max(np.max(x["scanAnchorErrorsMm"]) for x in rows))}
    result = {"protocol": "Map all 468 Face Studio canonical UVs to the registered 5,023-vertex FLAME surface by triangle barycentric coordinates. Validate mapped anchor vertices against the independent four scan reference points. Align ordinary full-view Stage1 predictions to the mapped scan surface by similarity on the same four rigid upper-face anchors. Decompose mapped-surface minus Stage1 displacement against the local dense FLAME triangle normal at each mapped UV point. Train predictions are five-fold subject-held-out; validation predictions use the frozen train-only Stage1 checkpoint.",
              "uvConvention": "Face Studio canonical v is flipped (1-v) to match registered FLAME vertex UVs. All 468 canonical points lie within UV triangles.",
              "uvMappingValidation": {"canonicalVertices": 468, "candidateTriangleMultiplicityCounts": {str(k): int(sum(len(x) == k for x in candidate_faces)) for k in sorted(set(len(x) for x in candidate_faces))},
                                       "scanAnchorErrorMmMean": float(np.mean([np.mean(x["scanAnchorErrorsMm"]) for x in entries])),
                                       "scanAnchorErrorMmMax": float(max(np.max(x["scanAnchorErrorsMm"]) for x in entries))},
              "bootstrapResamples": args.bootstrap, "subjects": len(entries), "summary": summary, "rows": entries}
    OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2)); print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

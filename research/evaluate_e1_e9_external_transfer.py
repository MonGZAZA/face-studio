"""Evaluate frozen RealDenseFace-trained E3, E7, E8 checkpoints on Multiface.

Uses only the baseline 5-photo set of each Multiface identity across holdout,
expansion, fresh-v1, and fresh-v2. No Multiface labels enter training or tuning.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from build_counterfactual_8region_dataset import (
    FEATURE_NAMES,
    REGION_NAMES,
    align_2d_residual,
    build_8region_partition,
    extract_view_region_features,
    mesh_ratio,
)
from evaluate_detector_regional_blend_multiface import load_external
from train_counterfactual_e1_e9_suite import (
    CKPT_DIR,
    DATA,
    DEVICE,
    VIS_FEAT_IDX,
    CounterfactualViewFusionNet,
)
from train_counterfactual_graph_refiner import adjacency_from_triangles
from train_counterfactual_mesh_refiner import topology_guard

OUT_JSON = DATA / "counterfactual-e1-e9-multiface-transfer.json"
COHORTS = ("multiface-holdout", "multiface-expansion", "multiface-fresh-v1", "multiface-fresh-v2")


def find_capture_image(cohort_dir: Path, subject: int, view: int) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg"):
        p = cohort_dir / "captures" / str(subject) / f"{view}{ext}"
        if p.exists():
            return p
    return None


def build_external_samples(region_indices, region_normals):
    """Build baseline 5-view (X, mesh, target_ratio, meta) for all Multiface subjects."""
    samples = []
    for cohort in COHORTS:
        cdir = DATA / cohort
        if not cdir.exists():
            continue
        rows = load_external(cdir)
        for item in rows:
            sid = int(item["subject"])
            base_mesh = np.asarray(item["candidates"]["baseline"], dtype=np.float64).reshape(468, 3)
            views = [int(v) for v in item["views_by_id"]["baseline"]]
            if len(views) != 5:
                continue
            x5 = np.zeros((5, len(REGION_NAMES), len(FEATURE_NAMES)), dtype=np.float32)
            for vi, v in enumerate(views):
                pts = np.asarray(item["landmarks"][(sid, v)]["landmarks"], dtype=np.float64)[:468]
                obs_xy = np.column_stack([pts[:, 0], -pts[:, 1]])
                reproj = align_2d_residual(obs_xy, base_mesh[:, :2])
                img_path = find_capture_image(cdir, sid, v)
                img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE) if img_path else None
                x5[vi] = extract_view_region_features(pts, img_gray, reproj, region_indices, region_normals)
            samples.append({
                "cohort": cohort,
                "subject": sid,
                "identity": item.get("identity"),
                "views": views,
                "X": x5,
                "mesh": base_mesh,
                "targetRatio": float(item["targetRatio"]),
            })
    return samples


def load_checkpoint(mode: str):
    path = CKPT_DIR / f"{mode}.pt"
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    triangles = np.asarray(ckpt["triangles"], dtype=np.int64)
    adj_t = adjacency_from_triangles(triangles).to(DEVICE)
    alpha_t = torch.tensor(ckpt["region_alpha"], dtype=torch.float32, device=DEVICE)
    net = CounterfactualViewFusionNet(
        in_features=int(ckpt["in_features"]),
        adjacency=adj_t,
        region_alpha=alpha_t,
        n_regions=int(ckpt["n_regions"]),
        embed_dim=int(ckpt["embed_dim"]),
        graph_hidden=int(ckpt["graph_hidden"]),
        mode=mode,
    ).to(DEVICE)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt["feat_mean"], ckpt["feat_std"], triangles


@torch.no_grad()
def infer(net, feat_mean, feat_std, X: np.ndarray, mesh: np.ndarray, triangles: np.ndarray):
    xn = ((X[None, ...] - feat_mean) / feat_std).astype(np.float32)
    vis = X[None, :, :, VIS_FEAT_IDX].astype(np.float32)
    delta, _, _ = net(
        torch.from_numpy(xn).to(DEVICE),
        torch.from_numpy(mesh[None, ...].astype(np.float32)).to(DEVICE),
        torch.from_numpy(vis).to(DEVICE),
        None,
    )
    cand = mesh + delta[0].cpu().numpy().astype(np.float64)
    safe, scale, stats = topology_guard(mesh, cand, triangles)
    return safe, scale, int(stats["flips"])


def main():
    mesh_doc = json.loads((DATA / "realdenseface-face-studio-meshes.json").read_text(encoding="utf-8"))
    template = np.asarray(mesh_doc["templatePositionsCm"], dtype=np.float64).reshape(468, 3)
    _, region_indices, _, region_normals = build_8region_partition(template)

    samples = build_external_samples(region_indices, region_normals)
    print(f"Loaded {len(samples)} Multiface subjects across {len({s['cohort'] for s in samples})} cohorts")

    models = {m: load_checkpoint(m) for m in ("E3", "E7", "E8")}
    report = {
        "protocol": "Frozen RealDenseFace-trained E3/E7/E8 transferred to Multiface baseline 5-photo sets. References are input-exclusive triangulated landmarks (ratio-only check, not physical scans).",
        "subjects": len(samples),
        "methods": {},
        "cohorts": {},
    }

    for method in ("B0", "E3", "E7", "E8"):
        rows = []
        for s in samples:
            base = s["mesh"]
            if method == "B0":
                pred, scale, flips = base, 1.0, 0
            else:
                net, fm, fs, tri = models[method]
                pred, scale, flips = infer(net, fm, fs, s["X"], base, tri)
            pr = mesh_ratio(pred)
            tr = s["targetRatio"]
            ape = abs(pr / tr - 1.0) * 100.0
            rows.append({
                "cohort": s["cohort"],
                "subject": s["subject"],
                "identity": s["identity"],
                "predictedRatio": pr,
                "targetRatio": tr,
                "apePercent": ape,
                "guardScale": scale,
                "flips": flips,
            })
        pooled_mape = float(np.mean([r["apePercent"] for r in rows])) if rows else None
        total_flips = int(sum(r["flips"] for r in rows))
        report["methods"][method] = {
            "pooledRatioMapePercent": pooled_mape,
            "totalTopologyFlips": total_flips,
            "rows": rows,
        }
        print(f"[Multiface n={len(rows)}] {method}: pooledRatioMAPE={pooled_mape:.3f}% flips={total_flips}")

    for cohort in COHORTS:
        c_rows = [r for r in report["methods"]["B0"]["rows"] if r["cohort"] == cohort]
        if not c_rows:
            continue
        report["cohorts"][cohort] = {
            "subjects": len(c_rows),
            "mapePercent": {
                m: float(np.mean([r["apePercent"] for r in report["methods"][m]["rows"] if r["cohort"] == cohort]))
                for m in ("B0", "E3", "E7", "E8")
            },
        }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()

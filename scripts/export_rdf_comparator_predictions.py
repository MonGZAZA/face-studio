"""Train the existing Wood and UV comparators on RDF folds and export held-out meshes."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from score_rdf_locked_frozen_models import DEVICE, PAPER, ROOT, face_normals
from benchmark_external_sota import BASE_SEED, UVGeoMLPFusion, WoodProb3DMMMV
from build_cgf_geometric_cache import compute_vertex_normals
from cgf_net import local_jacobian_topology_guard

STAGE = ROOT / "data/external_bench/rdf_comparators"
NAMES = {"wood": "Wood-Prob3DMM-MV", "uv": "UV-GeoMLP-Fusion"}


def inputs(cache, prefix):
    return {key: torch.from_numpy(cache[f"{prefix}_b_{key}"]).to(DEVICE)
            for key in ("X", "X_views", "d_rays", "vis", "m_full")}


def fit_and_predict(kind, cache, folds):
    train, locked = inputs(cache, "tr"), inputs(cache, "va")
    targets = cache["tr_b_target"]
    alpha = torch.from_numpy(cache["region_alpha"]).to(DEVICE)
    faces = cache["triangles"].astype(np.int64)
    face_t = torch.from_numpy(faces).to(DEVICE)
    adj = torch.from_numpy(cache["adj_1ring"]).to(DEVICE)
    normals = torch.from_numpy(compute_vertex_normals(cache["template"].astype(float), faces).astype(np.float32)).to(DEVICE)
    baseline = {}
    for split in ("oof", "locked"):
        rows = json.loads((PAPER / f"b0_{split}_predictions.json").read_text(encoding="utf-8"))["rows"]
        baseline[split] = {int(row["subject"]): np.asarray(row["depth4Positions"], float).reshape(468, 3) for row in rows}

    def forward(model, dataset, ix):
        views, rays, vis, base = [dataset[key][ix] for key in ("X_views", "d_rays", "vis", "m_full")]
        if kind == "wood":
            return model(dataset["X"][ix], views, rays, vis, alpha)[0]
        return model(views, rays, vis, base, normals)

    def evaluate(model, dataset, indices, subjects, split):
        idx = torch.as_tensor(indices, device=DEVICE)
        base = dataset["m_full"][idx]
        with torch.no_grad():
            prediction = forward(model, dataset, idx)
            safe, _, flips = local_jacobian_topology_guard(base, prediction-base, face_t, adj, .1, 12)
        assert int(flips.sum().item()) == 0
        safe = safe.cpu().numpy()
        fallbacks = np.zeros(len(safe), dtype=bool)
        for j, sid in enumerate(subjects):
            ref = baseline[split][int(sid)]
            normal = face_normals(ref, faces)
            if not np.all(np.sum(face_normals(safe[j], faces)*normal, axis=1) > 0):
                fallbacks[j] = True
                safe[j] = ref
            assert np.all(np.sum(face_normals(safe[j], faces)*normal, axis=1) > 0)
        return safe, fallbacks

    oof_mesh = np.empty_like(targets)
    oof_fallback = np.zeros(len(targets), dtype=bool)
    fold_id = np.full(len(targets), -1, dtype=int)
    train_ids, locked_ids = cache["tr_b_subject"], cache["va_b_subject"]
    for fold, (fit, holdout) in enumerate(folds):
        torch.manual_seed(BASE_SEED + fold)
        np.random.seed(BASE_SEED + fold)
        model = (WoodProb3DMMMV(train["X"].shape[-1], n_modes=40) if kind == "wood" else UVGeoMLPFusion(468, 48)).to(DEVICE)
        if kind == "wood":
            model.fit_pca(targets[fit])
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
        train_index = torch.as_tensor(fit, device=DEVICE)
        truth = torch.from_numpy(targets[fit]).to(DEVICE)
        model.train()
        for _ in range(90):
            perm = torch.randperm(len(fit), device=DEVICE)
            for batch in perm.split(64):
                error = forward(model, train, train_index[batch])-truth[batch]
                opt.zero_grad()
                error.square().mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
        model.eval()
        oof_mesh[holdout], oof_fallback[holdout] = evaluate(model, train, holdout, train_ids[holdout], "oof")
        assert np.all(fold_id[holdout] < 0)
        fold_id[holdout] = fold
        if fold == 0:
            locked_mesh, locked_fallback = evaluate(model, locked, np.arange(len(locked_ids)), locked_ids, "locked")
        peak = torch.cuda.max_memory_allocated(DEVICE)/1024**2 if DEVICE.type=="cuda" else 0.
        assert peak < 2500
        print(f"{kind} fold {fold+1}: {len(fit)} fit, {len(holdout)} held-out, peak {peak:.1f} MiB", flush=True)
    assert np.all(fold_id >= 0)
    STAGE.mkdir(parents=True, exist_ok=True)
    dest = STAGE / f"{kind}_predictions.npz"
    with dest.with_suffix(".npz.partial").open("wb") as stream:
        np.savez_compressed(stream, oof_subject=train_ids, oof_fold=fold_id, oof_mesh_cm=oof_mesh,
                            oof_b0_fallback=oof_fallback, locked_subject=locked_ids, locked_mesh_cm=locked_mesh,
                            locked_b0_fallback=locked_fallback, peak_cuda_mib=peak)
    os.replace(dest.with_suffix(".npz.partial"), dest)
    print(dest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=NAMES)
    args = parser.parse_args()
    cache = np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False)
    audit = json.loads((PAPER / "split_integrity_audit.json").read_text(encoding="utf-8"))
    assert audit["crossSplitSourceIdentityOverlap"] == []
    groups = cache["tr_b_subject"]
    assert len(set(groups)) == len(groups) == 232 and len(set(cache["va_b_subject"])) == 11
    folds = list(GroupKFold(5).split(groups, groups=groups))
    assert all(not set(groups[fit]) & set(groups[test]) for fit, test in folds)
    if DEVICE.type=="cuda":
        # Bound this training process independently while the scan benchmark also uses CUDA.
        torch.cuda.set_per_process_memory_fraction(min(1., 2200*1024**2/torch.cuda.get_device_properties(DEVICE).total_memory))
        torch.cuda.reset_peak_memory_stats(DEVICE)
    fit_and_predict(args.model, cache, folds)


if __name__ == "__main__":
    main()

"""Reproduce v6 Full's five OOF fits and export each held-out mesh."""
import json
import os

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from export_rdf_comparator_predictions import STAGE
from score_rdf_locked_frozen_models import DEVICE, PAPER, ROOT, face_normals, tensor
import run_cgf_v6_grand_synthesis as v6


def main():
    audit = json.loads((PAPER / "split_integrity_audit.json").read_text(encoding="utf-8"))
    assert not audit["crossSplitSourceIdentityOverlap"]
    with np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False) as d:
        template, faces, lcot = d["template"], d["triangles"].astype(int), d["L_cot"]
        mask = d["region_labels"].astype(int)
        labels = [np.flatnonzero(mask == r) for r in range(len(d["region_names"]))]
        alpha_t, face_t, edge_t, adj_t = map(tensor, (d["region_alpha"], faces, d["edges"], d["adj_1ring"]))
        batch = {k: d[f"tr_b_{k}"] for k in
                 ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")}
        coalition = {k: d[f"tr_c_{k}"] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}
    subjects = batch["subject"]
    assert len(set(subjects)) == len(subjects) == 232
    base_rows = json.loads((PAPER / "b0_oof_predictions.json").read_text(encoding="utf-8"))["rows"]
    baselines = {int(r["subject"]): np.asarray(r["depth4Positions"], float).reshape(468, 3) for r in base_rows}
    assert baselines.keys() == set(subjects)
    STAGE.mkdir(parents=True, exist_ok=True)
    if DEVICE.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1., 2100*1024**2 / torch.cuda.get_device_properties(DEVICE).total_memory))
        torch.cuda.reset_peak_memory_stats(DEVICE)
    n = v6.compute_vertex_normals(template.astype(float), faces).astype(np.float32)
    nt, lt, rt = tensor(n), tensor(lcot), tensor(v6.RIGID_UPPER_FACE)
    ridge, _, _ = v6.build_fiber_bundle_masks(mask, template, faces)
    coupling = v6.compute_harmonic_coupling_Hsr(lcot, ridge)
    inv = tensor(np.linalg.inv(np.eye(468, dtype=np.float32)+1.5*lcot.astype(np.float32)))
    def stencil(vertices):
        local = tensor(v6.build_2ring_mask(vertices, faces)).reshape(-1, 1)
        return local*inv*local.T
    ala, tip = stencil([v6.LM_ALA_R, v6.LM_ALA_L]), stencil([v6.LM_TIP])
    with torch.no_grad():
        stereo = v6.compute_craniofacial_stereo_observables(
            *[tensor(batch[k]) for k in ("X_views", "d_rays", "vis")]).cpu().numpy()
    fold_ids = np.full(len(subjects), -1, dtype=int)
    prediction = np.zeros_like(batch["m_full"])
    fallback = np.zeros(len(subjects), dtype=bool)
    peaks = []
    for fi, (train, test) in enumerate(GroupKFold(5).split(subjects, groups=subjects)):
        assert not set(subjects[train]) & set(subjects[test])
        path = STAGE / f"v6_fold_{fi}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                assert np.array_equal(saved["subject"], subjects[test])
                prediction[test], fallback[test] = saved["mesh"], saved["fallback"]
                peaks.append(float(saved["peak"]))
        else:
            train_batch = {key: value[train] for key, value in batch.items()}
            test_batch = {key: value[test] for key, value in batch.items() if key not in ("target", "ref_ratio")}
            select = np.isin(coalition["subject"], subjects[train])
            contexts = {key: value[select] for key, value in coalition.items()}
            enc, fus, ref = v6.train_v51(
                False, train_batch, contexts, lcot, lt, n, nt, ridge, coupling, ala, tip,
                alpha_t, face_t, edge_t, rt, mask, [tensor(x) for x in labels], seed=v6.BASE_SEED+fi)
            gate = v6.fit_ray_gate(enc, fus, ref, train_batch, alpha_t, rt, seed=v6.BASE_SEED+fi*17)
            args = (alpha_t, face_t, adj_t, rt, ala, tip)
            raw_train, _, _, _, _, _, _, chords = v6.infer_v6_batch(enc, fus, ref, gate, train_batch, *args)
            bary = v6.BarycentricAnthropometricReadout().fit(raw_train, train_batch["ref_ratio"], template, faces)
            cal = v6.SnrAdaptiveEivCalibrator(ridge=8., eiv_strength=.85).fit(
                raw_train, train_batch["target"], chords, stereo[train], bary)
            out, _, _, flips, *_ = v6.infer_v6_batch(
                enc, fus, ref, gate, test_batch, *args, polish_cal=cal, bary=bary, polish_alpha=.50)
            assert not flips.sum()
            for j, sid in enumerate(subjects[test]):
                base = baselines[int(sid)]
                ref_n = face_normals(base, faces)
                if np.any(np.sum(face_normals(out[j], faces)*ref_n, axis=1) <= 0):
                    base_t = tensor(base[None].astype(np.float32))
                    delta = tensor((out[j]-base)[None].astype(np.float32))
                    with torch.no_grad():
                        guarded, _, _ = v6.local_jacobian_topology_guard(base_t, delta, face_t, adj_t, .10, 12)
                    out[j] = guarded[0].cpu().numpy()
                    if np.any(np.sum(face_normals(out[j], faces)*ref_n, axis=1) <= 0):
                        out[j] = base
                        fallback[test[j]] = True
                assert np.all(np.sum(face_normals(out[j], faces)*ref_n, axis=1) > 0)
            prediction[test] = out
            peak = torch.cuda.max_memory_allocated(DEVICE)/1024**2 if DEVICE.type == "cuda" else 0.
            assert peak < 2500
            peaks.append(peak)
            with path.with_suffix(".partial").open("wb") as f:
                np.savez_compressed(f, subject=subjects[test], mesh=out, fallback=fallback[test], peak=peak)
            os.replace(path.with_suffix(".partial"), path)
        fold_ids[test] = fi
        print(f"v6 Full: fold {fi+1}/5, {len(test)} held out, peak {peaks[-1]:.1f} MiB", flush=True)
    assert np.all(fold_ids >= 0)
    path = STAGE / "v6_predictions.npz"
    with path.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, oof_subject=subjects, oof_fold=fold_ids, oof_mesh_cm=prediction,
                            oof_b0_fallback=fallback, peak_cuda_mib=max(peaks))
    os.replace(path.with_suffix(".partial"), path)
    print(path, flush=True)


if __name__ == "__main__":
    main()

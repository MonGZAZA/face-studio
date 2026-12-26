"""Score frozen Full checkpoints on the 11 locked RDF scans."""
import argparse
import json
import sys

import numpy as np
import torch

from eval_m3dfb_dense_metrology import DEVICE, FLAME, REG, score_row
from resolve_ratio_secant_gap import ANCHORS, OUT, PAPER, ROOT, ape, ratio
from study_rdf_mica_ray_consensus import normals as face_normals

sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    CGFNetV8Refiner, CounterfactualUtilityEncoder, DiffAnisoCounterfactualFusionV5,
    LM_ALA_L, LM_ALA_R, LM_TIP, LtsBest3of5GateV9, OutlierMaskGateV8,
    PnCurvedAnthropometricReadout, TestTimeRayNullspaceGate,
    TestTimeRayNullspaceGateV8, build_fiber_bundle_masks, build_v8_gate_zfeat,
    compute_harmonic_coupling_Hsr, local_jacobian_topology_guard,
)
from run_cgf_v5_1_paper_lock import CGFNetV51Refiner, build_2ring_mask
from run_cgf_v6_grand_synthesis import infer_v6_batch
from run_cgf_v8_tracks3_4_nested import _stage1_bundle


def tensor(array):
    return torch.as_tensor(array, device=DEVICE)


def flat_top3_patch_ratio(mesh, faces, readout):
    """Apply v9's same patch grid and top-three rule on planar triangles."""
    anchors = []
    for triangle_ids, sign in zip(readout.tri_lists, (-1., 1., 1., -1.), strict=True):
        tri = mesh[faces[triangle_ids]]
        points = np.einsum("wk,tkc->twc", readout.uvw, tri).reshape(-1, 3)
        top = np.argsort(sign*points[:, 0])[-3:]
        anchors.append(points[top].mean(axis=0))
    return float(ratio(np.stack(anchors)))


def frozen_predictions(version, cache, inputs):
    path = ROOT / "artifacts" / f"cgf_{version}_checkpoints" / f"CGF-{version}-Full.pt"
    saved = torch.load(path, weights_only=False, map_location="cpu")
    faces = cache["triangles"].astype(np.int64)
    template = cache["template"]
    lcot = cache["L_cot"]
    laplacian = tensor(lcot)
    normals = tensor(compute_vertex_normals(template.astype(np.float64), faces).astype(np.float32))
    ridge, _, _ = build_fiber_bundle_masks(cache["region_labels"], template, faces)
    coupling = compute_harmonic_coupling_Hsr(lcot, ridge)
    alpha = tensor(cache["region_alpha"])
    adj = tensor(cache["adj_1ring"])
    face_t = tensor(faces)
    rigid = tensor(RIGID_UPPER_FACE)
    inverse = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * laplacian.float())
    def stencil(indices):
        mask = tensor(build_2ring_mask(indices, faces)).reshape(-1, 1)
        return (mask * inverse) * mask.T
    alar = stencil([LM_ALA_R, LM_ALA_L])
    tip = stencil([LM_TIP])
    enc = CounterfactualUtilityEncoder(inputs["X"].shape[-1], 8, 32).to(DEVICE)
    fus = DiffAnisoCounterfactualFusionV5(
        468, 8, L_cot=laplacian.cpu(), vertex_normals=normals.cpu(), use_coalition=True,
        use_rim=True, use_neff_gate=True, use_persp_rays=True,
    ).to(DEVICE)
    hp = saved.get("locked_hyperparams", {})
    modes = int(hp.get("k_modes", 40))
    ref_class = CGFNetV51Refiner if version == "v6" else CGFNetV8Refiner
    options = {} if version == "v6" else {"drop_p": float(hp["drop_p"]), "shrink_tau": float(hp["shrink_tau"])}
    ref = ref_class(
        torch.zeros(1404, modes), torch.ones(modes), normals.cpu(), ridge, coupling,
        torch.zeros(468, 3), torch.zeros(23), torch.ones(23), alar.cpu(), tip.cpu(),
        k_modes=modes, in_dim=8*33+468*3+23, n_heads=3, **options,
    ).to(DEVICE)
    for key, model in (("enc", enc), ("fus", fus), ("ref", ref)):
        model.load_state_dict(saved[key])
        model.eval()
    with torch.no_grad():
        if version == "v6":
            gate = TestTimeRayNullspaceGate()
            for name, value in saved["gate"].items():
                setattr(gate, name, value)
            out, stage1, _, flips, *_ = infer_v6_batch(
                enc, fus, ref, gate, inputs, alpha, face_t, adj, rigid, alar, tip, domain="rdf")
            return out, stage1, flips, None
        ray_gate = TestTimeRayNullspaceGateV8.from_dict(saved["ray_gate"])
        pn = None
        if version == "v9":
            from run_cgf_v9_track5_blind_eval import _stage1_bundle as stage1_v9
            lts_gate = LtsBest3of5GateV9.from_dict(saved["lts_gate"])
            hv, ue, stage1, pch, _, er, disp, kap, clean, views, rays, visibility, _ = stage1_v9(
                enc, fus, lts_gate, inputs, alpha, laplacian, rigid)
            spec = saved["pn_readout"]
            pn = PnCurvedAnthropometricReadout(steps=int(spec["steps"]))
            pn.tri_lists = [np.asarray(chart, dtype=np.int64) for chart in spec["triLists"]]
            pn.scale_bias = float(spec["scaleBias"])
        else:
            out_gate = OutlierMaskGateV8.from_dict(saved["outlier_gate"])
            hv, ue, stage1, _, pch, _, er, disp, kap, clean, views, rays, visibility, _ = _stage1_bundle(
                enc, fus, out_gate, inputs, alpha, laplacian, rigid)
        features = build_v8_gate_zfeat(pch, er, disp, kap, ref.p_mean, ref.p_std, clean)
        null = ray_gate.score_alpha_null(views, visibility, features, disp, kap, clean)
        shrunk, scale, *_ = ref.forward_shrunk_parts(stage1, hv, ue, pch, alpha_null=null, clean_mask=clean)
        delta = ref.b_reg + shrunk + scale.reshape(-1, 1, 1)*(stage1-stage1.mean(dim=1, keepdim=True))
        guarded, *_ = ray_gate.apply_torch(stage1, delta, views, rays, visibility, alpha, features, disp, kap, clean)
        out, _, flips = local_jacobian_topology_guard(stage1, guarded, face_t, adj, .10, 12)
        return out.cpu().numpy(), stage1.cpu().numpy(), flips.cpu().numpy(), pn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("v6", "v8", "v9"))
    args = parser.parse_args()
    cache = np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False)
    split = json.loads((PAPER / "split_integrity_audit.json").read_text(encoding="utf-8"))
    assert not split["crossSplitSourceIdentityOverlap"]
    ids = cache["va_b_subject"].astype(int)
    assert len(ids) == len(set(ids)) == 11
    inputs = {key: cache[f"va_b_{key}"] for key in ("X", "X_views", "d_rays", "vis", "m_full", "m_loo")}
    b0 = {int(row["subject"]): row for row in json.loads((PAPER / "b0_locked_predictions.json").read_text())["rows"]}
    assert set(b0) == set(ids)
    with np.load(FLAME, allow_pickle=False) as f:
        scan_faces = f["faces"].astype(int)
    scans = {}
    for sid in ids:
        row = b0[sid]
        with np.load(REG / f'{row["sourceSubject"]}.npz', allow_pickle=False) as registration:
            matches = np.flatnonzero(registration["frame_ids"].astype(str) == str(row["sourceFrame"]))
            assert len(matches) == 1
            scans[sid] = registration["vertices_world"][matches[0]].astype(float)
        assert len(scans[sid]) == 5023
    path = OUT.parent / "rdf_locked_frozen_models.json"
    versions = ["B0", "v6", "v8"]
    if (ROOT / "artifacts/cgf_v9_checkpoints/CGF-v9-Full.pt").is_file():
        versions.append("v9")
    result = {}
    if args.only:
        if args.only not in versions or not path.exists():
            parser.error("Selected checkpoint and an existing B0 results artifact are required")
        result = json.loads(path.read_text(encoding="utf-8"))["models"]
        assert {r["subject"] for r in result["B0"]["rows"]} == set(ids)
        versions = [args.only]
    for version in versions:
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
        if version == "B0":
            pred = np.stack([np.asarray(b0[sid]["depth4Positions"]).reshape(468, 3) for sid in ids])
            stage1, flips = pred, np.zeros(len(ids))
            pn = None
        else:
            pred, stage1, flips, pn = frozen_predictions(version, cache, inputs)
        assert np.sum(flips) == 0 and pred.shape == stage1.shape == (11, 468, 3)
        rows = []
        for i, sid in enumerate(ids):
            row = b0[sid]
            # Independently check cumulative orientation against the production B0 mesh.
            baseline = np.asarray(row["depth4Positions"]).reshape(468, 3)*10
            faces = cache["triangles"].astype(int)
            baseline_cm = baseline / 10
            proposed = pred[i].astype(float)
            base_normals = face_normals(baseline_cm, faces)
            def count_flips(mesh):
                return int(np.count_nonzero(np.sum(face_normals(mesh, faces)*base_normals, axis=1) <= 0))
            original_flips = count_flips(proposed)
            evaluated = proposed
            if original_flips:
                base_t = tensor(baseline_cm[None].astype(np.float32))
                delta_t = tensor((proposed-baseline_cm)[None].astype(np.float32))
                with torch.no_grad():
                    repaired, _, _ = local_jacobian_topology_guard(
                        base_t, delta_t, tensor(faces), tensor(cache["adj_1ring"]), .10, 12)
                evaluated = repaired[0].cpu().numpy().astype(float)
                if count_flips(evaluated):
                    evaluated = baseline_cm.copy()
            assert count_flips(evaluated) == 0
            metrics = score_row({**row, "depth4Positions": evaluated}, scans[sid], scan_faces,
                                faces, baseline, cache["region_labels"])
            target = cache["va_b_target"][i]
            squared = np.sum((evaluated-target)**2, axis=1)*100
            rows.append({"subject": int(sid), "triangleFlips": metrics["triangleFlips"],
                         "wholeRmseMm": float(np.sqrt(squared.mean())),
                         "noseRmseMm": float(np.sqrt(squared[cache["region_labels"] == 3].mean())),
                         "directRatioApePercent": float(ape(ratio(evaluated[ANCHORS]), cache["va_b_ref_ratio"][i])),
                         "originalCheckpointWholeRmseMm": float(10*np.sqrt(np.sum((proposed-target)**2, axis=1).mean())),
                         "originalFlipsRelativeToB0": original_flips,
                         **{key: metrics[key] for key in ("predToScanMeanMm", "symmetricMeanMm", "centralSymmetricMeanMm",
                                                          "centralMeanCurvatureAbsErrorPerMm")}})
            if pn is not None:
                _, curve_original = pn.predict_ratios(proposed[None], faces, use_bias=True)
                raw_pn, curve_safe = pn.predict_ratios(evaluated[None], faces, use_bias=True)
                reference = cache["va_b_ref_ratio"][i]
                rows[-1].update(originalCheckpointPnApePercent=float(ape(curve_original[0], reference)),
                                pnReadoutApePercent=float(ape(curve_safe[0], reference)),
                                rawPnReadoutApePercent=float(ape(raw_pn[0], reference)),
                                flatPatchApePercent=float(ape(flat_top3_patch_ratio(evaluated, faces, pn), reference)))
        peak = torch.cuda.max_memory_allocated(DEVICE)/1024**2 if DEVICE.type == "cuda" else 0.
        assert peak < 2500
        samples = np.random.default_rng(341).integers(len(rows), size=(10000, len(rows)))
        summary = {}
        for key in rows[0].keys() - {"subject", "triangleFlips"}:
            value = np.array([row[key] for row in rows])
            summary[key] = {"mean": float(value.mean()), "ci95": np.quantile(value[samples].mean(axis=1), [.025, .975]).tolist()}
        name = "B0" if version == "B0" else f"CGF-{version}-Full"
        result[name] = {"subjects": 11, "peakCudaMiB": peak, "summary": summary, "rows": rows}
        print(version, summary["wholeRmseMm"], flush=True)
    path.write_text(json.dumps({"cohort": "RDF-11 locked only", "bootstrapResamples": 10000,
                                "protocol": "Author train-only checkpoint without detached polish. Original local guard is checked against Stage1. Independently check cumulative flips against B0 and apply target-free local repair on failing rows before benchmark scoring. Original checkpoint RMSE and B0-relative flip counts are preserved as diagnostics.",
                                "models": result}, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()

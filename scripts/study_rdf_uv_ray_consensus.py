"""Evaluate a held-out UV-GeoMLP shape prior in the weakest CGF ray direction."""
import argparse
import json

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import factorized

from eval_dense_scan_surface import similarity
from eval_m3dfb_dense_metrology import DEVICE, FLAME, REG, point_triangle
from export_rdf_comparator_predictions import STAGE
from resolve_ratio_secant_gap import ANCHORS, OUT, PAPER, ROOT, ape, ratio
from study_rdf_mica_ray_consensus import mesh_laplacian, normals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("oof", "locked"))
    args = parser.parse_args()
    split = args.split
    prefix, expected = ("tr", 232) if split == "oof" else ("va", 11)
    cache = np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False)
    audit = json.loads((PAPER / "split_integrity_audit.json").read_text(encoding="utf-8"))
    assert not audit["crossSplitSourceIdentityOverlap"]
    ids = cache[f"{prefix}_b_subject"].astype(int)
    rays_by_subject = cache[f"{prefix}_b_d_rays"]
    visibility_by_subject = cache[f"{prefix}_b_vis"]
    targets = cache[f"{prefix}_b_target"]
    ratios = cache[f"{prefix}_b_ref_ratio"]
    assert len(set(ids)) == expected
    with np.load(STAGE / "uv_predictions.npz", allow_pickle=False) as file:
        assert np.array_equal(ids, file[f"{split}_subject"])
        uv = file[f"{split}_mesh_cm"].astype(float)
        if split == "oof":
            from sklearn.model_selection import GroupKFold
            for fold, (_, test) in enumerate(GroupKFold(5).split(ids, groups=ids)):
                assert np.all(file["oof_fold"][test] == fold)
    predictions = {}
    for name in ("b0", "cgf-v5-full"):
        doc = json.loads((PAPER / f"{name}_{split}_predictions.json").read_text(encoding="utf-8"))
        predictions[name] = {int(row["subject"]): row for row in doc["rows"]}
        assert predictions[name].keys() == set(ids)
    faces = cache["triangles"].astype(int)
    labels = cache["region_labels"]
    smooth = factorized((sparse.eye(468) + .25*mesh_laplacian(faces, 468)).tocsc())
    with np.load(FLAME, allow_pickle=False) as topology:
        scan_faces = topology["faces"].astype(int)
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)
    rows = []
    for index, sid in enumerate(ids):
        row = predictions["cgf-v5-full"][sid]
        b0 = predictions["b0"][sid]
        assert (row["sourceSubject"], row["sourceFrame"]) == (b0["sourceSubject"], b0["sourceFrame"])
        mesh = np.asarray(row["depth4Positions"], float).reshape(468, 3)
        baseline = np.asarray(b0["depth4Positions"], float).reshape(468, 3)
        with np.load(REG / f'{row["sourceSubject"]}.npz', allow_pickle=False) as reg:
            match = np.flatnonzero(reg["frame_ids"].astype(str)==str(row["sourceFrame"]))
            assert len(match) == 1
            scan = reg["vertices_world"][match[0]].astype(float)
        assert scan.shape == (5023, 3)
        rays = rays_by_subject[index].astype(float)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        visibility = visibility_by_subject[index].mean(axis=1).astype(float)
        visibility /= visibility.sum()
        eig, frame = np.linalg.eigh(np.eye(3)-np.einsum("v,vi,vj->ij", visibility, rays, rays))
        axis = frame[:, 0]
        gain = float(np.clip(1 - eig[0]/max(eig[1], 1e-12), 0, 1))
        proposal = gain*smooth((uv[index]-mesh)@axis)[:, None]*axis
        reference_normals = normals(baseline, faces)
        for retained in (1., .5, .25, .125, .0625, 0.):
            merged = mesh + retained*proposal
            if np.all(np.sum(normals(merged, faces)*reference_normals, axis=1) > 0):
                break
        else:
            raise AssertionError(f"CGF baseline orientation check failed for {sid}")
        assert np.max(np.abs((merged-mesh)@frame[:, 1:])) < 1e-10
        target = targets[index]
        ref_ratio = float(ratios[index])
        rotation, scale, trans = similarity(mesh[ANCHORS]*10, np.asarray(row["referencePointsWorld"], float))
        def metrics(candidate):
            sq = np.sum((candidate-target)**2, axis=1)
            aligned = scale*(candidate*10)@rotation + trans
            forward = point_triangle(aligned, scan[scan_faces], chunk=64)[0].mean()
            reverse = point_triangle(scan, aligned[faces], chunk=32)[0].mean()
            return {"wholeRmseMm": float(10*np.sqrt(sq.mean())),
                    "noseRmseMm": float(10*np.sqrt(sq[labels == 3].mean())),
                    "directRatioApePercent": float(ape(ratio(candidate[ANCHORS]), ref_ratio)),
                    "fixedAlignmentSymmetricDenseMeanMm": float((forward+reverse)/2)}
        rows.append({"subject": int(sid), "gain": gain, "topologyRetention": retained,
                     "baseline": metrics(mesh), "consensus": metrics(merged)})
        if (index+1)%16 == 0:
            print(split, f"{index+1}/{expected}", flush=True)
    peak = torch.cuda.max_memory_allocated(DEVICE)/1024**2 if DEVICE.type == "cuda" else 0
    assert peak < 2500
    draws = np.random.default_rng(2637).integers(expected, size=(10000, expected))
    summary = {}
    for key in rows[0]["baseline"]:
        before = np.array([row["baseline"][key] for row in rows])
        after = np.array([row["consensus"][key] for row in rows])
        delta = after-before
        summary[key] = {"baseline": float(before.mean()), "consensus": float(after.mean()),
                        "pairedDelta": float(delta.mean()), "ci95": np.quantile(delta[draws].mean(axis=1), [.025,.975]).tolist()}
    path = OUT.parent / f"rdf_uv_ray_consensus_{split}.json"
    path.write_text(json.dumps({"study": "CGF-v5 Full + same-view held-out UV-GeoMLP prior",
        "cohort": split, "subjects": expected, "bootstrapResamples": 10000, "topologyFlips": 0,
        "peakCudaMiB": peak, "summary": summary, "rows": rows}, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()

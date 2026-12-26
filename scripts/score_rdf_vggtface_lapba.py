"""Evaluate the repository's training-free VGGTFace-LapBA on all RDF scan rows."""
import argparse
import json

import numpy as np
import torch

from score_rdf_locked_frozen_models import DEVICE, FLAME, REG, OUT, PAPER, ROOT, ratio, ape, ANCHORS
from eval_m3dfb_dense_metrology import score_row
from cgf_net import local_jacobian_topology_guard
from benchmark_external_sota import vggtface_lap_ba_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("oof", "locked"))
    args = parser.parse_args()
    cache = np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False)
    audit = json.loads((PAPER / "split_integrity_audit.json").read_text(encoding="utf-8"))
    assert not audit["crossSplitSourceIdentityOverlap"]
    faces = cache["triangles"].astype(np.int64)
    face_t = torch.from_numpy(faces).to(DEVICE)
    laplacian = torch.from_numpy(cache["L_cot"]).to(DEVICE)
    adjacency = torch.from_numpy(cache["adj_1ring"]).to(DEVICE)
    labels = cache["region_labels"]
    with np.load(FLAME, allow_pickle=False) as scan_topology:
        scan_faces = scan_topology["faces"].astype(np.int64)
    results = {}
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)
    for split, prefix, expected in (("locked", "va", 11), ("oof", "tr", 232)):
        if args.split and args.split != split:
            continue
        ids = cache[f"{prefix}_b_subject"].astype(int)
        base = {int(r["subject"]): r for r in json.loads(
            (PAPER / f"b0_{split}_predictions.json").read_text(encoding="utf-8"))["rows"]}
        assert len(base) == expected and set(ids) == base.keys()
        inputs = {k: cache[f"{prefix}_b_{k}"] for k in ("X_views", "d_rays", "vis", "m_full")}
        targets = cache[f"{prefix}_b_target"]
        references = cache[f"{prefix}_b_ref_ratio"]
        partial = OUT.parent / f"rdf_vggtface_lapba_{split}.partial.json"
        rows = []
        if partial.exists():
            rows = json.loads(partial.read_text(encoding="utf-8"))
            assert [r["subject"] for r in rows] == [int(sid) for sid in ids[:len(rows)]]
        for start in range(len(rows), expected, 16):
            stop = min(expected, start+16)
            views, rays, visibility, base_t = [torch.from_numpy(item[start:stop]).to(DEVICE) for item in inputs.values()]
            proposed = vggtface_lap_ba_batch(views, rays, visibility, base_t, laplacian, n_iters=4)
            with torch.no_grad():
                predicted, _, flips = local_jacobian_topology_guard(base_t, proposed-base_t, face_t, adjacency, .1, 12)
            assert int(flips.sum().item()) == 0
            for j, prediction in enumerate(predicted.detach().cpu().numpy(), start=start):
                sid = int(ids[j])
                reference = base[sid]
                with np.load(REG / f'{reference["sourceSubject"]}.npz', allow_pickle=False) as registration:
                    ix = np.flatnonzero(registration["frame_ids"].astype(str) == str(reference["sourceFrame"]))
                    assert len(ix) == 1
                    scan = registration["vertices_world"][ix[0]].astype(float)
                assert len(scan) == 5023
                baseline_cm = np.asarray(reference["depth4Positions"], float).reshape(468, 3)
                # Apply the independent geometry-derived fallback only if the separate saved B0 reference disagrees.
                def faces_normals(mesh):
                    a, b, c = np.moveaxis(mesh[faces], 1, 0)
                    return np.cross(b-a, c-a)
                baseline_normals = faces_normals(baseline_cm)
                fallback = bool(np.any(np.sum(faces_normals(prediction)*baseline_normals, axis=1) <= 0))
                if fallback:
                    prediction = baseline_cm
                score_pair = {}
                for name, mesh in (("B0", baseline_cm), ("VGGTFace-LapBA", prediction)):
                    dense = score_row({**reference, "depth4Positions": mesh}, scan, scan_faces,
                                      faces, baseline_cm*10, labels)
                    sq = np.sum((mesh-targets[j])**2, axis=1)
                    score_pair[name] = {
                        "wholeRmseMm": float(10*np.sqrt(sq.mean())),
                        "noseRmseMm": float(10*np.sqrt(sq[labels == 3].mean())),
                        "directRatioApePercent": float(ape(ratio(mesh[ANCHORS]), references[j])),
                        **{key: dense[key] for key in ("predToScanMeanMm", "symmetricMeanMm",
                            "centralSymmetricMeanMm", "centralMeanCurvatureAbsErrorPerMm", "triangleFlips")},
                    }
                rows.append({"subject": sid, "b0Fallback": fallback, **score_pair})
            peak = torch.cuda.max_memory_allocated(DEVICE)/1024**2 if DEVICE.type == "cuda" else 0
            assert peak < 2500
            tmp = partial.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
            tmp.replace(partial)
            print(split, f"{stop}/{expected}", f"peak {peak:.1f} MiB", flush=True)
        sample = np.random.default_rng(343).integers(expected, size=(10000, expected))
        summary = {}
        for key in rows[0]["B0"].keys() - {"triangleFlips"}:
            baseline = np.array([row["B0"][key] for row in rows])
            model = np.array([row["VGGTFace-LapBA"][key] for row in rows])
            delta = model-baseline
            summary[key] = {"B0": float(baseline.mean()), "model": float(model.mean()),
                            "pairedDelta": float(delta.mean()), "ci95": np.quantile(delta[sample].mean(axis=1), [.025,.975]).tolist()}
        results[split] = {"subjects": expected, "b0Fallbacks": sum(r["b0Fallback"] for r in rows),
                          "summary": summary, "rows": rows}
        destination = OUT.parent / f"rdf_vggtface_lapba_{split}.json"
        destination.write_text(json.dumps({"study": "Training-free VGGTFace-LapBA versus exact B0",
            "bootstrapResamples": 10000, "peakCudaMiB": peak, "cohort": split, **results[split]},
            indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()

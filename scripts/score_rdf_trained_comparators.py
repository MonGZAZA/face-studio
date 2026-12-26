"""Score held-out Wood and UV comparator predictions against the registered RDF scans."""
import argparse
import json

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from eval_m3dfb_dense_metrology import DEVICE, FLAME, REG, score_row
from export_rdf_comparator_predictions import STAGE, NAMES
from resolve_ratio_secant_gap import ANCHORS, OUT, PAPER, ROOT, ape, ratio
from score_rdf_locked_frozen_models import face_normals, tensor
from cgf_net import local_jacobian_topology_guard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*NAMES, "v6", "v8"))
    parser.add_argument("split", choices=("oof", "locked"))
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()
    split = args.split
    name = {**NAMES, "v6": "CGF-v6-Full", "v8": "CGF-v8-Full"}[args.model]
    if args.model in ("v6", "v8") and split != "oof":
        parser.error("Use score_rdf_locked_frozen_models.py for v6 or v8 locked checkpoints")
    prefix, count = ("tr", 232) if split == "oof" else ("va", 11)
    cache = np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False)
    split_audit = json.loads((PAPER / "split_integrity_audit.json").read_text(encoding="utf-8"))
    assert not split_audit["crossSplitSourceIdentityOverlap"]
    ids = cache[f"{prefix}_b_subject"].astype(int)
    targets = cache[f"{prefix}_b_target"]
    refs = cache[f"{prefix}_b_ref_ratio"]
    faces = cache["triangles"].astype(int)
    labels = cache["region_labels"]
    filename = f"v8_repeat_{args.repeat}_predictions.npz" if args.model == "v8" else f"{args.model}_predictions.npz"
    with np.load(STAGE / filename, allow_pickle=False) as export:
        assert np.array_equal(ids, export[f"{split}_subject"])
        predictions = export[f"{split}_mesh_cm"].astype(float)
        fallback = (np.zeros(count, dtype=bool) if args.model == "v8" else export[f"{split}_b0_fallback"])
        train_peak = float(export["peak_cuda_mib"])
        if split == "oof":
            expected_folds = np.full(count, -1)
            if args.model == "v8":
                from run_cgf_v8_tracks3_4_nested import V8_CV_SEEDS, make_v8_stratified_group_folds
                for repeat, _, k, train, holdout in make_v8_stratified_group_folds(ids, refs, n_splits=5, seeds=V8_CV_SEEDS):
                    if repeat == args.repeat:
                        assert not set(ids[train]) & set(ids[holdout])
                        expected_folds[holdout] = k
            else:
                for k, (_, holdout) in enumerate(GroupKFold(5).split(ids, groups=ids)):
                    expected_folds[holdout] = k
            assert np.array_equal(expected_folds, export["oof_fold"])
    assert len(set(ids)) == count and predictions.shape == (count, 468, 3) and train_peak < 2500
    with np.load(FLAME, allow_pickle=False) as data:
        scan_faces = data["faces"].astype(int)
    base = {int(row["subject"]): row for row in json.loads(
        (PAPER / f"b0_{split}_predictions.json").read_text(encoding="utf-8"))["rows"]}
    assert base.keys() == set(ids)
    existing_path = OUT.parent / f"rdf_vggtface_lapba_{split}.json"
    baseline_scores = {}
    if existing_path.exists():
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        baseline_scores = {row["subject"]: row["B0"] for row in existing["rows"]}
        assert baseline_scores.keys() == set(ids)
    else:
        lapba_checkpoint = existing_path.with_suffix(".partial.json")
        if lapba_checkpoint.exists():
            cached_rows = json.loads(lapba_checkpoint.read_text(encoding="utf-8"))
            assert [row["subject"] for row in cached_rows] == ids[:len(cached_rows)].tolist()
            baseline_scores = {row["subject"]: row["B0"] for row in cached_rows}
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)
    suffix = f"{split}_repeat_{args.repeat}" if args.model == "v8" else split
    path = OUT.parent / f"rdf_{args.model}_{suffix}.json"
    partial = path.with_suffix(".partial.json")
    rows = json.loads(partial.read_text(encoding="utf-8")) if partial.exists() else []
    assert [row["subject"] for row in rows] == [int(sid) for sid in ids[:len(rows)]]
    for row in rows:
        fallback[np.flatnonzero(ids == row["subject"])[0]] = row["b0Fallback"]
    face_t, adj_t = tensor(faces), tensor(cache["adj_1ring"])
    for i in range(len(rows), count):
        sid = ids[i]
        reference = base[sid]
        raw_base = np.asarray(reference["depth4Positions"], float).reshape(468, 3)
        with np.load(REG / f'{reference["sourceSubject"]}.npz', allow_pickle=False) as registration:
            frame = np.flatnonzero(registration["frame_ids"].astype(str) == str(reference["sourceFrame"]))
            assert len(frame) == 1
            scan = registration["vertices_world"][frame[0]].astype(float)
        assert scan.shape == (5023, 3)
        def score(mesh):
            metrics = score_row({**reference, "depth4Positions": mesh}, scan, scan_faces, faces, raw_base*10, labels)
            sq = np.sum((mesh-targets[i])**2, axis=1)
            return {"wholeRmseMm": float(10*np.sqrt(sq.mean())),
                    "noseRmseMm": float(10*np.sqrt(sq[labels == 3].mean())),
                    "directRatioApePercent": float(ape(ratio(mesh[ANCHORS]), refs[i])),
                    **{key: metrics[key] for key in ("predToScanMeanMm", "symmetricMeanMm", "centralSymmetricMeanMm",
                                                    "centralMeanCurvatureAbsErrorPerMm", "triangleFlips")}}
        candidate = predictions[i]
        b0_normal = face_normals(raw_base, faces)
        cumulative_flips = int(np.count_nonzero(np.sum(face_normals(candidate, faces)*b0_normal, axis=1)<=0))
        if cumulative_flips:
            assert args.model == "v8"
            base_t = tensor(raw_base[None].astype(np.float32))
            delta_t = tensor((candidate-raw_base)[None].astype(np.float32))
            with torch.no_grad():
                repaired, _, _ = local_jacobian_topology_guard(base_t, delta_t, face_t, adj_t, .10, 12)
            candidate = repaired[0].cpu().numpy()
            if np.any(np.sum(face_normals(candidate, faces)*b0_normal, axis=1)<=0):
                candidate = raw_base
                fallback[i] = True
        current = score(candidate)
        baseline = baseline_scores[sid] if sid in baseline_scores else score(raw_base)
        assert current["triangleFlips"] == baseline["triangleFlips"] == 0
        rows.append({"subject": int(sid), "b0Fallback": bool(fallback[i]),
                     "cumulativeFlipsBeforeScoringGuard": cumulative_flips, "B0": baseline, name: current})
        if (i+1) % 8 == 0 or i+1 == count:
            temp = partial.with_suffix(".tmp")
            temp.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
            temp.replace(partial)
        if (i+1) % 16 == 0:
            print(name, split, f"{i+1}/{count}", flush=True)
    test_peak = torch.cuda.max_memory_allocated(DEVICE)/1024**2 if DEVICE.type == "cuda" else 0
    assert test_peak < 2500
    draws = np.random.default_rng(343).integers(count, size=(10000, count))
    summary = {}
    for key in rows[0]["B0"].keys() - {"triangleFlips"}:
        base_values = np.array([row["B0"][key] for row in rows])
        pred_values = np.array([row[name][key] for row in rows])
        delta = pred_values-base_values
        summary[key] = {"B0": float(base_values.mean()), "model": float(pred_values.mean()),
                        "pairedDelta": float(delta.mean()), "ci95": np.quantile(delta[draws].mean(axis=1), [.025,.975]).tolist()}
    training = ("Author repeated nested OOF training with train-fold RGB polish. Cumulative B0 topology guard before scoring."
                if args.model == "v8" else "Author v6 Full GroupKFold training and fold-local polish."
                if args.model == "v6" else
                "Author 90-epoch settings, five strict RDF subject folds. Locked uses frozen fold 0, as in the original comparator.")
    path.write_text(json.dumps({"study": name, "cohort": split, "subjects": count,
        "trainingProtocol": training,
        "bootstrapResamples": 10000, "b0Fallbacks": int(fallback.sum()), "peakTrainingCudaMiB": train_peak,
        "peakScoringCudaMiB": test_peak, "summary": summary, "rows": rows}, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()

"""Run Agent 1's v8 repeated CV unchanged and capture its repeated held-out meshes."""
import inspect
import json
import os

import numpy as np
import torch

from export_rdf_comparator_predictions import STAGE
from score_rdf_locked_frozen_models import DEVICE, PAPER
import run_cgf_v8_tracks3_4_nested as study


def capture_fold_rows(scope, output):
    subjects = np.asarray(scope["tr_b"]["subject"], dtype=int)
    assert len(subjects) == len(set(subjects)) == 232
    committed = np.asarray(scope["oof_f"])
    repeat = int(scope["rep_idx"])
    fold_ids = np.full(len(subjects), -1, dtype=int)
    for fold, (train, holdout) in enumerate(scope["folds"]):
        assert not set(subjects[train]) & set(subjects[holdout])
        assert np.all(fold_ids[holdout] == -1)
        fold_ids[holdout] = fold
    assert np.all(fold_ids >= 0) and set(fold_ids) == set(range(5))
    assert committed.shape == (232, 468, 3) and np.isfinite(committed).all()
    assert np.max(np.abs(committed), axis=(1, 2)).min() > 0
    peak = torch.cuda.max_memory_allocated(DEVICE)/1024**2 if DEVICE.type == "cuda" else 0.
    assert peak < 2500
    path = output / f"v8_repeat_{repeat}_predictions.npz"
    with path.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, oof_subject=subjects, oof_fold=fold_ids, oof_mesh_cm=committed,
                            author_flips=scope["oof_fl"], peak_cuda_mib=peak)
    os.replace(path.with_suffix(".partial"), path)
    print(f"Captured v8 repeat {repeat+1}: {len(subjects)} held-out meshes, peak {peak:.1f} MiB", flush=True)
    return repeat


def main():
    audit = json.loads((PAPER / "split_integrity_audit.json").read_text(encoding="utf-8"))
    assert not audit["crossSplitSourceIdentityOverlap"]
    STAGE.mkdir(parents=True, exist_ok=True)
    # Redirect the existing research script's products. Its data inputs and
    # training, calibration and inference remain identical to the author code.
    study.OUT_DIR = STAGE
    study.OUT_JSON = STAGE / "v8_reproduced_nested_metrics.json"
    if DEVICE.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1., 2200*1024**2/torch.cuda.get_device_properties(DEVICE).total_memory))
        torch.cuda.reset_peak_memory_stats(DEVICE)
    evaluate = study.evaluate
    captured = set()

    def evaluate_and_capture(meshes, *args, **kwargs):
        result = evaluate(meshes, *args, **kwargs)
        frame = inspect.currentframe().f_back
        if frame.f_code is study.main.__code__:
            scope = frame.f_locals
            # Only the final outer CV evaluation passes the actual oof_f array.
            if meshes is scope.get("oof_f") and "rep_idx" in scope:
                captured.add(capture_fold_rows(scope, STAGE))
        return result

    study.evaluate = evaluate_and_capture
    try:
        study.main()
    finally:
        study.evaluate = evaluate
    if captured != set(range(len(study.V8_CV_SEEDS))):
        raise RuntimeError(f"Original script did not emit all repeated OOF mesh arrays: {captured}")


if __name__ == "__main__":
    main()

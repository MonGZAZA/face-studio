"""Select symmetric weights for five SHeaP views using training scans only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from eval_sheap_multiview_scan import similarity_aligned_errors
from fit_sheap_shape_calibration import fit_predict
from run_mica_multiface import MICA_CHECKPOINT_SHA256, file_hash


def main() -> None:
    data = Path("research-data")
    shape = json.loads((data / "sheap-realdenseface-shape-codes.json").read_text(encoding="utf-8"))
    train = shape["splits"]["train"]
    validation = shape["splits"]["validation"]
    x_views = {split: np.asarray([r["per_view_shape_codes"] for r in shape["splits"][split]], dtype=np.float64)
               for split in ("train", "validation")}
    y = np.asarray([r["aligned_scan_shape_code"] for r in train], dtype=np.float64)
    train_means = x_views["train"].mean(axis=1)
    val_means = x_views["validation"].mean(axis=1)

    mica_path = data / "dense-weights" / "mica.tar"
    if file_hash(mica_path) != MICA_CHECKPOINT_SHA256:
        raise ValueError("Unexpected MICA FLAME decoder checkpoint")
    allowed = [(np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray,
               np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType,
               np.dtypes.Int64DType, np.dtypes.Int32DType]
    with torch.serialization.safe_globals(allowed):
        flame = torch.load(mica_path, map_location="cpu", weights_only=True)["flameModel"]
    center = flame["generator.v_template"].float().numpy() * 1000
    basis = flame["generator.shapedirs"][:, :, :300].float().numpy() * 1000

    def load_truth(rows, split):
        refs = json.loads((data / f"realdenseface-av256-{split}" / "reference-ratios.json").read_text(
            encoding="utf-8"))["subjects"]
        result = []
        for row in rows:
            meta = refs[row["subject"]]
            with np.load(data / "RealDenseFace-Ava256" / "registrations" /
                         f"{meta['source_subject']}.npz") as reg:
                ids = np.asarray(reg["frame_ids"]).astype(str)
                index = np.flatnonzero(ids == str(meta["source_frame"]))
                if len(index) != 1:
                    raise ValueError(f"Expected unique scan frame for {meta['source_subject']}")
                result.append(np.asarray(reg["vertices_world"][int(index[0])], dtype=np.float64))
        return result

    train_truth, val_truth = load_truth(train, "train"), load_truth(validation, "validation")
    candidates = []
    for frontal in np.linspace(0., 1., 11):
        for side_fraction in np.linspace(0., 1., 5):
            other = (1 - frontal) / 2
            side = other * side_fraction
            middle = other * (1 - side_fraction)
            weights = np.asarray([side, middle, frontal, middle, side], dtype=np.float64)
            candidates.append(weights / weights.sum())
    candidates = list({tuple(np.round(w, 6)): w for w in candidates}.values())
    fold_ids = sorted({int(r["subject"]) % 5 for r in train})
    records = []
    baseline_w = np.full(5, .2)
    for candidate_id, weights in enumerate(candidates):
        x = np.einsum("nvc,v->nc", x_views["train"], weights)
        oof_errors = []
        for fold in fold_ids:
            fit_idx = np.asarray([i for i, r in enumerate(train) if int(r["subject"]) % 5 != fold])
            test_idx = np.asarray([i for i, r in enumerate(train) if int(r["subject"]) % 5 == fold])
            pred = fit_predict(x[fit_idx], y[fit_idx], x[test_idx], 1000.)
            for index, code in zip(test_idx, pred, strict=True):
                mesh = center + np.einsum("vcs,s->vc", basis, code)
                oof_errors.append(float(similarity_aligned_errors(mesh, train_truth[index]).mean()))
        val_x = np.einsum("nvc,v->nc", x_views["validation"], weights)
        val_codes = fit_predict(x, y, val_x, 1000.)
        val_errors = [float(similarity_aligned_errors(center + np.einsum("vcs,s->vc", basis, code),
                                                       target).mean())
                      for code, target in zip(val_codes, val_truth, strict=True)]
        records.append({"weights_view0_to_4": weights.tolist(), "train_oof_mean_mm": float(np.mean(oof_errors)),
                        "validation_mean_mm": float(np.mean(val_errors)), "validation_subject_errors_mm": val_errors})
        print(f"candidate {candidate_id + 1}/{len(candidates)} w={np.round(weights, 3)} "
              f"oof={np.mean(oof_errors):.4f} val={np.mean(val_errors):.4f}", flush=True)
    selected = min(records, key=lambda r: r["train_oof_mean_mm"])
    equal = min(records, key=lambda r: np.linalg.norm(np.asarray(r["weights_view0_to_4"]) - baseline_w))
    val_delta = np.asarray(selected["validation_subject_errors_mm"]) - np.asarray(equal["validation_subject_errors_mm"])
    rng = np.random.default_rng(20280101)
    draw = val_delta[rng.integers(0, len(val_delta), size=(20000, len(val_delta)))].mean(axis=1)
    report = {"protocol": "symmetric five-view weights; nonnegative weights sum to one; 5-fold subject-held-out training surface error selects weights; ridge alpha fixed at training-selected 1000",
              "training_subjects": len(train), "validation_subjects": len(validation),
              "candidate_count": len(candidates), "selected_weights": selected["weights_view0_to_4"],
              "equal_weight_baseline": equal["weights_view0_to_4"],
              "selected_training_oof_mean_mm": selected["train_oof_mean_mm"],
              "equal_weight_training_oof_mean_mm": equal["train_oof_mean_mm"],
              "selected_validation_mean_mm": selected["validation_mean_mm"],
              "equal_weight_validation_mean_mm": equal["validation_mean_mm"],
              "validation_selected_minus_equal_delta_mm": float(val_delta.mean()),
              "validation_subject_bootstrap_95_ci_mm": [float(np.quantile(draw, .025)),
                                                         float(np.quantile(draw, .975))],
              "validation_subjects_improved": int((val_delta < 0).sum()),
              "all_candidates": records}
    output = data / "sheap-view-weighting.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "all_candidates"}, indent=2))


if __name__ == "__main__":
    main()

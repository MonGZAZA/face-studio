"""Render SVG figures and the consolidated Face Studio study report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "paper_studies"


def tip_projection_mm(mesh: np.ndarray) -> float:
    eye = mesh[[33, 133, 362, 263]]
    center = eye.mean(axis=0)
    _, _, vt = np.linalg.svd(eye-center)
    normal = vt[-1]
    if np.dot(normal, mesh[4]-center) < 0:
        normal = -normal
    return float(abs(np.dot(mesh[4]-center, normal))*10)


def calibration_pair(prediction: np.ndarray, target: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    tip = tip_projection_mm(prediction)
    target_tip = tip_projection_mm(target)
    alar = float(np.linalg.norm(prediction[129]-prediction[358])*10)
    target_alar = float(np.linalg.norm(target[129]-target[358])*10)
    return (target_tip, tip), (target_alar, alar)


def slope_summary(x: np.ndarray, y: np.ndarray, seed: int) -> dict:
    centered = x-x.mean()
    slope = float(np.sum(centered*(y-y.mean()))/max(np.sum(centered**2), 1e-12))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(x), size=(10_000, len(x)))
    xb, yb = x[indices], y[indices]
    xc, yc = xb-xb.mean(axis=1, keepdims=True), yb-yb.mean(axis=1, keepdims=True)
    slopes = np.sum(xc*yc, axis=1)/np.maximum(np.sum(xc*xc, axis=1), 1e-12)
    return {"slope": slope, "subjectBootstrap95Ci": [float(v) for v in np.quantile(slopes, [.025, .975])]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    v3 = json.loads((ROOT / "research-data/cgf-v3-results.json").read_text(encoding="utf-8"))
    v5 = json.loads((ROOT / "artifacts/cgf_v5_summary.json").read_text(encoding="utf-8"))
    v51 = json.loads((ROOT / "artifacts/cgf_v5_1_summary.json").read_text(encoding="utf-8"))
    ext = json.loads((ROOT / "research-data/cgf-v3-external-results.json").read_text(encoding="utf-8"))
    shapley = json.loads((OUT / "shapley_attribution.json").read_text(encoding="utf-8"))
    oof_shapley = json.loads((OUT / "oof_fuseshape_shapley.json").read_text(encoding="utf-8")) if (OUT / "oof_fuseshape_shapley.json").exists() else None
    b0_exact_shapley = json.loads((OUT / "b0_exact_fuseshape_shapley.json").read_text(encoding="utf-8")) if (OUT / "b0_exact_fuseshape_shapley.json").exists() else None
    v5_exact_shapley = json.loads((OUT / "cgf_v5_stage1_exact_fuseshape_shapley.json").read_text(encoding="utf-8")) if (OUT / "cgf_v5_stage1_exact_fuseshape_shapley.json").exists() else None
    saved_v5_locked_shapley = json.loads((OUT / "cgf_v5_saved_stage1_exact_locked_shapley.json").read_text(encoding="utf-8")) if (OUT / "cgf_v5_saved_stage1_exact_locked_shapley.json").exists() else None
    mica_transfer = json.loads((OUT / "mica_v5_utility_transfer.json").read_text(encoding="utf-8")) if (OUT / "mica_v5_utility_transfer.json").exists() else None
    dense = json.loads((OUT / "dense_scan_surface.json").read_text(encoding="utf-8"))
    nbv_reconstruction = json.loads((OUT / "active_nbv_reconstruction.json").read_text(encoding="utf-8")) if (OUT / "active_nbv_reconstruction.json").exists() else None
    candidate_doc = json.loads((OUT / "realdenseface_candidate_landmarks.json").read_text(encoding="utf-8"))
    candidate_count = sum(len(row["views"]) for row in candidate_doc["rows"])
    detected_count = sum(bool(view["faces"]) for row in candidate_doc["rows"] for view in row["views"])
    subject_detection_counts = [sum(bool(view["faces"]) for view in row["views"]) for row in candidate_doc["rows"]]
    split_audit = json.loads((OUT / "split_integrity_audit.json").read_text(encoding="utf-8")) if (OUT / "split_integrity_audit.json").exists() else None
    neural_nbv = json.loads((OUT / "active_nbv_neural_fusion.json").read_text(encoding="utf-8")) if (OUT / "active_nbv_neural_fusion.json").exists() else None
    exact_nbv = json.loads((OUT / "active_nbv_v5_exact_replay.json").read_text(encoding="utf-8")) if (OUT / "active_nbv_v5_exact_replay.json").exists() else None
    matrix_bound = json.loads((OUT / "nbv_matrix_perturbation.json").read_text(encoding="utf-8")) if (OUT / "nbv_matrix_perturbation.json").exists() else None
    stage1_decomp = json.loads((OUT / "stage1_scan_normal_tangent.json").read_text(encoding="utf-8")) if (OUT / "stage1_scan_normal_tangent.json").exists() else None
    tangent_sliding = json.loads((OUT / "tangent_template_sliding_association.json").read_text(encoding="utf-8")) if (OUT / "tangent_template_sliding_association.json").exists() else None
    chordal_baryref = json.loads((OUT / "b0_chordal_baryref_analysis.json").read_text(encoding="utf-8")) if (OUT / "b0_chordal_baryref_analysis.json").exists() else None
    corruption = json.loads((OUT / "corruption_curve.json").read_text(encoding="utf-8")) if (OUT / "corruption_curve.json").exists() else None
    ratio_gap_oof = json.loads((OUT / "ratio_gap_oof_same_prediction.json").read_text(encoding="utf-8")) if (OUT / "ratio_gap_oof_same_prediction.json").exists() else None
    v51_ratio_gap = json.loads((OUT / "v51_full_ratio_gap_oof_locked.json").read_text(encoding="utf-8")) if (OUT / "v51_full_ratio_gap_oof_locked.json").exists() else None
    v5_scan = json.loads((OUT / "v5_locked_dense_scan_comparison.json").read_text(encoding="utf-8")) if (OUT / "v5_locked_dense_scan_comparison.json").exists() else None
    oof_surface_files = {
        "B0": "b0_oof_dense_scan_surface.json",
        "CGF-v3 Full": "cgf-v3-full_oof_dense_scan_surface.json",
        "CGF-v5 Stage 1": "cgf-v5-stage1_oof_dense_scan_surface.json",
        "CGF-v5 E3-Control": "cgf-v5-e3-control_oof_dense_scan_surface.json",
        "CGF-v5 Full": "cgf-v5-full_oof_dense_scan_surface.json",
        "CGF-v5.1 Stage 1": "cgf-v5.1-stage1_oof_dense_scan_surface.json",
        "CGF-v5.1 E3-Control": "cgf-v5.1-e3-control_oof_dense_scan_surface.json",
        "CGF-v5.1 Full": "cgf-v5.1-full_oof_dense_scan_surface.json",
    }
    oof_surface_rows = []
    for display_name, filename in oof_surface_files.items():
        path = OUT / filename
        if path.exists():
            surface = json.loads(path.read_text(encoding="utf-8"))
            pre, post = surface["subjectBootstrap95CiMm"], surface["upperFaceIcpSubjectBootstrap95CiMm"]
            oof_surface_rows.append(
                f"| {display_name} | {surface['subjectMeanPointToSurfaceMm']:.3f} [{pre[0]:.3f}, {pre[1]:.3f}] | "
                f"{surface['upperFaceIcpSubjectMeanPointToSurfaceMm']:.3f} [{post[0]:.3f}, {post[1]:.3f}] |"
            )
    oof_surface_table = (
        "| Method | Pre-ICP mean mm [95% subject CI] | Post-ICP mean mm [95% subject CI] |\n"
        "|---|---:|---:|\n" + "\n".join(oof_surface_rows)
    )
    v5_oof_paired = json.loads((OUT / "v5_oof_dense_scan_paired_comparisons.json").read_text(encoding="utf-8")) if (OUT / "v5_oof_dense_scan_paired_comparisons.json").exists() else None
    v3_oof_paired = json.loads((OUT / "v3_oof_dense_scan_paired_comparison.json").read_text(encoding="utf-8")) if (OUT / "v3_oof_dense_scan_paired_comparison.json").exists() else None
    v5_oof_paired_rows = []
    if v3_oof_paired:
        pre, post = v3_oof_paired["metrics"]["preIcp"], v3_oof_paired["metrics"]["postIcp"]
        v5_oof_paired_rows.append(f"| CGF-v3-Full minus B0 | {pre['meanDeltaMm']:.3f} [{pre['ci95Mm'][0]:.3f}, {pre['ci95Mm'][1]:.3f}] | {post['meanDeltaMm']:.3f} [{post['ci95Mm'][0]:.3f}, {post['ci95Mm'][1]:.3f}] |")
    if v5_oof_paired:
        for name in ("CGF-v5-Full_minus_B0", "CGF-v5-Full_minus_CGF-v5-E3-Control"):
            contrast = v5_oof_paired["contrasts"].get(name)
            if not contrast:
                continue
            pre, post = contrast["preIcp"], contrast["postIcp"]
            v5_oof_paired_rows.append(
                f"| {name.replace('_minus_', ' minus ')} | {pre['meanDeltaMm']:.3f} [{pre['ci95Mm'][0]:.3f}, {pre['ci95Mm'][1]:.3f}] | "
                f"{post['meanDeltaMm']:.3f} [{post['ci95Mm'][0]:.3f}, {post['ci95Mm'][1]:.3f}] |"
            )
    v5_oof_paired_table = (
        "| Paired contrast, candidate minus comparator | Pre-ICP delta mm [95% CI] | Post-ICP delta mm [95% CI] |\n"
        "|---|---:|---:|\n" + "\n".join(v5_oof_paired_rows)
    )

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    methods = ["B0", "CGF-v3-Stage1", "CGF-v3-E3-Control", "CGF-v3-Full"]
    rows = [v3["fiveFoldCV_n232"][m] for m in methods]
    ax.scatter([r["tipProjSlope"] for r in rows], [r["alarSlope"] for r in rows], s=72)
    for name, row in zip(methods, rows, strict=True):
        ax.annotate(name, (row["tipProjSlope"], row["alarSlope"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.axhline(1, color="#888", linewidth=.8, linestyle="--"); ax.axvline(1, color="#888", linewidth=.8, linestyle="--")
    ax.set(xlabel="Nasal tip projection slope", ylabel="Alar width slope", title="CGF-Net v3 calibration on RealDenseFace OOF")
    ax.grid(alpha=.2); fig.savefig(OUT / "calibration_slopes.svg", format="svg"); plt.close(fig)

    v5_methods = ("CGF-v5-Stage1", "CGF-v5-E3-Control", "CGF-v5-Full")
    v5_rows_cal = [v5["fiveFoldCV_n232"][name] for name in v5_methods]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for axis, key, label in ((axes[0], "tipProjSlope", "Nasal tip projection slope"), (axes[1], "alarSlope", "Alar width slope")):
        axis.bar(v5_methods, [row[key] for row in v5_rows_cal], color=("#6286a5", "#9a789d", "#bd7045"))
        axis.axhline(1, color="#777", linewidth=.9, linestyle="--")
        axis.set_title(label); axis.tick_params(axis="x", rotation=22); axis.grid(axis="y", alpha=.2)
    fig.suptitle("CGF-Net v5 aggregate OOF calibration slopes, n=232")
    fig.savefig(OUT / "v5_calibration_slopes.svg", format="svg"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    cardinality_labels = ["1", "2", "3", "4", "5", "Stereo-valid\n3–5"]
    exact_cardinality = (("B0 exact fuseShape", b0_exact_shapley["train_oof"], "#3478a5", "rankAgreementVsExactFullShapley"),
                        ("v5 Stage1 exact fuseShape", v5_exact_shapley["train_oof"], "#bd7045", "rankAgreementVsFullShapley"))
    for model_name, model, color, rank_key in exact_cardinality:
        ranks = model["cardinalityMarginals"]
        rank_values = [ranks[str(k)][rank_key]["spearman"] for k in range(1, 6)]
        intervals = [ranks[str(k)]["subjectBootstrap95Ci"]["spearman"] for k in range(1, 6)]
        if model_name.startswith("B0"):
            rank_values.append(model["stereoValidTruncatedVsFull"]["spearman"])
            intervals.append(model["stereoValidTruncatedVsFullPairedSubjectBootstrap95Ci"]["spearman"])
        else:
            rank_values.append(model["stereoValidTruncatedVsFull"]["spearman"])
            intervals.append(model["stereoValidTruncatedVsFullPairedSubjectBootstrap95Ci"]["spearman"])
        lower = [value-ci[0] for value, ci in zip(rank_values, intervals, strict=True)]
        upper = [ci[1]-value for value, ci in zip(rank_values, intervals, strict=True)]
        offset = -.09 if model_name.startswith("B0") else .09
        ax.errorbar(np.arange(6)+offset, rank_values, yerr=[lower, upper], marker="o", capsize=3,
                    label=model_name, color=color)
    ax.axhline(0, color="#777", linewidth=.8); ax.set_xticks(np.arange(6), cardinality_labels)
    ax.set_ylabel("Spearman correlation with full exact Shapley")
    ax.set_title("Exact fuseShape OOF cardinality-stratified Shapley agreement, n=232")
    ax.grid(axis="y", alpha=.2); ax.legend(fontsize=8)
    fig.savefig(OUT / "shapley_cardinality.svg", format="svg"); plt.close(fig)

    train_cache = np.load(ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    target_by_subject = {int(s): train_cache["tr_b_target"][i] for i, s in enumerate(train_cache["tr_b_subject"])}
    subject_predictions = oof_shapley["models"]["CGF-v3"]["subjectResults"]
    tip_pairs, alar_pairs = [], []
    for item in subject_predictions:
        target = target_by_subject[int(item["subject"])]
        prediction = np.asarray(item["fullStage1Prediction"], dtype=float)
        tip_pair, alar_pair = calibration_pair(prediction, target)
        tip_pairs.append(tip_pair); alar_pairs.append(alar_pair)
    tip_pairs, alar_pairs = np.asarray(tip_pairs), np.asarray(alar_pairs)
    tip_slope = slope_summary(tip_pairs[:, 0], tip_pairs[:, 1], 20261230)
    alar_slope = slope_summary(alar_pairs[:, 0], alar_pairs[:, 1], 20261231)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for axis, pair, metric, color, slope in ((axes[0], tip_pairs, "Nasal tip projection (mm)", "#3478a5", tip_slope),
                                              (axes[1], alar_pairs, "Alar width (mm)", "#bd7045", alar_slope)):
        x, y = pair[:, 0], pair[:, 1]
        axis.scatter(x, y, s=16, alpha=.38, color=color, edgecolors="none")
        lo, hi = min(float(x.min()), float(y.min())), max(float(x.max()), float(y.max()))
        axis.plot([lo, hi], [lo, hi], color="#777", linewidth=1, linestyle="--", label="Identity")
        axis.plot([lo, hi], np.polyval(np.polyfit(x, y, 1), [lo, hi]), color=color, linewidth=1.8, label="OLS fit")
        axis.set(xlabel=f"Scan {metric}", ylabel=f"Predicted {metric}", title=f"slope {slope['slope']:.3f} [{slope['subjectBootstrap95Ci'][0]:.3f}, {slope['subjectBootstrap95Ci'][1]:.3f}]")
        axis.grid(alpha=.2); axis.legend(fontsize=8)
    fig.suptitle("Subject-disjoint OOF CGF Stage 1 calibration (n=232)")
    fig.savefig(OUT / "calibration_scatter_oof_stage1.svg", format="svg"); plt.close(fig)
    calibration_scatter = {"dataset": "RealDenseFace train out-of-fold", "subjects": len(subject_predictions),
                           "prediction": "CGF-v3 Stage 1 full five-view fusion; five GroupKFold subject-disjoint folds",
                           "bootstrapResamples": 10_000, "tipProjectionMm": tip_slope, "alarWidthMm": alar_slope}
    (OUT / "calibration_scatter_oof_stage1.json").write_text(json.dumps(calibration_scatter, indent=2)+"\n", encoding="utf-8")

    v5_calibration_files = {"CGF-v5-Stage1": "cgf-v5-stage1_oof_predictions.json",
                            "CGF-v5-Full": "cgf-v5-full_oof_predictions.json"}
    v5_calibration_results = {}
    v5_calibration_pairs = {}
    for model_name, filename in v5_calibration_files.items():
        rows = json.loads((OUT / filename).read_text(encoding="utf-8"))["rows"]
        tips, alars = [], []
        for item in rows:
            target = target_by_subject[int(item["subject"])]
            prediction = np.asarray(item["depth4Positions"], dtype=float).reshape(468, 3)
            tip_pair, alar_pair = calibration_pair(prediction, target)
            tips.append(tip_pair); alars.append(alar_pair)
        tip_arr, alar_arr = np.asarray(tips), np.asarray(alars)
        v5_calibration_pairs[model_name] = {"tip": tip_arr, "alar": alar_arr}
        v5_calibration_results[model_name] = {
            "subjects": len(rows), "predictionFile": filename,
            "tipProjectionMm": slope_summary(tip_arr[:, 0], tip_arr[:, 1], 20261270),
            "alarWidthMm": slope_summary(alar_arr[:, 0], alar_arr[:, 1], 20261271),
        }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    for axis, metric, pair_key in ((axes[0], "Nasal tip projection (mm)", "tip"),
                                   (axes[1], "Alar width (mm)", "alar")):
        for model_name, color in (("CGF-v5-Stage1", "#3478a5"), ("CGF-v5-Full", "#bd7045")):
            pair = v5_calibration_pairs[model_name][pair_key]
            x, y = pair[:, 0], pair[:, 1]
            slope = v5_calibration_results[model_name]["tipProjectionMm" if pair_key == "tip" else "alarWidthMm"]
            axis.scatter(x, y, s=13, alpha=.32, color=color, edgecolors="none", label=f"{model_name} subjects")
            lo, hi = min(float(x.min()), float(y.min())), max(float(x.max()), float(y.max()))
            axis.plot([lo, hi], np.polyval(np.polyfit(x, y, 1), [lo, hi]), color=color, linewidth=1.6,
                      label=f"{model_name} slope {slope['slope']:.3f} [{slope['subjectBootstrap95Ci'][0]:.3f}, {slope['subjectBootstrap95Ci'][1]:.3f}]")
        axis.plot([lo, hi], [lo, hi], color="#777", linewidth=.9, linestyle="--", label="Identity")
        axis.set(xlabel=f"Scan {metric}", ylabel=f"Predicted {metric}")
        axis.grid(alpha=.2); axis.legend(fontsize=7)
    fig.suptitle("CGF-Net v5 Stage1 and Full OOF calibration (n=232)")
    fig.savefig(OUT / "v5_calibration_scatter_oof.svg", format="svg"); plt.close(fig)
    (OUT / "v5_calibration_scatter_oof.json").write_text(json.dumps({
        "dataset": "RealDenseFace train out-of-fold", "subjects": 232,
        "protocol": "Subject-level predicted-versus-mapped-scan tip projection and alar width; five strict GroupKFold-held-out prediction exports.",
        "bootstrapResamples": 10_000, "models": v5_calibration_results,
    }, indent=2) + "\n", encoding="utf-8")

    exact_v5_subject_rows = v5_exact_shapley["train_oof"]["subjectResults"]
    exact_input_rows = json.loads((OUT / "b0_exact_fuseshape_input.json").read_text(encoding="utf-8"))["rows"][:232]
    sys.path.insert(0, str(ROOT / "research"))
    from evaluate_visibility_utility_predictability import detector_pose
    v5_angle_records = []
    for subject_index, input_row in enumerate(exact_input_rows):
        view_angles = []
        for view in input_row["views"]:
            pose = detector_pose(np.asarray(view["landmarks"], dtype=float).reshape(-1, 3)[:468])
            view_angles.append([float(pose["yaw"] * 180.0 / np.pi), float(pose["pitch"] * 180.0 / np.pi)])
        row = exact_v5_subject_rows[subject_index]
        v5_angle_records.append({"viewYawPitchDeg": view_angles,
                                 "shapleyMm": row["shapleyMm"], "learnedUtility": row["uAniso"]})
    values = np.mean(np.asarray([row["shapleyMm"] for row in exact_v5_subject_rows], dtype=float), axis=0)
    fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
    image = ax.imshow(values.T, cmap="coolwarm", aspect="auto")
    ax.set_xticks(range(5), [f"view {i+1}" for i in range(5)])
    ax.set_yticks(range(8), [str(x) for x in train_cache["region_names"]])
    ax.set_title("CGF-v5 Stage1 exact fuseShape Shapley by region (mm utility)")
    fig.colorbar(image, ax=ax, label="Mean regional utility (mm)")
    fig.savefig(OUT / "shapley_heatmap.svg", format="svg"); plt.close(fig)

    if v5_angle_records:
        yaw_bins = np.asarray([-60, -45, -30, -15, 0, 15, 30, 45, 60], dtype=float)
        pitch_bins = np.asarray([-30, -15, 0, 15, 30], dtype=float)
        records = v5_angle_records
        occupancy = np.zeros((len(pitch_bins), len(yaw_bins)), dtype=int)
        for record in records:
            for yaw, pitch in record["viewYawPitchDeg"]:
                yi = int(np.argmin(np.abs(yaw_bins-yaw))); pi = int(np.argmin(np.abs(pitch_bins-pitch)))
                occupancy[pi, yi] += 1
        occupancy_doc = {"minimumObservationsPerCell": 10, "yawBinsDeg": yaw_bins.tolist(), "pitchBinsDeg": pitch_bins.tolist(), "countsPitchByYaw": occupancy.tolist(), "totalViews": int(occupancy.sum()), "subjects": len(records), "source": "exact CGF-v5 Stage1 coalition input views; counts are cell occupancy before sparse-cell masking"}
        (OUT / "heatmap_bin_occupancy.json").write_text(json.dumps(occupancy_doc, indent=2) + "\n", encoding="utf-8")
        sparse = occupancy < 10
        for field, filename, title, cmap in (("shapleyMm", "shapley_yaw_pitch.svg", "CGF-v5 Stage1 exact Shapley", "coolwarm"),
                                             ("learnedUtility", "learned_utility_yaw_pitch.svg", "CGF-v5 Stage1 U_aniso", "viridis")):
            grids = np.full((8, len(pitch_bins), len(yaw_bins)), np.nan)
            sums = np.zeros_like(grids); counts = np.zeros_like(grids)
            for record in records:
                angles = np.asarray(record["viewYawPitchDeg"], dtype=float)
                vals = np.asarray(record[field], dtype=float)
                for view, (yaw, pitch) in enumerate(angles):
                    yi = int(np.argmin(np.abs(yaw_bins-yaw))); pi = int(np.argmin(np.abs(pitch_bins-pitch)))
                    sums[:, pi, yi] += vals[view]; counts[:, pi, yi] += 1
            np.divide(sums, counts, out=grids, where=counts > 0)
            fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), layout="constrained", sharex=True, sharey=True)
            for region, axis in enumerate(axes.flat):
                image = axis.imshow(grids[region], origin="lower", aspect="auto", cmap=cmap,
                                    extent=[yaw_bins[0]-7.5, yaw_bins[-1]+7.5, pitch_bins[0]-7.5, pitch_bins[-1]+7.5])
                masked = np.ma.masked_where(sparse, grids[region])
                image = axis.imshow(masked, origin="lower", aspect="auto", cmap=cmap,
                                    extent=[yaw_bins[0]-7.5, yaw_bins[-1]+7.5, pitch_bins[0]-7.5, pitch_bins[-1]+7.5])
                axis.contourf(np.arange(len(yaw_bins)), np.arange(len(pitch_bins)), sparse, levels=[0.5, 1.5], colors="none", hatches=["////"])
                axis.set_title(str(shapley["splits"]["train_oof"]["regions"][region]), fontsize=9)
                axis.set_xticks(yaw_bins); axis.set_yticks(pitch_bins); axis.tick_params(labelsize=7)
            fig.supxlabel("View yaw bucket (degrees)"); fig.supylabel("View pitch bucket (degrees)")
            fig.suptitle(f"{title} by view yaw and pitch, 232 OOF subjects")
            fig.colorbar(image, ax=list(axes.flat), shrink=.78, label="Regional utility (mm)")
            fig.savefig(OUT / filename, format="svg"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    labels = ["Whole face", "Nose"]
    b0 = [v3["fiveFoldCV_n232"]["B0"]["wholeRmseMm"], v3["fiveFoldCV_n232"]["B0"]["noseRmseMm"]]
    full = [v3["fiveFoldCV_n232"]["CGF-v3-Full"]["wholeRmseMm"], v3["fiveFoldCV_n232"]["CGF-v3-Full"]["noseRmseMm"]]
    x = np.arange(2); width = .34
    ax.bar(x-width/2, b0, width, label="B0"); ax.bar(x+width/2, full, width, label="CGF-v3 Full")
    ax.set_xticks(x, labels); ax.set_ylabel("RMSE (mm)"); ax.set_title("Subject-disjoint five-fold CV (n=232)"); ax.legend(); ax.grid(axis="y", alpha=.2)
    fig.savefig(OUT / "rmse_comparison.svg", format="svg"); plt.close(fig)

    stress = ext["corruptionStress_RDF11"]
    levels = list(range(4)) if corruption else sorted((int(k) for k in stress))
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    for method in ("B0", "CGF-v3-E3-Control", "CGF-v3-Full"):
        if corruption:
            stats = [corruption["summary"][method][str(k)]["wholeRmseMm"] for k in levels]
            errors = [item["mean"] for item in stats]
            lower = [item["bootstrap95Ci"][0] for item in stats]
            upper = [item["bootstrap95Ci"][1] for item in stats]
            ax.errorbar(levels, errors, yerr=[np.asarray(errors)-lower, np.asarray(upper)-errors], marker="o", capsize=3, label=method)
        else:
            errors = [stress[str(k)][method]["wholeRmseMm"] for k in levels]
            ax.plot(levels, errors, marker="o", label=method)
    ax.set(xticks=levels, xlabel="Corrupted views (k)", ylabel="Whole-face RMSE (mm)", title="Corruption stress on RealDenseFace validation")
    ax.grid(alpha=.2); ax.legend(); fig.savefig(OUT / "corruption_degradation.svg", format="svg"); plt.close(fig)

    v5_stress = v5["corruptionStress_RDF11"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    for method, label in (("B0", "B0"), ("CGF-v5-E3-Control", "CGF-v5 E3-Control"), ("CGF-v5-Full", "CGF-v5 Full")):
        levels_v5 = sorted(int(k) for k in v5_stress)
        scores = [v5_stress[str(k)][method]["wholeRmseMm"] for k in levels_v5]
        ax.plot(levels_v5, scores, marker="o", label=label)
    ax.set(xticks=levels_v5, xlabel="Corrupted views (k)", ylabel="Whole-face RMSE (mm)", title="CGF-Net v5 aggregate corruption stress (11 locked subjects)")
    ax.grid(alpha=.2); ax.legend(); fig.savefig(OUT / "v5_corruption_aggregate.svg", format="svg"); plt.close(fig)

    if nbv_reconstruction:
        fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.8), layout="constrained")
        nbv_metrics = (("wholeFaceRmseMm", "Whole RMSE (mm)"), ("noseRmseMm", "Nose RMSE (mm)"),
                       ("tipProjectionErrorMm", "Tip error (mm)"), ("baryRefMapePercent", "Bary ratio APE (%)"))
        policy_labels = ("active_regional_gain", "active_learned_utility", "random", "max_yaw_spread", "oracle_geometry")
        display = ("Active geom.", "Active + learned", "Random", "Yaw spread", "GT oracle")
        for axis, (metric, title) in zip(axes, nbv_metrics, strict=True):
            stats = [nbv_reconstruction["summary"][policy][metric] for policy in policy_labels]
            means = [s["mean"] for s in stats]
            low = [s["bootstrap95Ci"][0] for s in stats]
            high = [s["bootstrap95Ci"][1] for s in stats]
            axis.bar(np.arange(5), means, color=("#3478a5", "#367c65", "#8da0ae", "#8da0ae", "#c58a39"))
            axis.errorbar(np.arange(5), means, yerr=[np.asarray(means)-low, np.asarray(high)-means], fmt="none", color="#222", capsize=3)
            axis.set_title(title, fontsize=9); axis.set_xticks(np.arange(5), display, rotation=35, ha="right", fontsize=6.5)
            axis.grid(axis="y", alpha=.2)
        fig.savefig(OUT / "active_nbv_reconstruction.svg", format="svg"); plt.close(fig)

    if neural_nbv:
        fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.8), layout="constrained")
        neural_metrics = (("wholeFaceRmseMm", "Whole RMSE (mm)"), ("noseRmseMm", "Nose RMSE (mm)"),
                          ("tipProjectionErrorMm", "Tip error (mm)"), ("baryRefMapePercent", "Bary ratio APE (%)"))
        policy_names = ("active_regional_gain", "active_learned_utility", "random", "max_yaw_spread", "oracle_geometry")
        policy_display = ("Active geom.", "Active + learned", "Random", "Yaw spread", "DLT oracle")
        for axis, (metric, title) in zip(axes, neural_metrics, strict=True):
            stats = [neural_nbv["summary"][policy][metric] for policy in policy_names]
            means = [item["mean"] for item in stats]
            lower = [item["bootstrap95Ci"][0] for item in stats]
            upper = [item["bootstrap95Ci"][1] for item in stats]
            axis.bar(np.arange(5), means, color=("#3478a5", "#367c65", "#8da0ae", "#8da0ae", "#c58a39"))
            axis.errorbar(np.arange(5), means, yerr=[np.asarray(means)-lower, np.asarray(upper)-means], fmt="none", color="#222", capsize=3)
            axis.set_title(title, fontsize=9); axis.set_xticks(np.arange(5), policy_display, rotation=35, ha="right", fontsize=6.5)
            axis.grid(axis="y", alpha=.2)
        fig.savefig(OUT / "active_nbv_neural_fusion.svg", format="svg"); plt.close(fig)

    if stage1_decomp:
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), layout="constrained")
        split_names = ("train_oof", "locked_validation")
        split_display = ("Train OOF\nn=232", "Locked validation\nn=11")
        normal_rmse = [stage1_decomp["summary"][s]["meanNormalRmseMm"] for s in split_names]
        tangent_rmse = [stage1_decomp["summary"][s]["meanTangentRmseMm"] for s in split_names]
        x = np.arange(2); width = .34
        axes[0].bar(x-width/2, normal_rmse, width, label="Surface normal")
        axes[0].bar(x+width/2, tangent_rmse, width, label="Tangent sliding")
        axes[0].set_xticks(x, split_display); axes[0].set_ylabel("Displacement RMSE (mm)"); axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=.2)
        norm_share = [stage1_decomp["summary"][s]["pooledNormalSquaredFraction"] for s in split_names]
        norm_ci = [stage1_decomp["summary"][s]["pooledNormalSquaredFractionBootstrap95Ci"] for s in split_names]
        tangent_share = [1-v for v in norm_share]
        tangent_ci = [[1-ci[1], 1-ci[0]] for ci in norm_ci]
        axes[1].errorbar(x-width/2, norm_share, yerr=[[v-ci[0] for v,ci in zip(norm_share,norm_ci)],[ci[1]-v for v,ci in zip(norm_share,norm_ci)]], fmt="o", capsize=4, label="Normal energy")
        axes[1].errorbar(x+width/2, tangent_share, yerr=[[v-ci[0] for v,ci in zip(tangent_share,tangent_ci)],[ci[1]-v for v,ci in zip(tangent_share,tangent_ci)]], fmt="o", capsize=4, label="Tangent energy")
        axes[1].set_xticks(x, split_display); axes[1].set_ylim(0,1); axes[1].set_ylabel("Share of squared displacement"); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=.2)
        fig.suptitle("Mapped scan versus Stage1 displacement decomposition")
        fig.savefig(OUT / "stage1_scan_decomposition.svg", format="svg"); plt.close(fig)

    train = shapley["splits"]["train_oof"]["looVsShapleyRanks"]
    val = shapley["splits"]["locked_validation"]["looVsShapleyRanks"]
    cgf_full = shapley["frozenCgfV3LockedValidation"]["full"]
    cgf_e3 = shapley["frozenCgfV3LockedValidation"]["e3"]
    oof_cgf = oof_shapley["models"]["CGF-v3"] if oof_shapley else None
    oof_e3 = oof_shapley["models"]["E3"] if oof_shapley else None
    full_cv = v3["fiveFoldCV_n232"]["CGF-v3-Full"]
    full_val = v3["lockedValidation_n11"]["CGF-v3-Full"]
    external_lines_list = []
    for cohort, methods_for_cohort in ext.items():
        if not isinstance(methods_for_cohort, dict) or cohort in ("corruptionStress_RDF11",):
            continue
        for method, value in methods_for_cohort.items():
            if isinstance(value, dict) and any(key in value for key in ("subjects", "scansScored")):
                metrics = {k: v for k, v in value.items() if k in ("subjects", "scansScored", "wholeRmseMm", "noseRmseMm", "ratioMapePercent", "pooledRefRatioMapePercent", "nasalSurfaceIwdPercent", "baryRatioMapePercent", "pooledBaryRefRatioMapePercent")}
                external_lines_list.append(f"- `{cohort}` / `{method}`: " + json.dumps(metrics, sort_keys=True))
    external_lines = "\n".join(external_lines_list)
    v5_rows = "| Model | OOF whole RMSE | OOF nose RMSE | OOF ref MAPE | OOF bary MAPE | Locked whole RMSE | Locked nose RMSE |\n|---|---:|---:|---:|---:|---:|---:|\n"
    for name in ("B0", "CGF-v5-Stage1", "CGF-v5-E3-Control", "CGF-v5-Full"):
        a = v5["fiveFoldCV_n232"][name]
        b = v5["lockedValidation_n11"].get(name, {})
        v5_rows += "| {} | {:.3f} | {:.3f} | {:.2f}% | {:.2f}% | {:.3f} | {:.3f} |\n".format(name, a["wholeRmseMm"], a["noseRmseMm"], a["refRatioMapePercent"], a.get("baryRefMape", float("nan")), b.get("wholeRmseMm", float("nan")), b.get("noseRmseMm", float("nan")))
    latex = "\\begin{tabular}{lrrr}\\toprule\nContrast (second minus first) & Whole RMSE delta & Nose RMSE delta & Ref-ratio APE delta \\\\ \\midrule\n"
    for contrast in ("CGF-v3-Full_minus_B0", "CGF-v3-Full_minus_CGF-v3-E3-Control", "CGF-v3-Full_minus_CGF-v3-Stage1"):
        row = v3["pairedBootstrapCV_n232"][contrast]
        values = []
        for metric in ("whole", "nose", "refApe"):
            stat = row[metric]
            values.append(f"{stat['meanDelta']:.3f} [{stat['ci95'][0]:.3f}, {stat['ci95'][1]:.3f}]")
        latex += f"{contrast.replace('_minus_', ' - ')} & " + " & ".join(values) + " \\\\\n"
    latex += "\\bottomrule\\end{tabular}\n"
    latex += "\n\\begin{tabular}{lrr}\\toprule\nMethod & Pre-ICP mean [95\\% CI] (mm) & Post-ICP mean [95\\% CI] (mm) \\\\ \\midrule\n"
    for method_name, artifact_name in (("B0", "b0_dense_scan_surface.json"), ("CGF-v5 Stage 1", "cgf-v5-stage1_dense_scan_surface.json"), ("CGF-v5 E3-Control", "cgf-v5-e3-control_dense_scan_surface.json"), ("CGF-v5 Full", "cgf-v5-full_dense_scan_surface.json")):
        surface = json.loads((OUT / artifact_name).read_text(encoding="utf-8"))
        pre, post = surface["subjectBootstrap95CiMm"], surface["upperFaceIcpSubjectBootstrap95CiMm"]
        latex += f"{method_name} & {surface['subjectMeanPointToSurfaceMm']:.3f} [{pre[0]:.3f}, {pre[1]:.3f}] & {surface['upperFaceIcpSubjectMeanPointToSurfaceMm']:.3f} [{post[0]:.3f}, {post[1]:.3f}] \\\\\n"
    latex += "\\bottomrule\\end{tabular}\n"
    latex += "\n\\begin{tabular}{lrr}\\toprule\nStrict OOF method & Pre-ICP mean [95\\% CI] (mm) & Post-ICP mean [95\\% CI] (mm) \\\\ \\midrule\n"
    for method_name, artifact_name in oof_surface_files.items():
        surface_path = OUT / artifact_name
        if surface_path.exists():
            surface = json.loads(surface_path.read_text(encoding="utf-8"))
            pre, post = surface["subjectBootstrap95CiMm"], surface["upperFaceIcpSubjectBootstrap95CiMm"]
            latex += f"{method_name} & {surface['subjectMeanPointToSurfaceMm']:.3f} [{pre[0]:.3f}, {pre[1]:.3f}] & {surface['upperFaceIcpSubjectMeanPointToSurfaceMm']:.3f} [{post[0]:.3f}, {post[1]:.3f}] \\\\\n"
    latex += "\\bottomrule\\end{tabular}\n"
    latex += "\n\\begin{tabular}{lrr}\\toprule\nStrict OOF paired contrast & Pre-ICP delta [95\\% CI] (mm) & Post-ICP delta [95\\% CI] (mm) \\\\ \\midrule\n"
    if v5_oof_paired:
        for name in ("CGF-v5-Full_minus_B0", "CGF-v5-Full_minus_CGF-v5-E3-Control"):
            contrast = v5_oof_paired["contrasts"].get(name)
            if contrast:
                pre, post = contrast["preIcp"], contrast["postIcp"]
                label = name.replace("_minus_", " minus ")
                latex += f"{label} & {pre['meanDeltaMm']:.3f} [{pre['ci95Mm'][0]:.3f}, {pre['ci95Mm'][1]:.3f}] & {post['meanDeltaMm']:.3f} [{post['ci95Mm'][0]:.3f}, {post['ci95Mm'][1]:.3f}] \\\\\n"
    latex += "\\bottomrule\\end{tabular}\n"
    latex += "\n\\begin{tabular}{lrr}\\toprule\nPaired contrast & Pre-ICP delta [95\\% CI] (mm) & Post-ICP delta [95\\% CI] (mm) \\\\ \\midrule\n"
    for label, key in (("Full minus B0", "CGF-v5-Full_minus_B0"), ("Full minus E3-Control", "CGF-v5-Full_minus_CGF-v5-E3-Control")):
        c = v5_scan["contrasts"][key]
        pre, post = c["pointToSurfaceMeanMm"], c["upperFaceIcpPointToSurfaceMeanMm"]
        latex += f"{label} & {pre['meanDeltaMm']:.3f} [{pre['subjectBootstrap95CiMm'][0]:.3f}, {pre['subjectBootstrap95CiMm'][1]:.3f}] & {post['meanDeltaMm']:.3f} [{post['subjectBootstrap95CiMm'][0]:.3f}, {post['subjectBootstrap95CiMm'][1]:.3f}] \\\\\n"
    latex += "\\bottomrule\\end{tabular}\n"
    latex += "% Locked validation only (n=11); paired Full contrasts and 95% subject-bootstrap CIs are in v5_locked_dense_scan_comparison.json.\n"
    # Three requested master tables. Missing exact studies are surfaced as N/A,
    # with the closest existing proxy named explicitly in the notes.
    chordal = json.loads((OUT / "b0_chordal_baryref_analysis.json").read_text(encoding="utf-8")) if (OUT / "b0_chordal_baryref_analysis.json").exists() else None
    cache_metrics = np.load(ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    prediction_files = {
        ("B0", "oof"): "b0_oof_predictions.json",
        ("CGF-v3 Full", "oof"): "cgf-v3-full_oof_predictions.json",
        ("CGF-v3 Full", "locked"): "cgf-v3-full_locked_predictions.json",
        ("CGF-v5 Stage 1", "oof"): "cgf-v5-stage1_oof_predictions.json",
        ("CGF-v5 E3-Control", "oof"): "cgf-v5-e3-control_oof_predictions.json",
        ("CGF-v5 Full", "oof"): "cgf-v5-full_oof_predictions.json",
        ("B0", "locked"): "b0_locked_predictions.json",
        ("CGF-v5 Stage 1", "locked"): "cgf-v5-stage1_locked_predictions.json",
        ("CGF-v5 E3-Control", "locked"): "cgf-v5-e3-control_locked_predictions.json",
        ("CGF-v5 Full", "locked"): "cgf-v5-full_locked_predictions.json",
        ("CGF-v5.1 Stage 1", "oof"): "cgf-v5.1-stage1_oof_predictions.json",
        ("CGF-v5.1 E3-Control", "oof"): "cgf-v5.1-e3-control_oof_predictions.json",
        ("CGF-v5.1 Full", "oof"): "cgf-v5.1-full_oof_predictions.json",
        ("CGF-v5.1 Stage 1", "locked"): "cgf-v5.1-stage1_locked_predictions.json",
        ("CGF-v5.1 E3-Control", "locked"): "cgf-v5.1-e3-control_locked_predictions.json",
        ("CGF-v5.1 Full", "locked"): "cgf-v5.1-full_locked_predictions.json",
    }

    def prediction_metric_subject_values(model_name: str, split_name: str) -> dict[int, dict[str, float]]:
        filename = prediction_files.get((model_name, split_name))
        if not filename or not (OUT / filename).exists(): return {}
        prefix = "tr" if split_name == "oof" else "va"
        ids = cache_metrics[f"{prefix}_b_subject"].astype(int)
        targets = cache_metrics[f"{prefix}_b_target"].astype(float)
        references = cache_metrics[f"{prefix}_b_ref_ratio"].astype(float)
        index = {int(subject): i for i, subject in enumerate(ids)}
        rows = json.loads((OUT / filename).read_text(encoding="utf-8"))["rows"]
        values = {}
        for row in rows:
            subject = int(row["subject"])
            if subject not in index:
                continue
            i = index[subject]
            pred = np.asarray(row["depth4Positions"], dtype=float).reshape(468, 3)
            target = targets[i]
            whole = float(np.sqrt(np.mean(np.sum((pred-target)**2, axis=1))) * 10.0)
            pred_ratio = float(np.linalg.norm(pred[129]-pred[358]) / max(np.linalg.norm(pred[133]-pred[362]), 1e-10))
            mapped_ratio = float(np.linalg.norm(target[129]-target[358]) / max(np.linalg.norm(target[133]-target[362]), 1e-10))
            values[subject] = {"whole": whole, "ref": abs(pred_ratio / references[i] - 1.0) * 100.0,
                               "target": abs(pred_ratio / mapped_ratio - 1.0) * 100.0}
        return values

    def prediction_metric_intervals(model_name: str, split_name: str) -> dict | None:
        by_subject = prediction_metric_subject_values(model_name, split_name)
        if not by_subject: return None
        rng = np.random.default_rng(20261260 + sum(ord(char) for char in model_name + split_name))
        intervals = {}
        for name in ("whole", "ref", "target"):
            raw_values = [row[name] for row in by_subject.values()]
            array = np.asarray(raw_values, dtype=float)
            samples = np.asarray([array[rng.integers(0, len(array), len(array))].mean() for _ in range(10_000)])
            intervals[name] = {"mean": float(array.mean()), "ci": [float(x) for x in np.quantile(samples, [.025, .975])]}
        return intervals

    prediction_pairs = [("CGF-v3 Full", "B0"), ("CGF-v5 Full", "B0"),
                        ("CGF-v5 Full", "CGF-v5 E3-Control"),
                        ("CGF-v5.1 Full", "B0"), ("CGF-v5.1 Full", "CGF-v5.1 E3-Control")]
    paired_prediction_results = {"bootstrapResamples": 10_000,
                                 "differenceConvention": "candidate minus comparator; negative is lower error",
                                 "splits": {}}
    paired_prediction_table = "\\begin{tabular}{llrrr}\\toprule\nSplit & Paired contrast & 468 RMSE delta mm [95\\% CI] & refRatio APE delta pp [95\\% CI] & tgtRatio APE delta pp [95\\% CI] \\\\ \\midrule\n"
    paired_prediction_rows_md = []
    for split_name in ("oof", "locked"):
        paired_prediction_results["splits"][split_name] = {}
        values_cache = {model: prediction_metric_subject_values(model, split_name)
                        for pair in prediction_pairs for model in pair}
        for candidate_name, reference_name in prediction_pairs:
            candidate, reference = values_cache[candidate_name], values_cache[reference_name]
            subjects = sorted(candidate.keys() & reference.keys())
            pair_name = f"{candidate_name}_minus_{reference_name}"
            comparison = {"subjects": subjects, "n": len(subjects), "metrics": {}}
            for metric_index, metric in enumerate(("whole", "ref", "target")):
                delta = np.asarray([candidate[s][metric]-reference[s][metric] for s in subjects])
                rng = np.random.default_rng(20261310 + sum(ord(ch) for ch in split_name+pair_name+metric))
                samples = np.asarray([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(10_000)])
                comparison["metrics"][metric] = {"meanDelta": float(delta.mean()),
                    "ci95": [float(v) for v in np.quantile(samples, [.025, .975])],
                    "nLowerError": int(np.sum(delta < 0))}
            paired_prediction_results["splits"][split_name][pair_name] = comparison
            cells = [comparison["metrics"][m] for m in ("whole", "ref", "target")]
            paired_prediction_table += (f"{split_name} & {candidate_name} - {reference_name} & "
                f"{cells[0]['meanDelta']:.3f} [{cells[0]['ci95'][0]:.3f},{cells[0]['ci95'][1]:.3f}] & "
                f"{cells[1]['meanDelta']:.3f} [{cells[1]['ci95'][0]:.3f},{cells[1]['ci95'][1]:.3f}] & "
                f"{cells[2]['meanDelta']:.3f} [{cells[2]['ci95'][0]:.3f},{cells[2]['ci95'][1]:.3f}] \\\\\n")
            paired_prediction_rows_md.append(
                f"| {split_name} | {candidate_name} - {reference_name} | {cells[0]['meanDelta']:.3f} [{cells[0]['ci95'][0]:.3f}, {cells[0]['ci95'][1]:.3f}] | "
                f"{cells[1]['meanDelta']:.3f} [{cells[1]['ci95'][0]:.3f}, {cells[1]['ci95'][1]:.3f}] | "
                f"{cells[2]['meanDelta']:.3f} [{cells[2]['ci95'][0]:.3f}, {cells[2]['ci95'][1]:.3f}] |")
    paired_prediction_table += "\\bottomrule\\end{tabular}"
    paired_prediction_markdown = ("| Split | Paired contrast | 468 RMSE delta mm [95% CI] | refRatio APE delta pp [95% CI] | tgtRatio APE delta pp [95% CI] |\n"
        "|---|---|---:|---:|---:|\n"+"\n".join(paired_prediction_rows_md))
    (OUT / "prediction_rmse_ratio_paired_comparisons.json").write_text(json.dumps(paired_prediction_results, indent=2)+"\n", encoding="utf-8")

    table1 = "\\begin{table}[ht]\n\\centering\\small\\resizebox{\\textwidth}{!}{\\begin{tabular}{llrllllll}\\toprule\nModel & Split & n & Dense pre-ICP mm [CI] & Dense post-ICP mm [CI] & 468 RMSE mm [CI] & refRatio APE [CI] & baryRef APE & tgtRatio APE [CI] \\\\ \\midrule\n"
    rows_for_master = [
        ("B0", "oof", "b0_oof_dense_scan_surface.json", v3["fiveFoldCV_n232"]["B0"], "train_oof"),
        ("CGF-v3 Full", "oof", "cgf-v3-full_oof_dense_scan_surface.json", v3["fiveFoldCV_n232"]["CGF-v3-Full"], None),
        ("CGF-v5 Stage 1", "oof", "cgf-v5-stage1_oof_dense_scan_surface.json", v5["fiveFoldCV_n232"]["CGF-v5-Stage1"], None),
        ("CGF-v5 E3-Control", "oof", "cgf-v5-e3-control_oof_dense_scan_surface.json", v5["fiveFoldCV_n232"]["CGF-v5-E3-Control"], None),
        ("CGF-v5 Full", "oof", "cgf-v5-full_oof_dense_scan_surface.json", v5["fiveFoldCV_n232"]["CGF-v5-Full"], None),
        ("B0", "locked", "b0_dense_scan_surface.json", v3["lockedValidation_n11"]["B0"], "locked_validation"),
        ("CGF-v3 Full", "locked", "cgf-v3-full_dense_scan_surface.json", v3["lockedValidation_n11"]["CGF-v3-Full"], None),
        ("CGF-v5 Stage 1", "locked", "cgf-v5-stage1_dense_scan_surface.json", v5["lockedValidation_n11"]["CGF-v5-Stage1"], None),
        ("CGF-v5 E3-Control", "locked", "cgf-v5-e3-control_dense_scan_surface.json", v5["lockedValidation_n11"]["CGF-v5-E3-Control"], None),
        ("CGF-v5 Full", "locked", "cgf-v5-full_dense_scan_surface.json", v5["lockedValidation_n11"]["CGF-v5-Full"], None),
        ("CGF-v5.1 Stage 1", "oof", "cgf-v5.1-stage1_oof_dense_scan_surface.json", v51["fiveFoldCV_n232"]["CGF-v5.1-Stage1"], None),
        ("CGF-v5.1 E3-Control", "oof", "cgf-v5.1-e3-control_oof_dense_scan_surface.json", v51["fiveFoldCV_n232"]["CGF-v5.1-E3-Control"], None),
        ("CGF-v5.1 Full", "oof", "cgf-v5.1-full_oof_dense_scan_surface.json", v51["fiveFoldCV_n232"]["CGF-v5.1-Full"], None),
        ("CGF-v5.1 Stage 1", "locked", "cgf-v5.1-stage1_dense_scan_surface.json", v51["lockedValidation_n11"]["CGF-v5.1-Stage1"], None),
        ("CGF-v5.1 E3-Control", "locked", "cgf-v5.1-e3-control_dense_scan_surface.json", v51["lockedValidation_n11"]["CGF-v5.1-E3-Control"], None),
        ("CGF-v5.1 Full", "locked", "cgf-v5.1-full_dense_scan_surface.json", v51["lockedValidation_n11"]["CGF-v5.1-Full"], None),
    ]
    for model_name, split_name, surface_file, stats, chordal_split in rows_for_master:
        if surface_file:
            surf = json.loads((OUT / surface_file).read_text(encoding="utf-8"))
            pre_ci, post_ci = surf["subjectBootstrap95CiMm"], surf["upperFaceIcpSubjectBootstrap95CiMm"]
            pre = f"{surf['subjectMeanPointToSurfaceMm']:.3f} [{pre_ci[0]:.3f},{pre_ci[1]:.3f}]"
            post = f"{surf['upperFaceIcpSubjectMeanPointToSurfaceMm']:.3f} [{post_ci[0]:.3f},{post_ci[1]:.3f}]"
        else:
            pre = post = "N/A"
        if chordal_split and chordal:
            ratio = chordal[chordal_split]["meanApePercent"]
            whole = stats.get("wholeRmseMm", float("nan"))
            ref_ape, tgt_ape = ratio["directScan"], ratio["mapped468"]
            bary_ape = ratio["trainOnlyBaryRef"]
        else:
            ref_ape = stats.get("refRatioMapePercent", float("nan"))
            tgt_ape = stats.get("targetRatioMapePercent", float("nan"))
            whole = stats.get("wholeRmseMm", float("nan"))
            bary_ape = stats.get("baryRefMape", stats.get("barycentricRefRatioMapePercent", float("nan")))
        n = int(stats.get("subjects", 232 if split_name == "oof" else 11))
        fmt = lambda x: "--" if not np.isfinite(float(x)) else f"{float(x):.2f}\\%"
        intervals = prediction_metric_intervals(model_name, split_name)
        whole_cell = (f"{intervals['whole']['mean']:.3f} [{intervals['whole']['ci'][0]:.3f},{intervals['whole']['ci'][1]:.3f}]"
                      if intervals else (f"{whole:.3f}" if np.isfinite(float(whole)) else "N/A"))
        ref_cell = (f"{intervals['ref']['mean']:.2f}\\% [{intervals['ref']['ci'][0]:.2f},{intervals['ref']['ci'][1]:.2f}]"
                    if intervals else fmt(ref_ape))
        tgt_cell = (f"{intervals['target']['mean']:.2f}\\% [{intervals['target']['ci'][0]:.2f},{intervals['target']['ci'][1]:.2f}]"
                    if intervals else fmt(tgt_ape))
        bary_cell = fmt(bary_ape)
        if chordal_split and chordal:
            bary_ci = chordal[chordal_split]["bootstrap95CiPercent"]["trainOnlyBaryRef"]
            bary_cell = f"{bary_ape:.2f}\\% [{bary_ci[0]:.2f},{bary_ci[1]:.2f}]"
        table1 += f"{model_name} & {split_name} & {n} & {pre} & {post} & {whole_cell} & {ref_cell} & {bary_cell} & {tgt_cell} \\\\\n"
    surface_specs = {
        "oof": {
            "B0": "b0_oof_dense_scan_surface.json",
            "CGF-v3 Full": "cgf-v3-full_oof_dense_scan_surface.json",
            "CGF-v5 Full": "cgf-v5-full_oof_dense_scan_surface.json",
            "CGF-v5 E3-Control": "cgf-v5-e3-control_oof_dense_scan_surface.json",
            "CGF-v5.1 Full": "cgf-v5.1-full_oof_dense_scan_surface.json",
            "CGF-v5.1 E3-Control": "cgf-v5.1-e3-control_oof_dense_scan_surface.json",
        },
        "locked": {
            "B0": "b0_dense_scan_surface.json",
            "CGF-v3 Full": "cgf-v3-full_dense_scan_surface.json",
            "CGF-v5 Full": "cgf-v5-full_dense_scan_surface.json",
            "CGF-v5 E3-Control": "cgf-v5-e3-control_dense_scan_surface.json",
            "CGF-v5.1 Full": "cgf-v5.1-full_dense_scan_surface.json",
            "CGF-v5.1 E3-Control": "cgf-v5.1-e3-control_dense_scan_surface.json",
        },
    }
    surface_pairs = [
        ("CGF-v3 Full", "B0"),
        ("CGF-v5 Full", "B0"), ("CGF-v5 Full", "CGF-v5 E3-Control"),
        ("CGF-v5.1 Full", "B0"), ("CGF-v5.1 Full", "CGF-v5.1 E3-Control"),
    ]
    paired_surface_results = {"bootstrapResamples": 10_000, "differenceConvention": "candidate minus comparator; negative is lower distance", "splits": {}}
    paired_dense_table = "\\begin{tabular}{llrr}\\toprule\nSplit & Paired contrast & Pre-ICP delta [95\\% CI] mm & Post-ICP delta [95\\% CI] mm \\\\ \\midrule\n"
    regional_rows = []
    for split_name, files in surface_specs.items():
        loaded = {}
        for model_name, filename in files.items():
            loaded[model_name] = {str(row["subject"]): row for row in json.loads((OUT / filename).read_text(encoding="utf-8"))["subjects"]}
        paired_surface_results["splits"][split_name] = {}
        for candidate_name, reference_name in surface_pairs:
            candidate, reference = loaded[candidate_name], loaded[reference_name]
            subjects = sorted(candidate.keys() & reference.keys(), key=lambda x: int(x))
            pair_key = f"{candidate_name}_minus_{reference_name}"
            result = {"n": len(subjects), "subjects": [int(s) for s in subjects], "metrics": {}}
            metric_pairs = [("whole_pre", "pointToSurfaceMeanMm", "pointToSurfaceMeanMm"),
                            ("whole_post", "upperFaceIcpPointToSurfaceMeanMm", "upperFaceIcpPointToSurfaceMeanMm")]
            regions = sorted(candidate[subjects[0]]["regionsPointToSurfaceBeforeIcpMm"])
            metric_pairs += [(f"pre_{region}", "regionsPointToSurfaceBeforeIcpMm", region) for region in regions]
            metric_pairs += [(f"post_{region}", "upperFaceIcpRegionsMm", region) for region in regions]
            for metric_index, (metric, ck, rk) in enumerate(metric_pairs):
                if ck in ("pointToSurfaceMeanMm", "upperFaceIcpPointToSurfaceMeanMm"):
                    delta = np.asarray([float(candidate[s][ck])-float(reference[s][rk]) for s in subjects])
                else:
                    delta = np.asarray([float(candidate[s][ck][rk])-float(reference[s][ck][rk]) for s in subjects])
                rng = np.random.default_rng(20261280 + sum(ord(ch) for ch in split_name+pair_key+metric))
                samples = np.asarray([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(10_000)])
                result["metrics"][metric] = {"meanDeltaMm": float(delta.mean()), "ci95Mm": [float(v) for v in np.quantile(samples, [.025, .975])], "nImproved": int(np.sum(delta < 0))}
            paired_surface_results["splits"][split_name][pair_key] = result
            pre, post = result["metrics"]["whole_pre"], result["metrics"]["whole_post"]
            paired_dense_table += (f"{split_name} & {candidate_name} - {reference_name} & "
                f"{pre['meanDeltaMm']:.3f} [{pre['ci95Mm'][0]:.3f},{pre['ci95Mm'][1]:.3f}] & "
                f"{post['meanDeltaMm']:.3f} [{post['ci95Mm'][0]:.3f},{post['ci95Mm'][1]:.3f}] \\\\\n")
            for region in regions:
                before, after = result["metrics"][f"pre_{region}"], result["metrics"][f"post_{region}"]
                regional_rows.append(f"| {split_name} | {candidate_name} - {reference_name} | {region} | {before['meanDeltaMm']:.3f} [{before['ci95Mm'][0]:.3f}, {before['ci95Mm'][1]:.3f}] | {after['meanDeltaMm']:.3f} [{after['ci95Mm'][0]:.3f}, {after['ci95Mm'][1]:.3f}] |")
    (OUT / "dense_scan_all_model_paired_comparisons.json").write_text(json.dumps(paired_surface_results, indent=2)+"\n", encoding="utf-8")
    paired_dense_table += "\\bottomrule\\end{tabular}"
    paired_region_table = (
        "| Split | Paired contrast | Region | Pre-ICP delta mm [95% CI] | Post-ICP delta mm [95% CI] |\n"
        "|---|---|---|---:|---:|\n" + "\n".join(regional_rows)
    )
    table1 += "\\bottomrule\\end{tabular}}\n\\medskip\n\\resizebox{\\textwidth}{!}{" + paired_dense_table + "}\n\\medskip\n\\resizebox{\\textwidth}{!}{" + paired_prediction_table + "}\\caption{Means and 10,000-resample subject-bootstrap CIs for dense scan distances, 468 RMSE, and direct/mapped ratio APE where prediction rows are available. BaryRef values are point estimates except B0, which has a subject-bootstrap CI. Dense and 468/ratio paired contrasts use matched subjects; regional paired dense CIs are in dense\\_scan\\_all\\_model\\_paired\\_comparisons.json.}\n\\end{table}\n"

    table2 = "\\begin{table}[ht]\n\\centering\\small\\resizebox{\\textwidth}{!}{\\begin{tabular}{llrrrr}\\toprule\nAnalysis & Protocol & Spearman [95\\% CI] & Pearson & Sign acc. & Pairwise acc. \\\\ \\midrule\n"
    for model_label, block in (("CGF", oof_cgf), ("E3", oof_e3)):
        full = block.get("looVsSubsetMeanProxyShapleyRanks", {})
        full_ci = block.get("looVsSubsetMeanProxyShapleyRankSubjectBootstrap95Ci", {})
        truncated = block.get("stereoValidTruncatedShapley", {}).get("rankAgreementVsFullShapley", {})
        trunc_ci = block.get("stereoValidTruncatedShapley", {}).get("subjectBootstrap95CiVsFullShapley", {})
        full_sp = full_ci.get("spearman", [float("nan"), float("nan")])
        trunc_sp = trunc_ci.get("spearman", [float("nan"), float("nan")])
        table2 += f"{model_label} LOO vs full & subset-mean proxy & {full.get('spearman', float('nan')):.3f} [{full_sp[0]:.3f},{full_sp[1]:.3f}] & {full.get('pearson', float('nan')):.3f} & {full.get('signAccuracy', float('nan'))*100:.1f}\\% & {full.get('pairwiseAccuracy', float('nan'))*100:.1f}\\% \\\\\n"
        table2 += f"{model_label} truncated vs full & subset-mean proxy & {truncated.get('spearman', float('nan')):.3f} [{trunc_sp[0]:.3f},{trunc_sp[1]:.3f}] & {truncated.get('pearson', float('nan')):.3f} & {truncated.get('signAccuracy', float('nan'))*100:.1f}\\% & {truncated.get('pairwiseAccuracy', float('nan'))*100:.1f}\\% \\\\\n"
    if b0_exact_shapley:
        for label, metric_key, ci_key in (
            ("B0 LOO vs full", "exactB0LooVsShapley", "exactB0LooVsShapleyPairedSubjectBootstrap95Ci"),
            ("B0 Ridge u\\_hat vs full", "foldTrainedRidgeUhatVsExactShapley", "foldTrainedRidgeUhatVsExactShapleyPairedSubjectBootstrap95Ci"),
            ("B0 LOO vs truncated", "exactB0LooVsStereoValidTruncated", "exactB0LooVsStereoValidTruncatedPairedSubjectBootstrap95Ci"),
            ("B0 truncated vs full", "stereoValidTruncatedVsFull", "stereoValidTruncatedVsFullPairedSubjectBootstrap95Ci"),
        ):
            metrics = b0_exact_shapley["train_oof"][metric_key]
            ci = b0_exact_shapley["train_oof"][ci_key]
            table2 += f"{label} & exact fuseShape & {metrics['spearman']:.3f} [{ci['spearman'][0]:.3f},{ci['spearman'][1]:.3f}] & {metrics['pearson']:.3f} & {metrics['signAccuracy']*100:.1f}\\% & {metrics['pairwiseAccuracy']*100:.1f}\\% \\\\\n"
    if v5_exact_shapley:
        for label, metric_key, ci_key in (
            ("v5 Stage1 LOO vs full", "looVsExactShapley", "looVsExactShapleyPairedSubjectBootstrap95Ci"),
            (r"v5 U\_aniso vs full", "uAnisoVsExactShapley", "uAnisoVsExactShapleyPairedSubjectBootstrap95Ci"),
            ("v5 truncated vs full", "stereoValidTruncatedVsFull", "stereoValidTruncatedVsFullPairedSubjectBootstrap95Ci"),
        ):
            metrics = v5_exact_shapley["train_oof"][metric_key]
            ci = v5_exact_shapley["train_oof"][ci_key]
            table2 += f"{label} & exact fuseShape & {metrics['spearman']:.3f} [{ci['spearman'][0]:.3f},{ci['spearman'][1]:.3f}] & {metrics['pearson']:.3f} & {metrics['signAccuracy']*100:.1f}\\% & {metrics['pairwiseAccuracy']*100:.1f}\\% \\\\\n"
    if saved_v5_locked_shapley:
        for label, metric_key, ci_key in (
            ("Saved Agent1 v5 LOO vs full", "looVsExactShapley", "looVsExactShapleyPairedSubjectBootstrap95Ci"),
            (r"Saved Agent1 v5 U\_aniso vs full", "uAnisoVsExactShapley", "uAnisoVsExactShapleyPairedSubjectBootstrap95Ci"),
            ("Saved Agent1 v5 truncated vs full", "stereoValidTruncatedVsFull", "stereoValidTruncatedVsFullPairedSubjectBootstrap95Ci"),
        ):
            metrics = saved_v5_locked_shapley[metric_key]
            ci = saved_v5_locked_shapley[ci_key]
            table2 += (f"{label} & frozen checkpoint, locked n=11 & {metrics['spearman']:.3f} [{ci['spearman'][0]:.3f},{ci['spearman'][1]:.3f}] & "
                        f"{metrics['pearson']:.3f} & {metrics['signAccuracy']*100:.1f}\\% & {metrics['pairwiseAccuracy']*100:.1f}\\% " + "\\\\" + "\n")
    table2 += "\\bottomrule\\end{tabular}}\n"
    if mica_transfer:
        summary = mica_transfer["summary"]
        table2 += f"\\medskip\\textbf{{Five-photo MICA transfer (n={mica_transfer['subjects']}; paired candidate-minus-uniform CIs)}}\\par\n"
        table2 += "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lrrr}\n\\toprule\nFusion & Direct scan ratio MAPE \\% [95\\% CI] & Aligned 4-anchor RMSE mm [95\\% CI] & Paired delta MAPE / RMSE \\\\ \\midrule\n"
        uniform_mape = summary["uniformRatioApePercent"]
        uniform_rmse = summary["uniformAlignedAnchorRmseMm"]
        table2 += (f"Uniform & {uniform_mape['mean']:.2f} [{uniform_mape['ci95'][0]:.2f},{uniform_mape['ci95'][1]:.2f}] & "
                    f"{uniform_rmse['mean']:.3f} [{uniform_rmse['ci95'][0]:.3f},{uniform_rmse['ci95'][1]:.3f}] & reference " + "\\\\" + "\n")
        for model_name, label in (("CGF-v5-Stage1", "Frozen v5 Stage1 U"), ("CGF-v5-Full", "Frozen v5 Full U")):
            mape = summary[f"{model_name}.ratioApePercent"]
            rmse = summary[f"{model_name}.alignedAnchorRmseMm"]
            dm = mica_transfer["pairedCandidateMinusUniform"][f"{model_name}.ratioApePercent.candidateMinusUniform"]
            de = mica_transfer["pairedCandidateMinusUniform"][f"{model_name}.alignedAnchorRmseMm.candidateMinusUniform"]
            table2 += (f"{label} & {mape['mean']:.2f} [{mape['ci95'][0]:.2f},{mape['ci95'][1]:.2f}] & "
                        f"{rmse['mean']:.3f} [{rmse['ci95'][0]:.3f},{rmse['ci95'][1]:.3f}] & "
                        f"{dm['meanDelta']:+.3f} [{dm['ci95'][0]:+.3f},{dm['ci95'][1]:+.3f}] pp / "
                        f"{de['meanDelta']:+.3f} [{de['ci95'][0]:+.3f},{de['ci95'][1]:+.3f}] mm " + "\\\\" + "\n")
        table2 += "\\bottomrule\\end{tabular}}\\caption{Shapley rows use subject-paired bootstrap intervals. Exact B0 and fold-isolated v5 Stage1 rows use production fuseShape; stereo-valid truncation averages added coalition sizes three to five. MICA uses five hash-matched metric anchor predictions per subject and frozen utility weights without MICA-set fitting. One missing extreme-view detection for each of subjects 3 and 4 is recovered by the same frozen MediaPipe task on a manifest bbox expanded by 15 percent.}\n\\end{table}\n"
    else:
        table2 += "MICA transfer & unavailable & N/A & N/A & N/A & N/A \\\\n\\bottomrule\\end{tabular}}\\caption{Exact Shapley and utility attribution.}\n\\end{table}\n"
    if exact_nbv:
        table3 = "\\begin{table}[ht]\n\\centering\\scriptsize\\resizebox{\\textwidth}{!}{\\begin{tabular}{lllrrrrr}\\toprule\nRegime & Model & Policy & Whole RMSE mm & Nose RMSE mm & Dense surface RMSE mm & Tip error mm & baryRef APE \\% \\\\ \\midrule\n"
        policy_names = (("random", "Random"), ("max_yaw_spread", "Max yaw"),
                        ("pure_eigenvalue_gain", "Eigenvalue gain"),
                        ("combined_v5_active_nbv", "Combined v5"),
                        ("true_neural_oracle_stage1", "Neural oracle Stage1"),
                        ("true_neural_oracle_full", "Neural oracle Full"))
        for regime, regime_label in (("clean_frontal_cluster", "Clean frontal cluster"),
                                     ("quality_heterogeneous", "Quality heterogeneous")):
            for model_name, model_label in (("CGF-v5-Stage1", "v5 Stage1"), ("CGF-v5-Full", "v5 Full")):
                block = exact_nbv["regimes"][regime]["models"][model_name]["summary"]
                for policy, policy_label in policy_names:
                    cells = [block[policy][metric]["mean"] for metric in (
                        "wholeFaceRmseMm", "noseRmseMm", "denseScanVertexToSurfaceRmseMm",
                        "tipProjectionErrorMm", "baryRefMapePercent")]
                    table3 += (f"{regime_label} & {model_label} & {policy_label} & "
                               f"{cells[0]:.3f} & {cells[1]:.3f} & {cells[2]:.3f} & {cells[3]:.3f} & {cells[4]:.3f} \\\\\n")
        table3 += "\\bottomrule\\end{tabular}}\\caption{Exact production fuseShape replay on 11 locked subjects. Candidate selection is target-free except for the explicitly evaluation-only neural oracles. Ten-thousand-resample subject-bootstrap intervals are in REPORT.md and the JSON artifact; quality degradation is synthetic.}\n\\end{table}\n"
    else:
        table3 = "\\begin{table}[ht]\n\\centering\\small\\begin{tabular}{llll}\\toprule\nNBV evaluation & Baseline/context & Whole/nose/surface/tip/bary metrics & Status \\\\ \\midrule\nClean clustered 4-view & CGF-v5 Stage1 + Full & N/A & exact replay not run \\\\\nQuality-heterogeneous pool & CGF-v5 Stage1 + Full & N/A & exact replay not run \\\\\n\\bottomrule\\end{tabular}\\caption{Exact fifth-view replay artifact is unavailable.}\n\\end{table}\n"
    exact_nbv_section = ""
    if exact_nbv:
        summary_rows = []
        policy_order = ("random", "max_yaw_spread", "pure_eigenvalue_gain", "combined_v5_active_nbv")
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        colors = {"random": "#888888", "max_yaw_spread": "#3478a5",
                  "pure_eigenvalue_gain": "#bd7045", "combined_v5_active_nbv": "#39856a"}
        for col, (regime, title) in enumerate((("clean_frontal_cluster", "Clean frontal cluster"),
                                               ("quality_heterogeneous", "Quality heterogeneous"))):
            for row, model_name in enumerate(("CGF-v5-Stage1", "CGF-v5-Full")):
                axis = axes[row, col]
                block = exact_nbv["regimes"][regime]["models"][model_name]
                policies = list(policy_order) + ["true_neural_oracle_stage1" if model_name == "CGF-v5-Stage1" else "true_neural_oracle_full"]
                labels = ["Random", "Max yaw", "Eigen gain", "Combined v5", "Neural oracle"]
                for pi, (policy, display) in enumerate(zip(policies, labels, strict=True)):
                    item = block["summary"][policy]["wholeFaceRmseMm"]
                    ci = item["subjectBootstrap95Ci"]
                    axis.errorbar(pi, item["mean"], yerr=[[item["mean"]-ci[0]], [ci[1]-item["mean"]]],
                                  marker="o", capsize=3, color=colors.get(policy, "#7d5ba6"))
                axis.set_xticks(range(5), labels, rotation=24, ha="right")
                axis.set_ylabel("Whole-face RMSE (mm)")
                axis.set_title(f"{title} — {model_name}")
                axis.grid(axis="y", alpha=.2)
                for policy, display in zip(policies, labels, strict=True):
                    item = block["summary"][policy]
                    values = []
                    for metric in ("wholeFaceRmseMm", "noseRmseMm", "denseScanVertexToSurfaceRmseMm",
                                   "tipProjectionErrorMm", "baryRefMapePercent"):
                        cell = item[metric]
                        values.append(f"{cell['mean']:.3f} [{cell['subjectBootstrap95Ci'][0]:.3f}, {cell['subjectBootstrap95Ci'][1]:.3f}]")
                    summary_rows.append(f"| {title} | {model_name} | {display} | " + " | ".join(values) + " |")
        fig.savefig(OUT / "active_nbv_v5_exact.svg", format="svg")
        plt.close(fig)
        paired_rows = []
        corruption_rows = []
        for regime, title in (("clean_frontal_cluster", "Clean frontal cluster"),
                              ("quality_heterogeneous", "Quality heterogeneous")):
            for model_name in ("CGF-v5-Stage1", "CGF-v5-Full"):
                block = exact_nbv["regimes"][regime]["models"][model_name]
                contrast = block["pairedContrastsSecondMinusFirst"]["combined_minus_max_yaw_spread"]["wholeFaceRmseMm"]
                paired_rows.append(f"| {title} | {model_name} | {contrast['meanDelta']:.3f} | [{contrast['bootstrap95Ci'][0]:.3f}, {contrast['bootstrap95Ci'][1]:.3f}] |")
                for policy in ("random", "max_yaw_spread", "pure_eigenvalue_gain", "combined_v5_active_nbv"):
                    count = block["summary"][policy]["selectedCorruptedViews"]
                    corruption_rows.append(f"| {title} | {model_name} | {policy} | {count}/11 |")
        hetero_contrasts = {
            name: exact_nbv["regimes"]["quality_heterogeneous"]["models"][name]["pairedContrastsSecondMinusFirst"]["combined_minus_max_yaw_spread"]["wholeFaceRmseMm"]
            for name in ("CGF-v5-Stage1", "CGF-v5-Full")
        }
        hetero_selection = {
            name: exact_nbv["regimes"]["quality_heterogeneous"]["models"][name]["summary"]
            for name in ("CGF-v5-Stage1", "CGF-v5-Full")
        }
        combined_corrupt = hetero_selection["CGF-v5-Full"]["combined_v5_active_nbv"]["selectedCorruptedViews"]
        yaw_corrupt = hetero_selection["CGF-v5-Full"]["max_yaw_spread"]["selectedCorruptedViews"]
        stage1_delta = hetero_contrasts["CGF-v5-Stage1"]
        full_delta = hetero_contrasts["CGF-v5-Full"]
        exact_nbv_section = f"""## Exact CGF-v5 active fifth-view replay

The two regimes cover **{exact_nbv['regimes']['clean_frontal_cluster']['subjects']} locked subjects** (IDs {', '.join(map(str, exact_nbv['regimes']['clean_frontal_cluster']['subjectIds']))}). Subjects 3 and 4 remain excluded because their cached locked target and geometric-cache rows are absent. Across {exact_nbv['candidateReplayRows']} detected candidate/regime rows, production `fuseShape` ran **{exact_nbv['exactFuseShapeCalls']} times**: once for each five-view context and once for each of its five exact four-view leave-one-out contexts. The frozen CGF-v5 Stage1 and Full checkpoints used those exact meshes to build their saved 20D features. Peak measured CUDA allocation was **{exact_nbv['peakCudaAllocatedMiB']:.1f} MiB**. No locked subject was used for fitting or policy tuning.

The initial four-view context is clustered within +/-15 degrees yaw on one frontal side. The heterogeneous regime applies deterministic 0.8 cm IPD-scaled XY landmark jitter, far-side per-landmark weight 0.15, and the existing corruption protocol's +2.5 shift on v5 feature indices 15, 17, and 18 to each of the four most extreme-yaw remaining candidates for each subject. This is a synthetic quality proxy, not a phone-capture sample. Combined v5 selection weights regional minimum-eigenvalue gain by frozen Full utility and the candidate's rigid epipolar residual. The true neural oracles are selected by target scan RMSE and are evaluation-only.

| Regime | Model | Policy | Whole RMSE mm [95% CI] | Nose RMSE mm [95% CI] | Dense surface RMSE mm [95% CI] | Tip error mm [95% CI] | baryRef APE % [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|
{chr(10).join(summary_rows)}

Combined minus max-yaw paired whole-face RMSE (negative favors combined):

| Regime | Model | Delta mm | Paired 95% CI |
|---|---|---:|---:|
{chr(10).join(paired_rows)}

Selected corrupted candidates in the heterogeneous regime:

| Regime | Model | Policy | Corrupted selections |
|---|---|---|---:|
{chr(10).join(corruption_rows)}

For v5 Full, combined selected **{combined_corrupt}/11** corrupted candidates and max-yaw selected **{yaw_corrupt}/11**. In the heterogeneous regime, combined minus max-yaw whole-face RMSE is **{stage1_delta['meanDelta']:+.3f} mm** (paired 95% CI **[{stage1_delta['bootstrap95Ci'][0]:+.3f}, {stage1_delta['bootstrap95Ci'][1]:+.3f}]**) for Stage1 and **{full_delta['meanDelta']:+.3f} mm** (**[{full_delta['bootstrap95Ci'][0]:+.3f}, {full_delta['bootstrap95Ci'][1]:+.3f}]**) for Full. Neither interval is wholly below zero; the quality-aware policy avoids flagged corruptions, but this run does not demonstrate a statistically clear whole-face win over yaw spread.

![Exact CGF-v5 active-view results](active_nbv_v5_exact.svg)

Full candidate scores, exact replay inputs and meshes, policy metrics, paired intervals, and split notes are saved in `active_nbv_v5_exact_replay.json`, `v5_exact_nbv_fuseshape_input.json`, and `v5_exact_nbv_fuseshape_replay.f32`.

"""
    latex = "% Requires \\usepackage{booktabs}; tables are intentionally explicit about unavailable analyses.\n" + table1 + "\n" + table2 + "\n" + table3
    (OUT / "results_table.tex").write_text(latex, encoding="utf-8")
    region_table = "| Region | Before ICP mm [95% CI] | After ICP mm [95% CI] |\n|---|---:|---:|\n"
    for region, metrics in dense["regionPointToSurface"].items():
        before_ci, after_ci = metrics["beforeIcpBootstrap95CiMm"], metrics["afterIcpBootstrap95CiMm"]
        region_table += f"| {region} | {metrics['beforeIcpMeanMm']:.3f} [{before_ci[0]:.3f}, {before_ci[1]:.3f}] | {metrics['afterIcpMeanMm']:.3f} [{after_ci[0]:.3f}, {after_ci[1]:.3f}] |\n"
    nbv_table = "| Policy | Whole RMSE mm | Nose RMSE mm | Tip error mm | Bary ratio APE % |\n|---|---:|---:|---:|---:|\n"
    for policy, display in (("active_regional_gain", "Active geometry"), ("active_learned_utility", "Active + learned utility"), ("random", "Random"), ("max_yaw_spread", "Yaw spread"), ("oracle_geometry", "GT oracle")):
        items = [nbv_reconstruction["summary"][policy][metric] for metric in ("wholeFaceRmseMm", "noseRmseMm", "tipProjectionErrorMm", "baryRefMapePercent")]
        cells = [f"{item['mean']:.3f} [{item['bootstrap95Ci'][0]:.3f}, {item['bootstrap95Ci'][1]:.3f}]" for item in items]
        nbv_table += f"| {display} | " + " | ".join(cells) + " |\n"
    nbv_delta_table = "| Paired contrast (learned minus reference) | Whole RMSE mm | Nose RMSE mm | Tip error mm | Bary ratio APE % |\n|---|---:|---:|---:|---:|\n"
    for reference, display in (("active_regional_gain", "Geometry-only active"), ("random", "Random"), ("max_yaw_spread", "Yaw spread"), ("oracle_geometry", "GT oracle")):
        contrast = nbv_reconstruction["pairedComparisonsSecondMinusFirst"][f"{reference}_to_active_learned_utility"]
        cells = [f"{contrast[metric]['meanDelta']:.3f} [{contrast[metric]['bootstrap95Ci'][0]:.3f}, {contrast[metric]['bootstrap95Ci'][1]:.3f}]" for metric in ("wholeFaceRmseMm", "noseRmseMm", "tipProjectionErrorMm", "baryRefMapePercent")]
        nbv_delta_table += f"| Learned minus {display} | " + " | ".join(cells) + " |\n"
    neural_table = "| Policy | Whole RMSE mm | Nose RMSE mm | Tip error mm | Bary ratio APE % |\n|---|---:|---:|---:|---:|\n"
    for policy, display in (("active_regional_gain", "Active geometry"), ("active_learned_utility", "Active + learned utility"), ("random", "Random"), ("max_yaw_spread", "Yaw spread"), ("oracle_geometry", "DLT-selected oracle")):
        items = [neural_nbv["summary"][policy][metric] for metric in ("wholeFaceRmseMm", "noseRmseMm", "tipProjectionErrorMm", "baryRefMapePercent")]
        cells = [f"{item['mean']:.3f} [{item['bootstrap95Ci'][0]:.3f}, {item['bootstrap95Ci'][1]:.3f}]" for item in items]
        neural_table += f"| {display} | " + " | ".join(cells) + " |\n"
    neural_delta_table = "| Paired contrast (learned minus reference) | Whole RMSE mm | Nose RMSE mm | Tip error mm | Bary ratio APE % |\n|---|---:|---:|---:|---:|\n"
    for reference, display in (("active_regional_gain", "Geometry-only active"), ("random", "Random"), ("max_yaw_spread", "Yaw spread"), ("oracle_geometry", "DLT-selected oracle")):
        contrast = neural_nbv["pairedContrastsSecondMinusFirst"][f"{reference}_to_active_learned_utility"]
        cells = [f"{contrast[metric]['meanDelta']:.3f} [{contrast[metric]['bootstrap95Ci'][0]:.3f}, {contrast[metric]['bootstrap95Ci'][1]:.3f}]" for metric in ("wholeFaceRmseMm", "noseRmseMm", "tipProjectionErrorMm", "baryRefMapePercent")]
        neural_delta_table += f"| Learned minus {display} | " + " | ".join(cells) + " |\n"
    rank_rows = []
    for label, metrics, intervals in (
        ("CGF Stage 1 LOO vs subset-mean proxy Shapley, OOF n=232", oof_cgf.get("looVsSubsetMeanProxyShapleyRanks", oof_cgf.get("looVsExactShapleyRanks")), oof_cgf.get("looVsSubsetMeanProxyShapleyRankSubjectBootstrap95Ci", oof_cgf.get("looVsExactShapleyRankSubjectBootstrap95Ci"))),
        ("E3 Stage 1 LOO vs subset-mean proxy Shapley, OOF n=232", oof_e3.get("looVsSubsetMeanProxyShapleyRanks", oof_e3.get("looVsExactShapleyRanks")), oof_e3.get("looVsSubsetMeanProxyShapleyRankSubjectBootstrap95Ci", oof_e3.get("looVsExactShapleyRankSubjectBootstrap95Ci"))),
        ("CGF Stage 1 learned utility vs subset-mean proxy Shapley, OOF n=232", oof_cgf.get("learnedUtilityVsSubsetMeanProxyShapleyRanks", oof_cgf.get("learnedUtilityVsExactShapleyRanks")), oof_cgf.get("learnedUtilityVsSubsetMeanProxyShapleyRankSubjectBootstrap95Ci", oof_cgf.get("learnedUtilityVsExactShapleyRankSubjectBootstrap95Ci"))),
        ("E3 Stage 1 learned utility vs subset-mean proxy Shapley, OOF n=232", oof_e3.get("learnedUtilityVsSubsetMeanProxyShapleyRanks", oof_e3.get("learnedUtilityVsExactShapleyRanks")), oof_e3.get("learnedUtilityVsSubsetMeanProxyShapleyRankSubjectBootstrap95Ci", oof_e3.get("learnedUtilityVsExactShapleyRankSubjectBootstrap95Ci"))),
        ("Full checkpoint LOO vs subset-mean proxy Shapley, locked n=11", cgf_full["looMinusShapleyRank"], cgf_full["looMinusShapleyRankSubjectBootstrap95Ci"]),
        ("E3 checkpoint LOO vs subset-mean proxy Shapley, locked n=11", cgf_e3["looMinusShapleyRank"], cgf_e3["looMinusShapleyRankSubjectBootstrap95Ci"]),
    ):
        rank_rows.append(f"| {label} | {metrics['spearman']:.3f} [{intervals['spearman'][0]:.3f}, {intervals['spearman'][1]:.3f}] | {metrics['pearson']:.3f} | {metrics['signAccuracy']:.1%} | {metrics['pairwiseAccuracy']:.1%} |")
    rank_table = "| Comparison | Spearman [subject-bootstrap 95% CI] | Pearson | Sign accuracy | Pairwise accuracy |\n|---|---:|---:|---:|---:|\n" + "\n".join(rank_rows) + "\n"
    tangent_sliding_section = ""
    if tangent_sliding:
        association = tangent_sliding["association"]
        sheet_tpl = association["stage1SheetTangentVsTemplateSheetTangent"]
        sheet_scale = association["stage1SheetTangentVsTemplateAnchorScale"]
        sheet_ridge = association["stage1SheetTangentVsStage1RidgeNormal"]
        tangent_sliding_section = f"""## Tangent displacement and template sliding

On {tangent_sliding['subjects']} subjects (232 strict OOF plus 11 locked), Stage-1 interior-sheet tangent MSE correlates with the canonical template's scan-measured interior-sheet tangent MSE: Pearson **{sheet_tpl['pearson']:.3f}** [{sheet_tpl['pairedSubjectBootstrap95Ci']['pearson'][0]:.3f}, {sheet_tpl['pairedSubjectBootstrap95Ci']['pearson'][1]:.3f}], Spearman **{sheet_tpl['spearman']:.3f}** [{sheet_tpl['pairedSubjectBootstrap95Ci']['spearman'][0]:.3f}, {sheet_tpl['pairedSubjectBootstrap95Ci']['spearman'][1]:.3f}]. Correlation with the anchor-fitted template scale is weaker (Pearson **{sheet_scale['pearson']:.3f}** [{sheet_scale['pairedSubjectBootstrap95Ci']['pearson'][0]:.3f}, {sheet_scale['pairedSubjectBootstrap95Ci']['pearson'][1]:.3f}]); correlation with Stage-1 ridge normal MSE is near zero (Pearson **{sheet_ridge['pearson']:.3f}** [{sheet_ridge['pairedSubjectBootstrap95Ci']['pearson'][0]:.3f}, {sheet_ridge['pairedSubjectBootstrap95Ci']['pearson'][1]:.3f}]).

This supports a link between tangent error and interior-sheet mismatch after four-anchor alignment more than a link to ridge normal error. It does **not** establish scale sliding as the physical cause: the direct scale correlation is modest, and template tangent MSE is a scan-measured proxy. See `tangent_template_sliding_association.json` for per-subject values and paired 10,000-resample intervals.

"""
    exact_shapley_section = ""
    if b0_exact_shapley and v5_exact_shapley:
        b0 = b0_exact_shapley["train_oof"]
        v5s = v5_exact_shapley["train_oof"]
        exact_shapley_section = f"""### Same-operator exact `fuseShape` coalition replay

To isolate the subset-mean and operator confounds, all 31 nonempty coalitions were replayed through production `src/reconstruct/fusion.ts::fuseShape` for 232 OOF subjects plus 11 locked subjects. Full-context leave-one-out meshes also rerun `fuseShape` after dropping each view. The empty coalition uses the canonical template. OOF utility prediction is fold-held-out; the locked utility predictor is fit only on the 232 training subjects.

For exact B0, OOF LOO versus full 31-subset Shapley is Spearman **{b0['exactB0LooVsShapley']['spearman']:.3f}** [{b0['exactB0LooVsShapleyPairedSubjectBootstrap95Ci']['spearman'][0]:.3f}, {b0['exactB0LooVsShapleyPairedSubjectBootstrap95Ci']['spearman'][1]:.3f}], Pearson **{b0['exactB0LooVsShapley']['pearson']:.3f}**, sign accuracy **{b0['exactB0LooVsShapley']['signAccuracy']:.1%}**, and pairwise accuracy **{b0['exactB0LooVsShapley']['pairwiseAccuracy']:.1%}**. Fold-trained Ridge `u_hat` versus exact Shapley is Spearman **{b0['foldTrainedRidgeUhatVsExactShapley']['spearman']:.3f}** [{b0['foldTrainedRidgeUhatVsExactShapleyPairedSubjectBootstrap95Ci']['spearman'][0]:.3f}, {b0['foldTrainedRidgeUhatVsExactShapleyPairedSubjectBootstrap95Ci']['spearman'][1]:.3f}]. Stereo-valid truncated Shapley (added coalition sizes 3, 4, 5) versus full exact Shapley is Spearman **{b0['stereoValidTruncatedVsFull']['spearman']:.3f}** [{b0['stereoValidTruncatedVsFullPairedSubjectBootstrap95Ci']['spearman'][0]:.3f}, {b0['stereoValidTruncatedVsFullPairedSubjectBootstrap95Ci']['spearman'][1]:.3f}].

The exact B0 Ridge predictor's sign agreement is **{b0['foldTrainedRidgeUhatVsExactShapley']['signAccuracy']:.1%}**, equivalent to **{1-b0['foldTrainedRidgeUhatVsExactShapley']['signAccuracy']:.1%}** view-region sign flips. v5 Stage1 `U_aniso` sign agreement is **{v5s['uAnisoVsExactShapley']['signAccuracy']:.1%}**, or **{1-v5s['uAnisoVsExactShapley']['signAccuracy']:.1%}** sign flips. These are exact Shapley versus utility-head sign disagreements, not a causal isolation of backbone versus operator.

For newly trained, fold-isolated CGF-v5 Stage1 with exact `fuseShape` baselines and exact leave-one-out contexts, OOF LOO versus full Shapley is Spearman **{v5s['looVsExactShapley']['spearman']:.3f}** [{v5s['looVsExactShapleyPairedSubjectBootstrap95Ci']['spearman'][0]:.3f}, {v5s['looVsExactShapleyPairedSubjectBootstrap95Ci']['spearman'][1]:.3f}], Pearson **{v5s['looVsExactShapley']['pearson']:.3f}**, sign accuracy **{v5s['looVsExactShapley']['signAccuracy']:.1%}**, and pairwise accuracy **{v5s['looVsExactShapley']['pairwiseAccuracy']:.1%}**. Bilevel `U_aniso` versus exact Shapley is Spearman **{v5s['uAnisoVsExactShapley']['spearman']:.3f}** [{v5s['uAnisoVsExactShapleyPairedSubjectBootstrap95Ci']['spearman'][0]:.3f}, {v5s['uAnisoVsExactShapleyPairedSubjectBootstrap95Ci']['spearman'][1]:.3f}]. This exact-input fold study reports zero topology flips and peak GPU allocation **{v5_exact_shapley['peakCudaAllocatedMiB']:.1f} MiB**. It is a research fold model retrained with exact inputs, not the saved Agent 1 checkpoint.

"""
    if saved_v5_locked_shapley:
        saved = saved_v5_locked_shapley
        exact_shapley_section += f"""### Frozen Agent 1 v5 Stage1 on exact locked coalitions

The saved Agent 1 checkpoint was also evaluated on the 11 locked subjects using all 31 exact production `fuseShape` coalitions and exact leave-one-out meshes. It is not scored on OOF identities because the saved checkpoint was trained on them. Frozen checkpoint LOO versus exact Shapley is Spearman **{saved['looVsExactShapley']['spearman']:.3f}** [{saved['looVsExactShapleyPairedSubjectBootstrap95Ci']['spearman'][0]:.3f}, {saved['looVsExactShapleyPairedSubjectBootstrap95Ci']['spearman'][1]:.3f}], Pearson **{saved['looVsExactShapley']['pearson']:.3f}**, sign accuracy **{saved['looVsExactShapley']['signAccuracy']:.1%}**, and pairwise accuracy **{saved['looVsExactShapley']['pairwiseAccuracy']:.1%}**. Frozen `U_aniso` versus exact Shapley is Spearman **{saved['uAnisoVsExactShapley']['spearman']:.3f}** [{saved['uAnisoVsExactShapleyPairedSubjectBootstrap95Ci']['spearman'][0]:.3f}, {saved['uAnisoVsExactShapleyPairedSubjectBootstrap95Ci']['spearman'][1]:.3f}]. Stereo-valid truncated versus full exact Shapley is Spearman **{saved['stereoValidTruncatedVsFull']['spearman']:.3f}** [{saved['stereoValidTruncatedVsFullPairedSubjectBootstrap95Ci']['spearman'][0]:.3f}, {saved['stereoValidTruncatedVsFullPairedSubjectBootstrap95Ci']['spearman'][1]:.3f}]. It had zero topology flips, additivity residual at numerical precision, and peak CUDA memory **{saved['peakCudaAllocatedMiB']:.1f} MiB**.

"""
    chordal_section = ""
    if chordal_baryref:
        co = chordal_baryref["train_oof"]
        cl = chordal_baryref["locked_validation"]
        transfer_oof = chordal_baryref["mappedAnchorTransfer"]["train_oof"]
        transfer_locked = chordal_baryref["mappedAnchorTransfer"]["locked_validation"]
        chordal_section = f"""## Ratio target transfer and detached baryRef

Holding the same B0 `fuseShape` predictions fixed, direct scan reference-ratio APE is **{cl['meanApePercent']['directScan']:.3f}%** on the 11 locked subjects, while mapped-468 target-ratio APE is **{cl['meanApePercent']['mapped468']:.3f}%**. The paired direct-minus-mapped change is **{cl['pairedContrastsPp']['directMinusMapped']['mean']:.3f} pp** (10,000-resample 95% CI **[{cl['pairedContrastsPp']['directMinusMapped']['ci95'][0]:.3f}, {cl['pairedContrastsPp']['directMinusMapped']['ci95'][1]:.3f}]**). On 232 OOF subjects the values are **{co['meanApePercent']['directScan']:.3f}%** and **{co['meanApePercent']['mapped468']:.3f}%**, delta **{co['pairedContrastsPp']['directMinusMapped']['mean']:.3f} pp** [{co['pairedContrastsPp']['directMinusMapped']['ci95'][0]:.3f}, {co['pairedContrastsPp']['directMinusMapped']['ci95'][1]:.3f}]. This reproduces the 14.950% versus 7.176% locked-set comparison. The entire paired score difference is the exact effect of changing target definitions while holding each prediction fixed; mapped-target APE is lower for **{cl['targetSwapDirectionCounts']['subjectsMappedTargetHasLowerApe']}/{cl['subjects']}** locked subjects and **{co['targetSwapDirectionCounts']['subjectsMappedTargetHasLowerApe']}/{co['subjects']}** OOF subjects. Mean signed relative error is **{cl['signedRelativeErrorPercent']['directScanMean']:.3f}%** versus **{cl['signedRelativeErrorPercent']['mapped468Mean']:.3f}%** on locked subjects.

The mapped target ratio itself differs from the registered scan ratio by **{transfer_oof['ratioShiftPercent']['mean']:.3f}%** on OOF subjects [{transfer_oof['ratioShiftPercent']['ci95'][0]:.3f}, {transfer_oof['ratioShiftPercent']['ci95'][1]:.3f}], with mean mapped-minus-scan alar-width shift **{transfer_oof['alarWidthMappedMinusScanMm']['mean']:.3f} mm** and ICD shift **{transfer_oof['icdMappedMinusScanMm']['mean']:.3f} mm**. On locked subjects those are **{transfer_locked['ratioShiftPercent']['mean']:.3f}%**, **{transfer_locked['alarWidthMappedMinusScanMm']['mean']:.3f} mm**, and **{transfer_locked['icdMappedMinusScanMm']['mean']:.3f} mm**. These endpoint changes document deterministic target mapping; APE uses an absolute value, so its difference is not an additive decomposition of reconstruction error.

With a detached baryRef readout fitted only on OOF training folds, B0 OOF direct-scan APE is **{co['meanApePercent']['trainOnlyBaryRef']:.3f}%**; the paired direct-minus-baryRef delta is **{co['pairedContrastsPp']['directMinusBaryRef']['mean']:.3f} pp** [{co['pairedContrastsPp']['directMinusBaryRef']['ci95'][0]:.3f}, {co['pairedContrastsPp']['directMinusBaryRef']['ci95'][1]:.3f}]. The readout is fitted on all 232 training subjects for the locked evaluation: locked baryRef APE is **{cl['meanApePercent']['trainOnlyBaryRef']:.3f}%**, and direct-minus-baryRef is **{cl['pairedContrastsPp']['directMinusBaryRef']['mean']:.3f} pp** [{cl['pairedContrastsPp']['directMinusBaryRef']['ci95'][0]:.3f}, {cl['pairedContrastsPp']['directMinusBaryRef']['ci95'][1]:.3f}]. This B0-specific detached readout does not close the target-definition gap. Full per-subject estimates are in `b0_chordal_baryref_analysis.json`.

"""
    full_k3 = corruption["summary"]["CGF-v3-Full"]["3"]["wholeRmseMm"] if corruption else None
    report = f"""# Face Studio CGF-Net paper studies

## Scope and evidence

This report joins the saved subject-disjoint CGF-Net v3 results with the new five-view Shapley, dense-scan, and active-capture analyses. All research numbers below are conditional on the cohorts and protocols named here.

## CGF-Net v3 reconstruction

Five-fold subject-disjoint RealDenseFace evaluation (n=232) reports whole-face RMSE **{full_cv['wholeRmseMm']:.3f} mm**, nose RMSE **{full_cv['noseRmseMm']:.3f} mm**, direct reference-ratio MAPE **{full_cv['refRatioMapePercent']:.3f}%**, mapped-target ratio MAPE **{full_cv['targetRatioMapePercent']:.3f}%**, tip-projection slope **{full_cv['tipProjSlope']:.3f}**, and alar-width slope **{full_cv['alarSlope']:.3f}**. The locked validation set (n=11) reports whole-face RMSE **{full_val['wholeRmseMm']:.3f} mm**, nose RMSE **{full_val['noseRmseMm']:.3f} mm**, and {full_val['totalTopologyFlips']} topology flips. This is internal benchmark evidence, not a real-phone clinical accuracy claim.

![Whole-face and nose RMSE comparison](rmse_comparison.svg)

![Nasal tip and alar width calibration slopes](calibration_slopes.svg)

The aggregate method-slope figure above summarizes the existing five-fold Full-model results. This subject scatter uses the saved 232 out-of-fold **Stage 1** five-view predictions; slopes are predicted versus scan with 10,000-resample subject bootstrap intervals. It is a separate estimator and should not be conflated with the Full-model aggregate slopes.

![Out-of-fold Stage 1 predicted versus scan calibration](calibration_scatter_oof_stage1.svg)

Nasal-tip projection slope: **{calibration_scatter['tipProjectionMm']['slope']:.3f}** [{calibration_scatter['tipProjectionMm']['subjectBootstrap95Ci'][0]:.3f}, {calibration_scatter['tipProjectionMm']['subjectBootstrap95Ci'][1]:.3f}]. Alar-width slope: **{calibration_scatter['alarWidthMm']['slope']:.3f}** [{calibration_scatter['alarWidthMm']['subjectBootstrap95Ci'][0]:.3f}, {calibration_scatter['alarWidthMm']['subjectBootstrap95Ci'][1]:.3f}].

The separate v5 subject-level calibration figure includes both fold-held-out Stage1 and Full prediction exports:

![CGF-Net v5 Stage1 and Full OOF calibration scatter](v5_calibration_scatter_oof.svg)

For v5 Stage1, tip and alar slopes are **{v5_calibration_results['CGF-v5-Stage1']['tipProjectionMm']['slope']:.3f}** [{v5_calibration_results['CGF-v5-Stage1']['tipProjectionMm']['subjectBootstrap95Ci'][0]:.3f}, {v5_calibration_results['CGF-v5-Stage1']['tipProjectionMm']['subjectBootstrap95Ci'][1]:.3f}] and **{v5_calibration_results['CGF-v5-Stage1']['alarWidthMm']['slope']:.3f}** [{v5_calibration_results['CGF-v5-Stage1']['alarWidthMm']['subjectBootstrap95Ci'][0]:.3f}, {v5_calibration_results['CGF-v5-Stage1']['alarWidthMm']['subjectBootstrap95Ci'][1]:.3f}]. For v5 Full they are **{v5_calibration_results['CGF-v5-Full']['tipProjectionMm']['slope']:.3f}** [{v5_calibration_results['CGF-v5-Full']['tipProjectionMm']['subjectBootstrap95Ci'][0]:.3f}, {v5_calibration_results['CGF-v5-Full']['tipProjectionMm']['subjectBootstrap95Ci'][1]:.3f}] and **{v5_calibration_results['CGF-v5-Full']['alarWidthMm']['slope']:.3f}** [{v5_calibration_results['CGF-v5-Full']['alarWidthMm']['subjectBootstrap95Ci'][0]:.3f}, {v5_calibration_results['CGF-v5-Full']['alarWidthMm']['subjectBootstrap95Ci'][1]:.3f}].

On the same saved 232 OOF Stage 1 predictions, direct scan reference-ratio MAPE is **{ratio_gap_oof['directScanRefRatioMapePercent']:.2f}%** and mapped-target ratio MAPE is **{ratio_gap_oof['mapped468TargetRatioMapePercent']:.2f}%**. Their paired difference is **{ratio_gap_oof['directMinusMappedMapePp']:.2f} percentage points** (95% subject-bootstrap CI **[{ratio_gap_oof['pairedSubjectBootstrap95CiPp'][0]:.2f}, {ratio_gap_oof['pairedSubjectBootstrap95CiPp'][1]:.2f}]**). This isolates target-definition sensitivity on identical predictions. It does not assign the difference to chordal inset or establish the direct-scan versus detached-baryRef gap.

## CGF-Net v5 aggregate results

{v5_rows}

![CGF-Net v5 OOF calibration slopes](v5_calibration_slopes.svg)

The checkpoint summary is aggregate-only (peak reported VRAM {v5['peakVramMb']:.1f} MiB), but strict fold-held-out v5/v5.1 prediction exports and exact continuous-surface scans are now evaluated separately below. The v5 corruption stress figure still uses aggregate scores and has no subject-paired intervals.

The frozen v5 checkpoints were separately replayed on the **11 available locked subjects** and scored against the continuous registered scan triangles. Mean pre-ICP distance is **{v5_scan['methods']['B0']['meanMm']:.3f} mm** for B0, **{v5_scan['methods']['CGF-v5-Stage1']['meanMm']:.3f} mm** for Stage 1, **{v5_scan['methods']['CGF-v5-E3-Control']['meanMm']:.3f} mm** for E3-Control, and **{v5_scan['methods']['CGF-v5-Full']['meanMm']:.3f} mm** for Full. Full minus B0 is **{v5_scan['contrasts']['CGF-v5-Full_minus_B0']['meanDeltaMm']:.3f} mm** (paired 95% CI **[{v5_scan['contrasts']['CGF-v5-Full_minus_B0']['subjectBootstrap95CiMm'][0]:.3f}, {v5_scan['contrasts']['CGF-v5-Full_minus_B0']['subjectBootstrap95CiMm'][1]:.3f}]**). Full minus E3-Control is **{v5_scan['contrasts']['CGF-v5-Full_minus_CGF-v5-E3-Control']['meanDeltaMm']:.3f} mm** (CI **[{v5_scan['contrasts']['CGF-v5-Full_minus_CGF-v5-E3-Control']['subjectBootstrap95CiMm'][0]:.3f}, {v5_scan['contrasts']['CGF-v5-Full_minus_CGF-v5-E3-Control']['subjectBootstrap95CiMm'][1]:.3f}]**). These are locked-set results.

## Strict OOF continuous-scan surface results

Each method is measured against the registered continuous surface with 10,000 subject-bootstrap resamples. The evaluator uses exact point-to-triangle distances for all 468 output points before and after rigid upper-face ICP. All model OOF exports are strictly fold-held-out. CGF-v3 Full has pre-ICP mean **2.593 mm** [2.492, 2.699] and post-ICP mean **2.691 mm** [2.573, 2.814]. Paired with B0, its mean delta is **-3.222 mm** [-3.317, -3.128] pre-ICP and **-2.674 mm** [-2.944, -2.408] post-ICP.

{oof_surface_table}

Paired 10,000-resample subject bootstrap contrasts use identical held-out subjects; negative deltas indicate lower distance for the candidate.

{v5_oof_paired_table}

For CGF-v5.1 Full, direct scan reference-ratio MAPE is **{v51_ratio_gap['splitSummary']['train_oof']['directScanRefRatioMapePercent']:.3f}%** and mapped-468 target MAPE is **{v51_ratio_gap['splitSummary']['train_oof']['mapped468TargetRatioMapePercent']:.3f}%** on the same 232 OOF predictions. Their paired difference is **{v51_ratio_gap['splitSummary']['train_oof']['directMinusMappedMapePp']:.3f} pp** (95% CI **[{v51_ratio_gap['splitSummary']['train_oof']['pairedSubjectBootstrap95CiPp'][0]:.3f}, {v51_ratio_gap['splitSummary']['train_oof']['pairedSubjectBootstrap95CiPp'][1]:.3f}]**). The 11 locked subjects give **{v51_ratio_gap['splitSummary']['locked_validation']['directScanRefRatioMapePercent']:.3f}%** versus **{v51_ratio_gap['splitSummary']['locked_validation']['mapped468TargetRatioMapePercent']:.3f}%**, gap **{v51_ratio_gap['splitSummary']['locked_validation']['directMinusMappedMapePp']:.3f} pp**. These are target-definition comparisons on identical predictions; they do not prove chordal inset is the sole physical cause.
Post-ICP paired deltas are **{v5_scan['contrasts']['CGF-v5-Full_minus_B0']['upperFaceIcpPointToSurfaceMeanMm']['meanDeltaMm']:.3f} mm** versus B0 (95% CI **[{v5_scan['contrasts']['CGF-v5-Full_minus_B0']['upperFaceIcpPointToSurfaceMeanMm']['subjectBootstrap95CiMm'][0]:.3f}, {v5_scan['contrasts']['CGF-v5-Full_minus_B0']['upperFaceIcpPointToSurfaceMeanMm']['subjectBootstrap95CiMm'][1]:.3f}]**) and **{v5_scan['contrasts']['CGF-v5-Full_minus_CGF-v5-E3-Control']['upperFaceIcpPointToSurfaceMeanMm']['meanDeltaMm']:.3f} mm** versus E3-Control (CI **[{v5_scan['contrasts']['CGF-v5-Full_minus_CGF-v5-E3-Control']['upperFaceIcpPointToSurfaceMeanMm']['subjectBootstrap95CiMm'][0]:.3f}, {v5_scan['contrasts']['CGF-v5-Full_minus_CGF-v5-E3-Control']['upperFaceIcpPointToSurfaceMeanMm']['subjectBootstrap95CiMm'][1]:.3f}]**).

![CGF-Net v5 aggregate corruption stress](v5_corruption_aggregate.svg)

## Coalition Shapley attribution

All 31 non-empty subsets of five cached views were evaluated for each subject and region in a visibility-weighted averaging proxy game. Full-context leave-one-out versus proxy Shapley Spearman is **{train['spearman']:.3f}** on OOF training subjects and **{val['spearman']:.3f}** on the locked set. It does not support a claim that LOO preserves more than 90% of Shapley rank structure. These are exact Shapley values for the proxy coalition values, not for `fuseShape`.

The frozen v3 Full and E3 checkpoints were also evaluated on all 31 subsets of the 11 locked-validation cases. Their utility encoders and Stage 1 fusion were rerun for each subset. Learned utility versus exact subset Shapley rank agreement is Spearman **{cgf_full['learnedUtilityVsShapleyRank']['spearman']:.3f}** for Full and **{cgf_e3['learnedUtilityVsShapleyRank']['spearman']:.3f}** for E3. Subset baselines use the mean selected-view mesh, and Stage 2 is omitted because it was trained with five-view parallax features. These are Stage 1 locked-set results.

The fold-isolated Stage 1 study trains CGF and E3 on four subject folds and evaluates all 31 coalitions on the fifth, covering **{oof_shapley['uniqueSubjects'] if oof_shapley else 'not yet computed'}** unique identities. The coalition input mesh is the mean of cached selected-view meshes; this is a subset-mean proxy and is not production `fuseShape`. Maximum Shapley additivity error is **{oof_cgf['maxAdditivityErrorMm']:.2e} mm** for CGF. LOO versus exact Shapley for this proxy game is Spearman **{oof_cgf.get('looVsSubsetMeanProxyShapleyRanks', oof_cgf.get('looVsExactShapleyRanks'))['spearman']:.3f}**, Pearson **{oof_cgf.get('looVsSubsetMeanProxyShapleyRanks', oof_cgf.get('looVsExactShapleyRanks'))['pearson']:.3f}**, pairwise accuracy **{oof_cgf.get('looVsSubsetMeanProxyShapleyRanks', oof_cgf.get('looVsExactShapleyRanks'))['pairwiseAccuracy']:.1%}**. E3 gives Spearman **{oof_e3.get('looVsSubsetMeanProxyShapleyRanks', oof_e3.get('looVsExactShapleyRanks'))['spearman']:.3f}** and pairwise accuracy **{oof_e3.get('looVsSubsetMeanProxyShapleyRanks', oof_e3.get('looVsExactShapleyRanks'))['pairwiseAccuracy']:.1%}**. This does not support the requested >90% rank-structure claim. Learned utility versus this proxy Shapley is Spearman **{oof_cgf.get('learnedUtilityVsSubsetMeanProxyShapleyRanks', oof_cgf.get('learnedUtilityVsExactShapleyRanks'))['spearman']:.3f}** for CGF and **{oof_e3.get('learnedUtilityVsSubsetMeanProxyShapleyRanks', oof_e3.get('learnedUtilityVsExactShapleyRanks'))['spearman']:.3f}** for E3. The comparison is 31 coalition evaluations versus five LOO evaluations per subject (6.2x fewer subset evaluations for LOO).

The rank intervals below resample subjects as paired observations and recompute the 40 view-region mean scores before ranking (10,000 replicates for each cohort):

{rank_table}

{exact_shapley_section.rstrip()}

Cardinality-stratified marginal rank correlations against full Shapley were computed from the saved OOF coalition values. For CGF, Spearman is {oof_cgf['cardinalityMarginalAgreement']['1']['rankAgreementVsFullShapley']['spearman']:.3f}, {oof_cgf['cardinalityMarginalAgreement']['2']['rankAgreementVsFullShapley']['spearman']:.3f}, {oof_cgf['cardinalityMarginalAgreement']['3']['rankAgreementVsFullShapley']['spearman']:.3f}, and {oof_cgf['cardinalityMarginalAgreement']['4']['rankAgreementVsFullShapley']['spearman']:.3f} for marginal coalition sizes 1–4, respectively. Stereo-valid truncated Shapley using added-view coalition sizes 3–5 has Spearman {oof_cgf['stereoValidTruncatedShapley']['rankAgreementVsFullShapley']['spearman']:.3f} with subject-bootstrap 95% CI [{oof_cgf['stereoValidTruncatedShapley']['subjectBootstrap95CiVsFullShapley']['spearman'][0]:.3f}, {oof_cgf['stereoValidTruncatedShapley']['subjectBootstrap95CiVsFullShapley']['spearman'][1]:.3f}]. The corresponding E3 truncated Spearman is {oof_e3['stereoValidTruncatedShapley']['rankAgreementVsFullShapley']['spearman']:.3f}.

![Cardinality-stratified Shapley rank agreement](shapley_cardinality.svg)

![Exact out-of-fold Shapley by yaw and pitch](shapley_yaw_pitch.svg)

![Learned out-of-fold utility by yaw and pitch](learned_utility_yaw_pitch.svg)

![Regional Shapley heatmap](shapley_heatmap.svg)

This figure is a five-view by eight-region attribution heatmap. The staged cache has no yaw/pitch-resolved utility values, so it does not satisfy the requested yaw-pitch heatmap diagnostic.

## Dense registered scan surface

The historical `dense_scan_surface.json` covers **{len(dense['subjects'])}** locked subjects. Mean point-to-triangle distance is **{dense['subjectMeanPointToSurfaceMm']:.3f} mm** before ICP and **{dense['upperFaceIcpSubjectMeanPointToSurfaceMm']:.3f} mm** after rigid upper-face ICP; peak CUDA allocation was **{dense['peakCudaAllocatedMiB']:.1f} MiB**. The current full-cohort model results and matched-subject contrasts are in Table 1 and `dense_scan_all_model_paired_comparisons.json`; they cover B0, v3 Full, v5 Full/E3-Control, and v5.1 Full/E3-Control on OOF n=232 and locked n=11. The point-to-triangle algorithm searches all registered FLAME triangles after four-anchor similarity initialization.

Paired whole-face dense-surface deltas (candidate minus comparator; negative is lower error):

{paired_dense_table}

Paired held-out 468-point RMSE and ratio-APE contrasts:

{paired_prediction_markdown}

Paired regional deltas for all eight regions, before and after ICP:

{paired_region_table}

{region_table}

Across subjects, mean normal displacement RMSE is **{dense['normalTangentDecomposition']['meanNormalRmseMm']:.3f} mm** and mean tangent displacement RMSE is **{dense['normalTangentDecomposition']['meanTangentRmseMm']:.3f} mm**. The pooled normal squared-energy share is **{dense['normalTangentDecomposition']['pooledNormalSquaredFraction']:.1%}**, paired subject-bootstrap 95% CI **[{dense['normalTangentDecomposition']['pooledNormalSquaredFractionBootstrap95Ci'][0]:.1%}, {dense['normalTangentDecomposition']['pooledNormalSquaredFractionBootstrap95Ci'][1]:.1%}]**. This decomposes the current depth-4 prediction's residual from its closest scan-surface point along the nearest triangle normal. It does not decompose mapped FLAME 468 minus Stage1, and it is not an independently observed biological geometry error estimate.

The requested mapped-FLAME-to-Stage1 decomposition is now computed separately. The 468 canonical UV points were barycentrically mapped to the registered 5,023-vertex surface, resolving overlapping UV triangles against the canonical projected face under the four scan anchors. The selected mapping's four anchor points match the independent references with **{stage1_decomp['uvMappingValidation']['scanAnchorErrorMmMean']:.2f} mm** mean error and **{stage1_decomp['uvMappingValidation']['scanAnchorErrorMmMax']:.2f} mm** maximum error. Across {stage1_decomp['summary']['all']['subjects']} subjects (232 OOF train and 11 locked validation), the pooled squared displacement share along local surface normals is **{stage1_decomp['summary']['all']['pooledNormalSquaredFraction']:.1%}**, paired subject-bootstrap 95% CI **[{stage1_decomp['summary']['all']['pooledNormalSquaredFractionBootstrap95Ci'][0]:.1%}, {stage1_decomp['summary']['all']['pooledNormalSquaredFractionBootstrap95Ci'][1]:.1%}]**. The tangent-sliding share is **{1-stage1_decomp['summary']['all']['pooledNormalSquaredFraction']:.1%}**, CI **[{1-stage1_decomp['summary']['all']['pooledNormalSquaredFractionBootstrap95Ci'][1]:.1%}, {1-stage1_decomp['summary']['all']['pooledNormalSquaredFractionBootstrap95Ci'][0]:.1%}]**. Mean per-subject normal RMSE is **{stage1_decomp['summary']['all']['meanNormalRmseMm']:.2f} mm** and tangent-sliding RMSE is **{stage1_decomp['summary']['all']['meanTangentRmseMm']:.2f} mm**. This is the mapped scan minus full-view Stage1 prediction after four-anchor similarity alignment; train predictions are out-of-fold.

![Mapped scan and Stage1 normal/tangent decomposition](stage1_scan_decomposition.svg)

## Active fifth-view capture

The staged 24-camera manifest provides calibrated camera poses for 13 validation identities. MediaPipe detects faces in {detected_count}/{candidate_count} candidate images, with {min(subject_detection_counts)} to {max(subject_detection_counts)} detections per identity. Exact `source_subject` comparison finds **{len(split_audit['crossSplitSourceIdentityOverlap']) if split_audit else 'unverified'}** overlaps with the official training manifest. Subjects 3 and 4 have candidate detector rows but are absent from both the prior-surface prediction export and validation geometric cache, leaving 11 replay targets. The available artifacts do not record why those exports omitted them. The TypeScript UI helper consumes four canonical camera rays, regional landmark visibility, and optional frozen-model utility predictions; its six isolated Vitest tests include a measured 2 ms average-call budget.

Calibrated DLT triangulation was added using detected normalized 2D landmarks and per-camera intrinsics/extrinsics. It scored 11 validation subjects, using detector-valid candidate cameras ({min(r['eligibleCandidateCount'] for r in nbv_reconstruction['rows'])} to {max(r['eligibleCandidateCount'] for r in nbv_reconstruction['rows'])} fifth-view candidates per subject). Each prediction is similarity-aligned on four upper-face anchors before scoring. Both active policies use target-free camera-ray convergence for the face center and regional tangent-plane ray-precision gain; the learned variant weights this gain by regional visibility and a frozen train-only CGF-v3-Full encoder's predicted utility. Mean whole-face RMSE is {nbv_reconstruction['summary']['active_regional_gain']['wholeFaceRmseMm']['mean']:.3f} mm for geometry-only active, {nbv_reconstruction['summary']['active_learned_utility']['wholeFaceRmseMm']['mean']:.3f} mm for learned-utility active, {nbv_reconstruction['summary']['random']['wholeFaceRmseMm']['mean']:.3f} mm for random, {nbv_reconstruction['summary']['max_yaw_spread']['wholeFaceRmseMm']['mean']:.3f} mm for yaw spread, and {nbv_reconstruction['summary']['oracle_geometry']['wholeFaceRmseMm']['mean']:.3f} mm for the per-subject ground-truth oracle. Learned utility has numerically lower means than geometry-only active on all four metrics, but the paired intervals reach zero. Its whole-face RMSE is higher than random and yaw spread (paired intervals exclude zero); its tip error is lower than random but not yaw spread, while its ratio APE is lower than both. The oracle selects the lowest whole-face RMSE and is not a deployable policy.

{nbv_table}

The paired subject-bootstrap contrasts use the same 11 cases for both policies (positive means learned has higher error):

{nbv_delta_table}

![Active next-best-view reconstruction metrics](active_nbv_reconstruction.svg)

The per-method means and subject-bootstrap intervals for whole face, nose, tip, and barycentric reference-ratio APE are in `active_nbv_reconstruction.json`. The DLT evaluation uses the complete-detection subset and does not evaluate FaceStudio's neural five-view fusion output. Learned utility is from a frozen train-only encoder, but the triangulated DLT benchmark is still a geometry proxy rather than a learned FaceStudio reconstruction.

### Frozen neural fusion under the selected views

The same preselected five-view sets were then run through the saved `CGF-v3-Full` checkpoint, including its utility encoder, Stage 1 fusion, Stage 2 refiner, saved OOD gate, and topology guard. The checkpoint was frozen and no validation targets were used in input construction or policy selection. The neural predictions were aligned and scored on the same four anchors and locked target rows as the DLT comparison. All **{neural_nbv['subjects']}** subjects and **{len(neural_nbv['policies']) * neural_nbv['subjects']}** policy outputs had zero topology flips.

{neural_table.rstrip()}

Paired subject-bootstrap contrasts (learned minus reference; positive means learned has higher error):

{neural_delta_table}

![Frozen CGF-v3-Full neural NBV reconstruction metrics](active_nbv_neural_fusion.svg)

On neural whole-face RMSE, the learned-minus-random paired delta is **{neural_nbv['pairedContrastsSecondMinusFirst']['random_to_active_learned_utility']['wholeFaceRmseMm']['meanDelta']:.3f} mm** with paired 95% CI **[{neural_nbv['pairedContrastsSecondMinusFirst']['random_to_active_learned_utility']['wholeFaceRmseMm']['bootstrap95Ci'][0]:.3f}, {neural_nbv['pairedContrastsSecondMinusFirst']['random_to_active_learned_utility']['wholeFaceRmseMm']['bootstrap95Ci'][1]:.3f}] mm**. It does not show a whole-face improvement over yaw spread. The DLT-selected oracle is not a neural oracle; its fifth view was selected using DLT whole-face error and the scan target.

Input-side limitation: the original FaceStudio baseline and leave-one-out meshes are not cached for these new 24-camera five-view subsets. This run builds those inputs as the mean of the selected per-view MediaPipe meshes and uses their four-view means for leave-one-out contexts. The result exercises the frozen neural inference path, but the baseline-input approximation is a distribution shift from the original five-photo replay. Camera capture is also a calibrated multi-camera rig, not a phone capture.

For the local ray-precision inverse, let `A = sum_i P_i + lambda I`, `E=P_candidate`, and `H=A^(-1/2) E A^(-1/2)`. Then `(A+E)^(-1) = A^(-1) - A^(-1) E A^(-1) + R`; because `E` and `H` are PSD, `||R||_2 <= ||A^(-1)||_2 ||H||_2^2 / (1+||H||_2)`. On the active candidate for each of 11 subjects and eight regions, the bound held in **{matrix_bound['verifiedCases']}/{matrix_bound['regionSubjectCases']}** cases. Maximum measured remainder was **{matrix_bound['remainderSpectralNorm']['max']:.4f}**, against a maximum bound of **{matrix_bound['boundSpectralNorm']['max']:.4f}**; maximum remainder/bound ratio was **{matrix_bound['remainderToBoundRatio']['max']:.6f}**. These are spectral norms of the dimensionless precision inverse. The bound validates the first-order inverse approximation for these matrices; it does not imply a reconstruction gain or bound error in the minimum-eigenvalue NBV objective.

{exact_nbv_section.rstrip()}

## Corrupted-view degradation

The paired corruption study now covers **k=0,1,2,3** on the same 11 locked validation subjects. For each subject and k, one selected-view set and Gaussian perturbation (`sigma=0.8 cm`) is shared across all three methods. Each method/k cohort mean has a 10,000-resample subject bootstrap interval; deltas versus k=0 use paired subject resampling. At k=3, Full has whole-face RMSE **{full_k3['mean']:.3f} mm**, with CI **[{full_k3['bootstrap95Ci'][0]:.3f}, {full_k3['bootstrap95Ci'][1]:.3f}] mm** and paired delta from k=0 **{full_k3['deltaFromK0']:.3f} mm**, CI **[{full_k3['pairedDeltaBootstrap95Ci'][0]:.3f}, {full_k3['pairedDeltaBootstrap95Ci'][1]:.3f}] mm**. See `corruption_curve.json` for per-subject results and intervals. This paired run replaces the earlier unpaired external stress summary in the figure.

{tangent_sliding_section.rstrip()}

{chordal_section.rstrip()}

## External v3 diagnostics

{external_lines or '- External cohort rows require schema review before tabulation.'}

## Scope and remaining limitations

- Five-photo RealDenseFace MICA transfer is evaluated on all 13 subjects in `mica_v5_utility_transfer.json`; all 65 photo hashes map to calibrated manifest camera views. Each record contains alar right, alar left, inner eye right, and inner eye left in millimeters. Uniform fusion gives 12.048% direct-scan ratio MAPE and 1.830 mm similarity-aligned four-anchor RMSE. Frozen Stage1 weighting changes these by -0.038 pp (paired 95% CI [-0.341, 0.249]) and -0.030 mm ([-0.066, 0.001]); Full gives the same point deltas. Neither interval establishes improvement. For subjects 3 and 4, one missing extreme-view detection each was recovered using the same frozen MediaPipe task on the hash-verified image and a manifest bbox expanded by 15%; this detector fallback is recorded per view. The previous four-subject/two-photo audit describes a separate iBUG 3dMDLab cohort, not these RealDenseFace records.
- Strict five-fold subject-held-out prediction exports cover all 232 RealDenseFace OOF subjects for v3 Full, v5 Stage1/E3/Full and v5.1 Stage1/E3/Full. Frozen v3 Full is now also replayed and scored on all 11 locked subjects against the continuous registered scan surface; see the locked row in Table 1.
- Exact B0 and fold-isolated v5 Stage1 Shapley analyses are present above, along with the saved Agent 1 v5 Stage1 exact locked-coalition analysis. The older v3/E3 rows remain subset-mean proxy results and must not be read as exact operator attribution.
- Exact CGF-v5 fifth-view replay is computed on 11 locked subjects. Its heterogeneous proxy includes 0.8 cm-equivalent landmark jitter, far-side weight 0.15, and the existing +2.5 v5 feature shifts on indices 15/17/18. In the updated run, the v5 Full combined selector picked {combined_corrupt}/11 flagged candidates versus {yaw_corrupt}/11 for max-yaw. Combined-minus-yaw whole-face deltas are Stage1 {stage1_delta['meanDelta']:+.3f} mm [{stage1_delta['bootstrap95Ci'][0]:+.3f}, {stage1_delta['bootstrap95Ci'][1]:+.3f}] and Full {full_delta['meanDelta']:+.3f} mm [{full_delta['bootstrap95Ci'][0]:+.3f}, {full_delta['bootstrap95Ci'][1]:+.3f}]; neither establishes a whole-face win. The degradation remains synthetic.
- The paired corruption curve now covers k=0,1,2,3. The older stress block in the external v3 artifact still covers only k=0,1,2 and used independent corruption draws across methods.
- The 24-camera manifest contains 13 held-out validation identities, but subjects 3 and 4 lack cached five-view replay targets/predictions and are absent from the validation geometric cache. The source-identity audit verifies disjointness from the training manifest. Candidate detection coverage is 13–24 views per identity; the upstream omission reason is not recorded in inspected artifacts.
- Image detection and camera-ray feature extraction are not rerun per coalition. The fold-isolated 232-subject Stage 1 coalition study uses the cached per-view geometry and features.
- Learned-utility-weighted candidate selection has been evaluated with both DLT and frozen CGF-v3-Full neural fusion. The neural study uses approximate selected-view baseline and leave-one-out meshes, as described above; the DLT-selected oracle is not a neural oracle.
- The tables compile with Tectonic and include exact B0/v5 Stage1 Shapley rows, the five-photo MICA transfer summary, exact active NBV policy means, and 10,000-resample intervals for dense-scan, 468 RMSE, and direct/mapped ratio scores where prediction records are available. v5 Stage1 and Full subject-level tip/alar calibration scatterplots are now present; detached readout calibration slopes are not separately evaluated.

## Artifacts

- `shapley_attribution.json`
- `oof_fuseshape_shapley.json`
- `dense_scan_surface.json`
- `stage1_scan_normal_tangent.json`
- `stage1_scan_decomposition.svg`
- `active_nbv_neural_fusion.json`
- `active_nbv_neural_fusion.svg`
- `active_nbv_v5_exact_replay.json`
- `mica_v5_utility_transfer.json`
- `cgf_v5_saved_stage1_exact_locked_shapley.json`
- `active_nbv_v5_exact.svg`
- `v5_calibration_scatter_oof.json`
- `v5_calibration_scatter_oof.svg`
- `active_nbv_reconstruction.json`
- `split_integrity_audit.json`
bv_matrix_perturbation.json`
- `active_nbv_reconstruction.svg`
- `corruption_curve.json`
- `calibration_slopes.svg`
- `calibration_scatter_oof_stage1.svg`
- `calibration_scatter_oof_stage1.json`
- `shapley_heatmap.svg`
- `rmse_comparison.svg`
- `corruption_degradation.svg`
- `results_table.tex`

The LaTeX table reports paired subject-bootstrap 95% intervals for five-fold CV metric differences (
=232`), sourced from the saved 10,000-resample analysis. The displayed interval is the delta CI, not a CI around each method's standalone score.
"""
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Wrote {OUT / 'REPORT.md'} and paper study figures")


if __name__ == "__main__":
    main()

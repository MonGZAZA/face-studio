"""Subject-held-out 2D landmark comparison: GNM GLR vs Face Studio detector."""
from __future__ import annotations

import itertools
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
COHORT = DATA / "3dmdlab-real"
FS_PATH = DATA / "3dmdlab-face-studio-landmarks.json"
MANIFEST_PATH = COHORT / "input-manifest.json"


def read_pts(path: Path) -> np.ndarray:
    body = path.read_text(encoding="utf-8").split("{", 1)[1].split("}", 1)[0]
    points = np.asarray(
        [[float(value) for value in line.split()] for line in body.splitlines() if line.strip()],
        dtype=np.float64,
    )
    if points.shape != (68, 2) or not np.isfinite(points).all():
        raise ValueError(f"Expected 68 finite points in {path}")
    return points


def normalize_face(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    center = (points[39] + points[42]) * 0.5
    iod = float(np.linalg.norm(points[39] - points[42]))
    if iod <= 1e-6:
        raise ValueError("Degenerate inner-canthal distance")
    return (points - center) / iod, center, iod


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gnm", type=Path, default=DATA / "gnm-3dmdlab" / "glr-edge_xxs-ibug68-predictions.json"
    )
    parser.add_argument(
        "--output", type=Path, default=DATA / "gnm-3dmdlab" / "glr-edge_xxs-2d-comparison.json"
    )
    args = parser.parse_args()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    gnm = json.loads(args.gnm.read_text(encoding="utf-8"))
    fs = json.loads(FS_PATH.read_text(encoding="utf-8"))
    gnm_by = {(int(r["subject"]), int(r["view"])): r for r in gnm["rows"]}
    fs_by = {(int(r["subject"]), int(r["view"])): r for r in fs["rows"]}
    items = []
    for subject_row in manifest["rows"]:
        subject = int(subject_row["subject"])
        for photo in subject_row["photos"]:
            view = int(photo["view"])
            anno = read_pts(COHORT / photo["source_landmarks"])
            key = subject, view
            gnm_row, fs_row = gnm_by[key], fs_by[key]
            if gnm_row["imageSha256"] != fs_row["imageSha256"]:
                raise ValueError(f"Input hash mismatch for subject {subject}, view {view}")
            if "imageSha256" in photo and gnm_row["imageSha256"] != photo["imageSha256"]:
                raise ValueError(f"Input manifest hash mismatch for subject {subject}, view {view}")
            iwd = float(np.linalg.norm(anno[39] - anno[42]))
            fs_pred = np.asarray(fs_row["landmarks"], dtype=np.float64)[:468, :2]
            fs_pred *= np.asarray([fs_row["width"], fs_row["height"]], dtype=np.float64)
            gnm_pred = np.asarray(gnm_row["landmarks"], dtype=np.float64)
            items.append({
                "subject": subject,
                "view": view,
                "annotation": anno,
                "iod": iwd,
                "gnm": gnm_pred,
                "fs": fs_pred,
            })

    subjects = sorted({item["subject"] for item in items})
    rows = []
    fold_mappings = {}
    fold_corrections = {}
    for test_subject in subjects:
        training = [item for item in items if item["subject"] != test_subject]
        testing = [item for item in items if item["subject"] == test_subject]
        cost = np.zeros((68, 468), dtype=np.float64)
        for item in training:
            distances = np.linalg.norm(item["annotation"][:, None, :] - item["fs"][None, :, :], axis=2) / item["iod"]
            cost += distances
        annotation_ids, fs_ids = linear_sum_assignment(cost)
        if not np.array_equal(annotation_ids, np.arange(68)):
            raise ValueError("Unexpected non-complete assignment for 68 landmarks")
        fold_mappings[str(test_subject)] = fs_ids.tolist()
        gnm_residuals = []
        fs_residuals = []
        for item in training:
            gt_norm, _, _ = normalize_face(item["annotation"])
            gnm_norm, _, _ = normalize_face(item["gnm"])
            fs_norm, _, _ = normalize_face(item["fs"][fs_ids])
            gnm_residuals.append(gt_norm - gnm_norm)
            fs_residuals.append(gt_norm - fs_norm)
        gnm_bias = np.mean(gnm_residuals, axis=0)
        fs_bias = np.mean(fs_residuals, axis=0)
        fold_corrections[str(test_subject)] = {
            "gnm68NormalizedBias": gnm_bias.tolist(),
            "faceStudio68NormalizedBias": fs_bias.tolist(),
            "trainingSubjects": sorted({int(item["subject"]) for item in training}),
        }
        for item in testing:
            gt = item["annotation"]
            iod = item["iod"]
            gnm_err = np.linalg.norm(item["gnm"] - gt, axis=1) / iod * 100
            fs_err = np.linalg.norm(item["fs"][fs_ids] - gt, axis=1) / iod * 100
            gnm_norm, gnm_center, gnm_iod = normalize_face(item["gnm"])
            fs_norm, fs_center, fs_iod = normalize_face(item["fs"][fs_ids])
            gnm_corrected = gnm_center + (gnm_norm + gnm_bias) * gnm_iod
            fs_corrected = fs_center + (fs_norm + fs_bias) * fs_iod
            gnm_corrected_err = np.linalg.norm(gnm_corrected - gt, axis=1) / iod * 100
            fs_corrected_err = np.linalg.norm(fs_corrected - gt, axis=1) / iod * 100
            gnm_ratio = np.linalg.norm(item["gnm"][31] - item["gnm"][35]) / np.linalg.norm(item["gnm"][39] - item["gnm"][42])
            fs_ratio = np.linalg.norm(item["fs"][fs_ids[31]] - item["fs"][fs_ids[35]]) / np.linalg.norm(item["fs"][fs_ids[39]] - item["fs"][fs_ids[42]])
            gnm_corrected_ratio = np.linalg.norm(gnm_corrected[31] - gnm_corrected[35]) / np.linalg.norm(gnm_corrected[39] - gnm_corrected[42])
            fs_corrected_ratio = np.linalg.norm(fs_corrected[31] - fs_corrected[35]) / np.linalg.norm(fs_corrected[39] - fs_corrected[42])
            gt_ratio = np.linalg.norm(gt[31] - gt[35]) / iod
            rows.append({
                "subject": test_subject,
                "view": item["view"],
                "gnmMean68ErrorPercentIod": float(gnm_err.mean()),
                "gnmMedian68ErrorPercentIod": float(np.median(gnm_err)),
                "gnmBiasCorrectedMean68ErrorPercentIod": float(gnm_corrected_err.mean()),
                "faceStudioMean68ErrorPercentIod": float(fs_err.mean()),
                "faceStudioMedian68ErrorPercentIod": float(np.median(fs_err)),
                "faceStudioBiasCorrectedMean68ErrorPercentIod": float(fs_corrected_err.mean()),
                "gnmRatioErrorPercent": abs(gnm_ratio / gt_ratio - 1) * 100,
                "gnmBiasCorrectedRatioErrorPercent": abs(gnm_corrected_ratio / gt_ratio - 1) * 100,
                "faceStudioRatioErrorPercent": abs(fs_ratio / gt_ratio - 1) * 100,
                "faceStudioBiasCorrectedRatioErrorPercent": abs(fs_corrected_ratio / gt_ratio - 1) * 100,
            })

    per_subject = {}
    metrics = (
        "gnmMean68ErrorPercentIod", "gnmBiasCorrectedMean68ErrorPercentIod",
        "faceStudioMean68ErrorPercentIod", "faceStudioBiasCorrectedMean68ErrorPercentIod",
        "gnmRatioErrorPercent", "gnmBiasCorrectedRatioErrorPercent",
        "faceStudioRatioErrorPercent", "faceStudioBiasCorrectedRatioErrorPercent",
    )
    for metric in metrics:
        per_subject[metric] = {
            subject: float(np.mean([row[metric] for row in rows if row["subject"] == subject]))
            for subject in subjects
        }
    summary = {}
    for prefix in ("gnm", "faceStudio"):
        lm_key = prefix + "Mean68ErrorPercentIod"
        corr_lm_key = prefix + "BiasCorrectedMean68ErrorPercentIod"
        ratio_key = prefix + "RatioErrorPercent"
        corr_ratio_key = prefix + "BiasCorrectedRatioErrorPercent"
        summary[prefix] = {
            "meanSubject68LandmarkErrorPercentIod": float(np.mean(list(per_subject[lm_key].values()))),
            "meanSubjectBiasCorrected68LandmarkErrorPercentIod": float(np.mean(list(per_subject[corr_lm_key].values()))),
            "meanSubjectRatioErrorPercent": float(np.mean(list(per_subject[ratio_key].values()))),
            "meanSubjectBiasCorrectedRatioErrorPercent": float(np.mean(list(per_subject[corr_ratio_key].values()))),
        }
    paired = {}
    rng = np.random.default_rng(72968)
    for name, gkey, fkey in (
        ("68LandmarkError", "gnmMean68ErrorPercentIod", "faceStudioMean68ErrorPercentIod"),
        ("ratioError", "gnmRatioErrorPercent", "faceStudioRatioErrorPercent"),
        ("biasCorrected68LandmarkError", "gnmBiasCorrectedMean68ErrorPercentIod", "faceStudioBiasCorrectedMean68ErrorPercentIod"),
        ("biasCorrectedRatioError", "gnmBiasCorrectedRatioErrorPercent", "faceStudioBiasCorrectedRatioErrorPercent"),
    ):
        delta = np.asarray([per_subject[gkey][subject] - per_subject[fkey][subject] for subject in subjects])
        boot = rng.choice(delta, size=(20_000, len(delta)), replace=True).mean(axis=1)
        flips = [abs(float(np.mean(delta * np.asarray(signs)))) for signs in itertools.product((-1.0, 1.0), repeat=len(delta))]
        paired[name] = {
            "gnmMinusFaceStudioMean": float(delta.mean()),
            "subjectDeltas": delta.tolist(),
            "subjectBootstrapCi95": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
            "exactTwoSidedSignFlipP": float(np.mean(np.asarray(flips) >= abs(float(delta.mean())) - 1e-12)),
        }
    output = {
        "dataset": "iBUG 3dMDLab real, 8 images, 4 independent subjects",
        "scanUsed": False,
        "protocol": "GNM GLR iBUG-68 mapping is fixed from its canonical vertex definitions. Face Studio 68-to-468 point correspondence is selected by one-to-one Hungarian assignment on the other three subjects in each fold. A separate no-hyperparameter per-landmark mean residual correction is also trained on those same three subjects after normalizing each prediction around its predicted inner canthi; both are evaluated on the held-out subject.",
        "normalizer": "annotated inner-canthal distance, points 39 and 42",
        "glrIndicesForIbug68": gnm["mappingGlrIndices"],
        "gnmLandmarkBiasByHeldOutSubject": {
            subject: value["gnm68NormalizedBias"] for subject, value in fold_corrections.items()
        },
        "summary": summary,
        "pairedGnmMinusFaceStudio": paired,
        "foldFaceStudioMappings": fold_mappings,
        "foldCorrections": fold_corrections,
        "rows": rows,
        "limitations": [
            "Only four independent subjects.",
            "Per-landmark detector errors do not directly measure 3D mesh accuracy.",
            "The Face Studio point correspondence is selected from a small training fold and may not generalize to other capture domains.",
            "GNM's 68-to-729 mapping uses nearest canonical vertices; its maximum canonical mapping distance is reported by the inference artifact.",
        ],
    }
    out = args.output
    out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "paired": paired, "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()

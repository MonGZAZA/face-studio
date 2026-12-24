"""RealDenseFace corrector sensitivity using only non-nasal alignment vertices."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
REPORT = DATA / "uvfacefusion-3-view-vertex-corrector-0-1-2.json"
OUT = DATA / "uvfacefusion-3-view-nonnasal-alignment-sensitivity.json"
ALIGN = np.asarray([33, 133, 263, 362, 61, 291, 152], dtype=np.int64)
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)

from score_realdenseface_shape_correction_surface import similarity_transform  # noqa: E402
from score_realdenseface_anchor_corrected_shape import corrected_target  # noqa: E402
from score_realdenseface_dense_uv_correction import measurements  # noqa: E402


def score(mesh: np.ndarray, target: np.ndarray, reference_ratio: float) -> dict:
    rotation, scale, translation = similarity_transform(mesh[ALIGN], target[ALIGN])
    aligned = scale * mesh @ rotation + translation
    aligned_target = target
    whole = np.linalg.norm(aligned - aligned_target, axis=1) * 10.0
    nose = np.linalg.norm(aligned[NOSE] - aligned_target[NOSE], axis=1) * 10.0
    width = float(np.linalg.norm(aligned[129] - aligned[358]))
    iod = max(float(np.linalg.norm(aligned[133] - aligned[362])), 1e-12)
    ratio = width / iod
    dims = measurements(aligned.reshape(-1))
    target_dims = measurements(aligned_target.reshape(-1))
    return {"whole468MaeMm": float(whole.mean()), "nose12MaeMm": float(nose.mean()),
            "ratioApePercent": float(abs(ratio / reference_ratio - 1.0) * 100.0),
            "meshRatio": ratio,
            "dimensionMaeMm": {key: float(abs(dims[key] - target_dims[key]) * 10.0)
                               for key in ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")}}


def paired(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = candidate - baseline
    rng = np.random.default_rng(seed)
    draws = delta[rng.integers(0, len(delta), size=(30000, len(delta)))].mean(axis=1)
    return {"candidateMinusBaselineMean": float(delta.mean()),
            "subjectBootstrap95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "subjectsImproved": int(np.sum(delta < 0)), "subjectsWorsened": int(np.sum(delta > 0))}


def main() -> None:
    targets = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]
    target_by_id = {int(row["subject"]): row for row in targets}
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    predictions = report["predictions"]
    if len(targets) != 11 or len(predictions) != 11:
        raise ValueError("Expected the same 11 complete held-out validation identities")
    variants = ("faceStudio", "mappedUVFaceFusionFiveView", "candidate", "topologyGuardedPositions",
                "topologyGuardedLocalRatioWarp")
    per_subject = {variant: {} for variant in variants}
    for prediction in predictions:
        sid = int(prediction["subject"])
        row = target_by_id[sid]
        target = corrected_target(row).reshape(468, 3)
        ratio = float(row["referenceRatio"])
        meshes = {
            "faceStudio": np.asarray(prediction["baselinePositionsCm"], dtype=np.float64).reshape(468, 3),
            "mappedUVFaceFusionFiveView": np.asarray(prediction["mappedUVFaceFusionFiveViewPositionsCm"], dtype=np.float64).reshape(468, 3),
            "candidate": np.asarray(prediction["candidatePositionsCm"], dtype=np.float64).reshape(468, 3),
            "topologyGuardedPositions": np.asarray(prediction["topologyGuardedPositionsCm"], dtype=np.float64).reshape(468, 3),
            "topologyGuardedLocalRatioWarp": np.asarray(prediction["topologyGuardedLocalRatioWarpPositionsCm"], dtype=np.float64).reshape(468, 3),
        }
        for variant, mesh in meshes.items():
            per_subject[variant][sid] = score(mesh, target, ratio)
    metrics = ("whole468MaeMm", "nose12MaeMm", "ratioApePercent")
    summary = {}
    for variant in variants:
        summary[variant] = {metric: float(np.mean([per_subject[variant][sid][metric]
                                                   for sid in sorted(target_by_id)])) for metric in metrics}
    paired_against_fs = {variant: {metric: paired(
        np.asarray([per_subject[variant][sid][metric] for sid in sorted(target_by_id)]),
        np.asarray([per_subject["faceStudio"][sid][metric] for sid in sorted(target_by_id)]),
        20261240 + variant_idx * 10 + metric_idx)
        for metric_idx, metric in enumerate(metrics)} for variant_idx, variant in enumerate(variants[1:], 1)}
    paired_against_uv = {variant: {metric: paired(
        np.asarray([per_subject[variant][sid][metric] for sid in sorted(target_by_id)]),
        np.asarray([per_subject["mappedUVFaceFusionFiveView"][sid][metric]
                    for sid in sorted(target_by_id)]),
        20261400 + variant_idx * 10 + metric_idx)
        for metric_idx, metric in enumerate(metrics)} for variant_idx, variant in enumerate(variants)
        if variant != "mappedUVFaceFusionFiveView"}
    result = {"dataset": "RealDenseFace-Ava256 reused validation subset with complete Face Studio and scan-derived correspondences",
              "subjects": len(target_by_id), "views": [0, 1, 2],
              "alignment": "seven non-nasal Face Studio vertices 33,133,263,362,61,291,152 aligned to corresponding registered target vertices; excludes alar vertices 129/358",
              "target": "corrected_target() registered 468-point scan-derived FLAME fit; direct targets, not raw scan surface points",
              "scanUse": "validation target used only for scoring/alignment; all correction models and settings remain frozen from the existing training protocol",
              "summary": summary, "pairedAgainstFaceStudio": paired_against_fs,
              "pairedAgainstMappedUVFaceFusionFiveView": paired_against_uv,
              "perSubject": {str(sid): {variant: per_subject[variant][sid] for variant in variants}
                             for sid in sorted(target_by_id)},
              "limitations": ["This is an alignment sensitivity on the reused 11-subject development validation split, not an independent final test.",
                              "The target is a registered scan-derived FLAME fit and the non-nasal alignment uses those same target correspondences.",
                              "The scan ratio reference remains an independent target endpoint, but dense surface errors are not raw scan-surface distances."]}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "summary": summary,
                      "pairedAgainstFaceStudio": paired_against_fs,
                      "pairedAgainstMappedUVFaceFusionFiveView": paired_against_uv}, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""One-subject Pixel-Face registered-scan surface diagnostic for dense baselines.

The sample is a real three-view capture with a structured-light scan. Four
visually checked scan landmarks are used for similarity alignment, so distances
are conditional on those anchors and are not a population benchmark.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree

from dense_ply_io import read_ply
from score_cross_dataset_ratios import uv_assets
from score_dense_benchmark import vgg_reference
from score_realdenseface_shape_correction_surface import similarity_transform
from score_eye_width import frozen_hashes

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
CAPTURE = DATA / "pixelface-public"
RUNS = DATA / "dense-benchmark"
OUT = CAPTURE / "surface-comparison.json"
SAMPLES = 40_000
SEED = 20261223


def sample_surface(vertices: np.ndarray, faces: np.ndarray, seed: int) -> np.ndarray:
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if not np.isfinite(area).all() or area.sum() <= 0:
        raise ValueError("Invalid mesh surface area")
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(faces), SAMPLES, p=area / area.sum())
    uv = rng.random((SAMPLES, 2))
    flip = uv.sum(axis=1) > 1
    uv[flip] = 1 - uv[flip]
    t = tri[ids]
    return t[:, 0] + uv[:, :1] * (t[:, 1] - t[:, 0]) + uv[:, 1:] * (t[:, 2] - t[:, 0])


def anchor_points(vertices: np.ndarray, anchors: list[dict]) -> np.ndarray:
    return np.stack([np.asarray(a["weights"]) @ vertices[np.asarray(a["face"], dtype=np.int64)]
                     for a in anchors])


def crop(points: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    return points[np.linalg.norm(points - center, axis=1) <= radius]


def symmetric_metrics(pred: np.ndarray, truth: np.ndarray, center: np.ndarray,
                      radius: float, iwd: float) -> dict:
    p, t = crop(pred, center, radius), crop(truth, center, radius)
    if min(len(p), len(t)) < 100:
        raise ValueError(f"Surface crop too sparse: prediction={len(p)}, scan={len(t)}")
    p_to_t = cKDTree(t).query(p, workers=-1)[0] / iwd
    t_to_p = cKDTree(p).query(t, workers=-1)[0] / iwd
    both = np.r_[p_to_t, t_to_p]
    return {"symmetricMeanIwd": float(both.mean()),
            "symmetricMedianIwd": float(np.median(both)),
            "symmetricP90Iwd": float(np.quantile(both, .9)),
            "predictionToScanMeanIwd": float(p_to_t.mean()),
            "scanToPredictionMeanIwd": float(t_to_p.mean()),
            "predictionSamples": int(len(p)), "scanSamples": int(len(t))}


def main() -> None:
    expected_hashes = [photo["sha256"] for photo in json.loads(
        (CAPTURE / "input-manifest.json").read_text(encoding="utf-8"))['rows'][0]['photos']]
    if len(expected_hashes) != 3:
        raise ValueError("Expected exactly three frozen Pixel-Face input views")
    uv_template, uv_faces, uv, uv_anchors, _, _ = uv_assets(DATA)
    _, vgg_faces, vgg_anchors = vgg_reference(DATA, uv_anchors)
    raw = loadmat(CAPTURE / "sample/mesh/fusion/gt.mat")["new_kpt_gt_obj"][0, 0]
    scan = np.asarray(raw["v"], dtype=np.float64)
    scan_faces = np.asarray(raw["f"], dtype=np.int64) - 1
    scan_kpts = scan[np.asarray(raw["kpt_ind"], dtype=np.int64).ravel() - 1]
    # These correspondences were checked in score_pixelface_sample.py and its
    # rendered reference-landmarks.png: alae first, then inner eye corners.
    target_anchors = scan_kpts[[82, 83, 55, 58]]
    iwd = float(np.linalg.norm(target_anchors[2] - target_anchors[3]))
    if iwd <= 0:
        raise ValueError("Invalid Pixel-Face scan intercanthal distance")
    scan_samples = sample_surface(scan, scan_faces, SEED)
    center = target_anchors[2:4].mean(axis=0)
    methods = {}
    for label, run_name, anchors in (
        ("UVFaceFusion", "uvfacefusion", uv_anchors),
        ("VGGTFace", "vggtface", vgg_anchors),
    ):
        mesh_path = RUNS / run_name / "pixelface-public-all" / "subjects" / "0" / "result.ply"
        run_root = mesh_path.parents[2]
        if frozen_hashes(run_root)[0] != expected_hashes:
            raise ValueError(f"{label}: input image hashes do not match the frozen Pixel-Face views")
        mesh, faces = read_ply(mesh_path)
        expected_faces = uv_faces if run_name == "uvfacefusion" else vgg_faces
        if not np.array_equal(faces, expected_faces):
            raise ValueError(f"{label}: mesh topology differs from its verified template")
        source_anchors = anchor_points(mesh, anchors)
        rotation, scale, translation = similarity_transform(source_anchors, target_anchors)
        aligned = scale * mesh @ rotation + translation
        pred_samples = sample_surface(aligned, faces, SEED + 1)
        methods[label] = {
            "meshPath": str(mesh_path.relative_to(ROOT)),
            "similarityScale": scale,
            "ratioFromMesh": float(np.linalg.norm(source_anchors[0] - source_anchors[1]) /
                                    np.linalg.norm(source_anchors[2] - source_anchors[3])),
            "alignment": "four scan landmarks: two alar points and two inner canthi; one global similarity transform; no ICP",
            "midfaceRadius2Iwd": symmetric_metrics(pred_samples, scan_samples, center, 2.0 * iwd, iwd),
            "noseRadius0_75Iwd": symmetric_metrics(pred_samples, scan_samples, center, 0.75 * iwd, iwd),
        }
    result = {
        "dataset": "Pixel-Face public example, one subject, three synchronized real RGB views and registered structured-light scan",
        "subjects": 1,
        "inputViews": 3,
        "scanVertices": int(len(scan)),
        "scanTriangles": int(len(scan_faces)),
        "alignmentAnchors": ["right alar", "left alar", "right inner canthus", "left inner canthus"],
        "groundTruthIwdNativeUnits": iwd,
        "surfaceSampling": f"{SAMPLES} area-weighted samples per mesh; symmetric nearest sampled-point distance; values normalized by scan IWD",
        "inputPhotoSha256": expected_hashes,
        "limitations": [
            "One person is a diagnostic case, not a population estimate; no confidence interval or significance test is appropriate.",
            "The four alignment landmarks include both alae, so nasal-width placement is conditioned by alignment; ratio error is reported separately by score_pixelface_sample.py.",
            "This is a custom fixed-anchor surface diagnostic, not the official Pixel-Face ARMSE benchmark or a NoW/M3DFB leaderboard score.",
            "No Face Studio 468-mesh output is available for this sample; UVFaceFusion and VGGTFace are the matched three-view mesh baselines.",
            "The scan is a structured-light registered mesh; its error characteristics differ from a neutral stereophotogrammetry scan."
        ],
        "methods": methods,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

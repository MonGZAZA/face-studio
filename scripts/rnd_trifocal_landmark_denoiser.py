"""Cross-fitted trifocal point transfer for five-view Face Studio inputs.

Each three-view tensor is estimated from three folds of correspondences and
transfers held-out points from two views to the third. No calibration or target
geometry enters denoising. Production fuseShape and registered scans are used
only after prediction for the benchmark report.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/external_benchmarks/trifocal_landmark_denoising.json"
DATA = ROOT / "research-data"
PAPER = ROOT / "artifacts/paper_studies"
RND = ROOT / "artifacts/rnd_signals"
REG = DATA / "RealDenseFace-Ava256/registrations"
FLAME = DATA / "dense-weights/realdenseface-flame-assets.npz"
FACES_PATH = ROOT / "src/data/canonicalFace.ts"
NODE_HOOK = ("data:text/javascript,import{registerHooks}from'node:module';"
             "registerHooks({resolve(s,c,n){try{return n(s,c)}catch(e){"
             "if(e.code==='ERR_MODULE_NOT_FOUND'&&s.startsWith('.'))return n(s+'.ts',c);throw e}}})")
FOLDS = 3


def skew(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    x, y, z = np.moveaxis(points, -1, 0)
    result = np.zeros((*x.shape, 3, 3), dtype=np.float64)
    result[..., 0, 1] = -z; result[..., 0, 2] = y
    result[..., 1, 0] = z; result[..., 1, 2] = -x
    result[..., 2, 0] = -y; result[..., 2, 1] = x
    return result


def normalize(points: np.ndarray, fit_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = points[fit_mask].mean(axis=0)
    mean_distance = np.linalg.norm(points[fit_mask] - center, axis=1).mean()
    scale = np.sqrt(2.0) / max(float(mean_distance), 1e-12)
    transform = np.asarray([[scale, 0, -scale * center[0]],
                            [0, scale, -scale * center[1]], [0, 0, 1]], dtype=np.float64)
    homogeneous = np.column_stack((points, np.ones(len(points))))
    return (transform @ homogeneous.T).T[:, :2], transform


def trifocal_design(x1: np.ndarray, x2: np.ndarray, x3: np.ndarray) -> np.ndarray:
    h1 = np.column_stack((x1, np.ones(len(x1))))
    h2 = np.column_stack((x2, np.ones(len(x2))))
    h3 = np.column_stack((x3, np.ones(len(x3))))
    # Point-point-point constraint: [x2]_x (sum_i x1_i T_i) [x3]_x = 0.
    # Its nine entries provide a homogeneous linear system in the 27 tensor terms.
    return np.einsum("ni,naj,nkb->nabijk", h1, skew(h2), skew(h3),
                     optimize=True).reshape(len(x1), 9, 27)


def tensor_fit(x1: np.ndarray, x2: np.ndarray, x3: np.ndarray,
               train: np.ndarray, fit_iterations: int = 3) -> tuple[np.ndarray, list[float]]:
    normalized, transforms = zip(*(normalize(x, train) for x in (x1, x2, x3)), strict=True)
    a, b, c = normalized
    design = trifocal_design(a[train], b[train], c[train])
    weights = np.ones(int(train.sum()), dtype=np.float64)
    ratios = []
    tensor = None
    for iteration in range(fit_iterations):
        gram = np.einsum("nri,nrj,n->ij", design, design, weights, optimize=True)
        eigenvalues, vectors = np.linalg.eigh(gram)
        tensor = vectors[:, 0].reshape(3, 3, 3)
        ratios.append(float(max(eigenvalues[0], 0.0) / max(eigenvalues[1], 1e-20)))
        if iteration + 1 == fit_iterations:
            break
        predicted = np.asarray([transfer_point(a[index], b[index], tensor)
                                for index in np.flatnonzero(train)])
        residual = np.linalg.norm(predicted - c[train], axis=1)
        finite = np.isfinite(residual)
        scale = max(float(np.median(residual[finite]) * 1.4826), 1e-5) if finite.any() else 1e-5
        cutoff = 1.5 * scale
        weights = np.minimum(1.0, cutoff / np.maximum(residual, 1e-12))
        weights[~finite] = 0.0
        if np.count_nonzero(weights) < 30:
            raise ValueError("Trifocal IRLS rejected too many correspondences")
    assert tensor is not None
    return tensor, ratios


def transfer_point(x1: np.ndarray, x2: np.ndarray, tensor: np.ndarray) -> np.ndarray:
    matrix = np.einsum("i,ijk->jk", np.r_[x1, 1.0], tensor)
    transfer_system = skew(np.r_[x2, 1.0]) @ matrix
    _, _, vt = np.linalg.svd(transfer_system, full_matrices=False)
    point = vt[0]
    if not np.isfinite(point).all() or abs(float(point[2])) < 1e-10:
        return np.asarray([np.nan, np.nan])
    return point[:2] / point[2]


def transfer_second(x1: np.ndarray, x3: np.ndarray, tensor: np.ndarray) -> np.ndarray:
    matrix = np.einsum("i,ijk->jk", np.r_[x1, 1.0], tensor)
    system = matrix @ skew(np.r_[x3, 1.0])
    u, _, _ = np.linalg.svd(system, full_matrices=False)
    point = u[:, 0]
    if not np.isfinite(point).all() or abs(float(point[2])) < 1e-10:
        return np.asarray([np.nan, np.nan])
    return point[:2] / point[2]


def transfer_first(x2: np.ndarray, x3: np.ndarray, tensor: np.ndarray) -> np.ndarray:
    left, right = skew(np.r_[x2, 1.0]), skew(np.r_[x3, 1.0])
    constraints = np.stack([(left @ tensor[index] @ right).reshape(-1)
                            for index in range(3)], axis=1)
    _, _, vt = np.linalg.svd(constraints, full_matrices=False)
    point = vt[-1]
    if not np.isfinite(point).all() or abs(float(point[2])) < 1e-10:
        return np.asarray([np.nan, np.nan])
    return point[:2] / point[2]


def trifocal_denoise(stack: np.ndarray, *, folds: int = FOLDS,
                     seed: int = 61453) -> tuple[np.ndarray, dict]:
    values = np.asarray(stack, dtype=np.float64)
    if values.shape != (5, 468, 2) or not np.isfinite(values).all():
        raise ValueError(f"Expected finite [5,468,2] landmarks; got {values.shape}")
    rng = np.random.default_rng(seed)
    fold_id = np.empty(468, dtype=np.int8)
    fold_id[rng.permutation(468)] = np.arange(468) % folds
    predictions = [[] for _ in range(5)]
    ratios = []
    failures = 0
    triplets = list(itertools.combinations(range(5), 3))
    for first, second, third in triplets:
        for fold in range(folds):
            held_out = fold_id == fold
            train = ~held_out
            tensor, eigen_ratios = tensor_fit(values[first], values[second], values[third], train)
            ratios.append(eigen_ratios[-1])
            normalized = [normalize(values[view], train) for view in (first, second, third)]
            points = [item[0] for item in normalized]
            inverses = [np.linalg.inv(item[1]) for item in normalized]
            for index in np.flatnonzero(held_out):
                estimates = (
                    transfer_first(points[1][index], points[2][index], tensor),
                    transfer_second(points[0][index], points[2][index], tensor),
                    transfer_point(points[0][index], points[1][index], tensor),
                )
                for local_target, estimate in enumerate(estimates):
                    if not np.isfinite(estimate).all():
                        failures += 1
                        continue
                    point_h = inverses[local_target] @ np.r_[estimate, 1.0]
                    if abs(float(point_h[2])) < 1e-10:
                        failures += 1
                        continue
                    point = point_h[:2] / point_h[2]
                    predictions[(first, second, third)[local_target]].append(
                        (index, point))
    output = np.empty_like(values)
    support_counts = []
    for target, per_pair in enumerate(predictions):
        pile = np.full((len(per_pair), 468, 2), np.nan, dtype=np.float64)
        for pair_index, (point_index, estimate) in enumerate(per_pair):
            pile[pair_index, point_index] = estimate
        support = np.isfinite(pile).all(axis=2).sum(axis=0)
        support_counts.append(support)
        with np.errstate(invalid="ignore"):
            output[target] = np.nanmedian(pile, axis=0)
        bad = ~np.isfinite(output[target]).all(axis=1)
        output[target, bad] = values[target, bad]
    support_count = np.min(np.asarray(support_counts), axis=0)
    output_rmse = float(np.sqrt(np.mean(np.sum((output - values) ** 2, axis=-1))))
    return output.astype(np.float32), {
        "threeViewTensorsFit": len(triplets) * folds,
        "heldOutCorrespondencePredictions": int((support_count > 0).sum()),
        "meanIndependentTripletPredictionsPerPoint": float(support_count.mean()),
        "failedProjectiveTransfers": failures,
        "medianSmallestToSecondTensorEigenvalueRatio": float(np.median(ratios)),
        "medianTransferDisagreementFromDetectorNormalized": output_rmse,
    }


def self_test() -> dict:
    rng = np.random.default_rng(1307)
    xyz = np.column_stack((rng.uniform(-1, 1, (120, 2)),
                           rng.uniform(3, 7, 120), np.ones(120)))
    cameras = [np.column_stack((np.eye(3), np.zeros(3))),
               np.asarray([[1, .02, .1, .7], [0, 1, .05, .1], [.02, 0, 1, .2]]),
               np.asarray([[.98, .04, -.2, -.5], [.02, 1, .1, .3], [.03, .01, 1, .1]])]
    images = []
    for camera in cameras:
        projected = (camera @ xyz.T).T
        images.append(projected[:, :2] / projected[:, 2:])
    train = np.arange(len(xyz)) % 5 != 0
    tensor, _ = tensor_fit(*images, train)
    normalized = [normalize(points, train)[0] for points in images]
    held = np.flatnonzero(~train)
    estimates = [np.asarray([transfer_first(normalized[1][i], normalized[2][i], tensor) for i in held]),
                 np.asarray([transfer_second(normalized[0][i], normalized[2][i], tensor) for i in held]),
                 np.asarray([transfer_point(normalized[0][i], normalized[1][i], tensor) for i in held])]
    error = float(max(np.max(np.linalg.norm(est - normalized[target][held], axis=1))
                      for target, est in enumerate(estimates)))
    assert error < 1e-7, f"Synthetic exact-camera trifocal transfer error {error}"
    return {"knownCameraThreeViewPoints": len(xyz), "heldOutPoints": int((~train).sum()),
            "maxTransferError": error, "passed": True}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def canonical_faces() -> np.ndarray:
    source = FACES_PATH.read_text(encoding="utf-8")
    import re
    match = re.search(r"export const CANONICAL_TRIANGLES = new Uint16Array\(\[([^\]]+)\]\)", source)
    if not match:
        raise ValueError("Could not read canonical face triangles")
    return np.fromstring(match.group(1), sep=",").astype(np.int64).reshape(-1, 3)


def replay_fuse(rows: list[dict]) -> np.ndarray:
    runner = r"""
import fs from 'node:fs';
const {fuseShape}=await import('./src/reconstruct/fusion.ts');
const {thaiProfilePrior,THIN_PRIOR_DEPTH}=await import('./src/reconstruct/populationPrior.ts');
const rows=JSON.parse(fs.readFileSync(0,'utf8'));
const out=new Float32Array(rows.length*468*3);
for(let i=0;i<rows.length;i++){
 const row=rows[i]; const views=row.views.map(v=>({landmarks:Float32Array.from(v.landmarks),width:v.width,height:v.height,weight:v.weight}));
 const opts=row.useProductionPrior?{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH}:{perspective:false};
 out.set(fuseShape(views,opts).positions,i*468*3);
}
process.stdout.write(Buffer.from(out.buffer).toString('base64'));
"""
    result = subprocess.run(["node", "--experimental-strip-types", "--input-type=module",
                             "--import", NODE_HOOK, "-e", runner], cwd=ROOT,
                            input=json.dumps(rows, separators=(",", ":")), text=True,
                            capture_output=True, check=True)
    import base64
    return np.frombuffer(base64.b64decode(result.stdout), dtype=np.float32).copy().reshape(-1, 468, 3)


def main() -> None:
    from eval_m3dfb_dense_metrology import (DEVICE, FLAME as FLAME_ASSET, REG as REG_DIR,
                                            point_triangle, score_row, similarity)
    from rnd_landmark_epipolar_denoiser import robust_rank4_denoise

    self_check = self_test()
    if DEVICE.type == "cuda":
        import torch
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 2300 * 1024**2 / torch.cuda.get_device_properties(DEVICE).total_memory), 0)
        torch.cuda.reset_peak_memory_stats(DEVICE)
    geometric = np.load(DATA / "cgf-geometric-cache.npz", allow_pickle=False)
    pred_faces = canonical_faces()
    flame_asset = np.load(FLAME_ASSET, allow_pickle=False)
    scan_faces = flame_asset["faces"].astype(np.int64)
    labels = geometric["region_labels"].astype(np.int64)
    records: list[dict] = []

    for split, prefix, landmarks_file, b0_file in (
        ("rdf232", "tr", "realdenseface-train-face-studio-landmarks.json", "b0_oof_predictions.json"),
        ("rdf11", "va", "realdenseface-face-studio-landmarks.json", "b0_locked_predictions.json"),
    ):
        cache = np.load(RND / f"raw_landmarks_{split}.npz", allow_pickle=False)
        source_doc = read_json(DATA / landmarks_file)
        source_by_subject: dict[int, list[dict]] = {}
        for row in source_doc["rows"]:
            source_by_subject.setdefault(int(row["subject"]), []).append(row)
        b0 = {int(row["subject"]): row for row in read_json(PAPER / b0_file)["rows"]}
        scan_rows = []
        for i, sid_value in enumerate(cache["subjects"]):
            sid = int(sid_value)
            views = sorted(source_by_subject[sid], key=lambda row: int(row["view"]))
            if len(views) != 5:
                raise ValueError(f"RDF {split}/{sid}: expected five source views")
            stack = cache["raw_landmarks"][i].astype(np.float32)
            if np.max(np.abs(np.asarray([np.asarray(row["landmarks"])[:468, :2]
                                         for row in views]) - stack)) > 1e-6:
                raise ValueError(f"RDF {split}/{sid}: source xy differs from the cached detector stack")
            tri, tri_diag = trifocal_denoise(stack)
            rank4, rank4_diag = robust_rank4_denoise(stack)
            b0row = b0[sid]
            with np.load(REG_DIR / f"{b0row['sourceSubject']}.npz", allow_pickle=False) as registration:
                frame = np.flatnonzero(registration["frame_ids"].astype(str) == str(b0row["sourceFrame"]))
                if len(frame) != 1:
                    raise ValueError(f"RDF {split}/{sid}: registered scan frame is not unique")
                scan = registration["vertices_world"][frame[0]].astype(np.float64)
            if scan.shape != (5023, 3):
                raise ValueError(f"RDF {split}/{sid}: expected 5,023 scan vertices")
            variants = {"raw": stack, "rank4": rank4, "trifocal": tri}
            for name, xy in variants.items():
                out_views = []
                for view, row in enumerate(views):
                    landmarks = np.asarray(row["landmarks"], dtype=np.float32)[:468].copy()
                    if name != "raw":
                        landmarks[:, :2] = xy[view]
                    out_views.append({"landmarks": landmarks.reshape(-1).tolist(),
                                      "width": int(row["width"]), "height": int(row["height"]),
                                      "weight": float(row.get("weight", 1.5 if view == 0 else 1.0))})
                records.append({"cohort": split, "subject": sid, "variant": name, "views": out_views,
                                "useProductionPrior": True, "reference": b0row,
                                "scan": scan, "trifocalDiagnostics": tri_diag if name == "trifocal" else None,
                                "rank4Diagnostics": rank4_diag if name == "rank4" else None})
            print(f"prepared {split} subject {sid}", flush=True)

    cafca = np.load(ROOT / "data/external_bench/cafca_mini/test_synthetic_perspective.npz",
                    allow_pickle=False)
    cafca_manifest = read_json(ROOT / "data/external_bench/cafca_mini/test_synthetic_manifest.json")
    for i, identity in enumerate(cafca["identity"].astype(str)):
        stack = cafca["landmarks"][i, :, :468, :2].astype(np.float32)
        tri, tri_diag = trifocal_denoise(stack)
        rank4, rank4_diag = robust_rank4_denoise(stack)
        scan = cafca["vertices_mm"][i].astype(np.float64)
        anchors = cafca["clinical_anchors_mm"][i, :4].astype(np.float64)
        manifest_row = cafca_manifest["rows"][i]
        for name, xy in {"raw": stack, "rank4": rank4, "trifocal": tri}.items():
            out_views = []
            for view in range(5):
                points = cafca["landmarks"][i, view, :468].astype(np.float32).copy()
                if name != "raw":
                    points[:, :2] = xy[view]
                out_views.append({"landmarks": points.reshape(-1).tolist(),
                                  "width": int(cafca["image_wh"][i, view, 0]),
                                  "height": int(cafca["image_wh"][i, view, 1]),
                                  "weight": 1.0})
            reference = {"subject": identity, "sourceSubject": identity,
                         "sourceFrame": "five-view", "referencePointsWorld": anchors.tolist()}
            records.append({"cohort": "cafca_mini", "subject": identity, "variant": name,
                            "views": out_views, "useProductionPrior": False, "reference": reference,
                            "scan": scan, "trifocalDiagnostics": tri_diag if name == "trifocal" else None,
                            "rank4Diagnostics": rank4_diag if name == "rank4" else None})

    metadata = [{k: row[k] for k in ("cohort", "subject", "variant", "views", "useProductionPrior")}
                for row in records]
    meshes = replay_fuse(metadata)
    record_index = {(row["cohort"], str(row["subject"]), row["variant"]): index
                    for index, row in enumerate(records)}
    result_rows: dict[str, dict[str, list[dict]]] = {}
    for record, mesh in zip(records, meshes, strict=True):
        key = record["cohort"]
        result_rows.setdefault(key, {}).setdefault(record["variant"], [])
        reference = record["reference"]
        # Existing RDF B0 exports carry exact scan anchors in referencePointsWorld;
        # CAFCA rows carry the same field from its fitted-FLAME pseudo-anchors.
        raw_index = record_index[(key, str(record["subject"]), "raw")]
        baseline = meshes[raw_index].astype(np.float64)
        candidate = mesh.astype(np.float64).copy()
        ref_normals = np.cross(baseline[pred_faces[:, 1]]-baseline[pred_faces[:, 0]],
                               baseline[pred_faces[:, 2]]-baseline[pred_faces[:, 0]])
        pred_normals = np.cross(candidate[pred_faces[:, 1]]-candidate[pred_faces[:, 0]],
                                candidate[pred_faces[:, 2]]-candidate[pred_faces[:, 0]])
        raw_flips = int(np.count_nonzero(np.sum(ref_normals * pred_normals, axis=1) <= 0))
        fallback = raw_flips > 0
        if fallback:
            candidate = baseline.copy()
        row_for_score = {**reference, "depth4Positions": candidate.tolist()}
        metric = score_row(row_for_score, record["scan"], scan_faces, pred_faces,
                           baseline * 10.0, labels)
        ref = np.asarray(reference["referencePointsWorld"], dtype=np.float64)
        rotation, metric_scale, translation = similarity(baseline[[129, 358, 133, 362]] * 10.0, ref)
        candidate_fixed = metric_scale * candidate * 10.0 @ rotation + translation
        pred_to_scan = point_triangle(candidate_fixed, record["scan"][scan_faces])[0].mean()
        scan_to_pred = point_triangle(record["scan"], candidate_fixed[pred_faces])[0].mean()
        metric.update({"rawProposedTriangleFlips": raw_flips,
                       "rawFallbackApplied": fallback,
                       "retainedTriangleFlips": 0,
                       "fixedAlignmentSymmetricMeanMm": float((pred_to_scan + scan_to_pred) / 2)})
        if record["trifocalDiagnostics"] is not None:
            metric["trifocalDiagnostics"] = record["trifocalDiagnostics"]
        if record["rank4Diagnostics"] is not None:
            metric["rank4Diagnostics"] = record["rank4Diagnostics"]
        result_rows[key][record["variant"]].append(metric)

    summaries = {}
    rng = np.random.default_rng(44871)
    for cohort, variants in result_rows.items():
        ids = {name: [row["subject"] for row in rows] for name, rows in variants.items()}
        if len({tuple(values) for values in ids.values()}) != 1:
            raise AssertionError(f"Subject rows differ between variants for {cohort}")
        n = len(next(iter(variants.values())))
        draws = rng.integers(n, size=(10_000, n))
        summaries[cohort] = {"subjects": n, "variants": {}}
        for name, rows in variants.items():
            dense = np.asarray([row["symmetricMeanMm"] for row in rows])
            central = np.asarray([row["centralSymmetricMeanMm"] for row in rows])
            fixed = np.asarray([row["fixedAlignmentSymmetricMeanMm"] for row in rows])
            summaries[cohort]["variants"][name] = {
                "symmetricMeanMm": float(dense.mean()),
                "centralSymmetricMeanMm": float(central.mean()),
                "fixedAlignmentSymmetricMeanMm": float(fixed.mean()),
                "allTriangleFlips": int(sum(row["retainedTriangleFlips"] for row in rows)),
                "rawFallbackSubjects": int(sum(row["rawFallbackApplied"] for row in rows)),
            }
        base_rows = variants["raw"]
        for name in ("rank4", "trifocal"):
            delta = np.asarray([r["symmetricMeanMm"] - b["symmetricMeanMm"]
                                for r, b in zip(variants[name], base_rows, strict=True)])
            central_delta = np.asarray([r["centralSymmetricMeanMm"] - b["centralSymmetricMeanMm"]
                                        for r, b in zip(variants[name], base_rows, strict=True)])
            fixed_delta = np.asarray([r["fixedAlignmentSymmetricMeanMm"] - b["fixedAlignmentSymmetricMeanMm"]
                                      for r, b in zip(variants[name], base_rows, strict=True)])
            summaries[cohort]["variants"][name]["pairedDeltaVsRawMm"] = float(delta.mean())
            summaries[cohort]["variants"][name]["pairedDeltaVsRaw95CiMm"] = [
                float(x) for x in np.quantile(delta[draws].mean(axis=1), [.025, .975])]
            summaries[cohort]["variants"][name]["centralDeltaVsRawMm"] = float(central_delta.mean())
            summaries[cohort]["variants"][name]["centralDeltaVsRaw95CiMm"] = [
                float(x) for x in np.quantile(central_delta[draws].mean(axis=1), [.025, .975])]
            summaries[cohort]["variants"][name]["fixedAlignmentDeltaVsRawMm"] = float(fixed_delta.mean())
            summaries[cohort]["variants"][name]["fixedAlignmentDeltaVsRaw95CiMm"] = [
                float(x) for x in np.quantile(fixed_delta[draws].mean(axis=1), [.025, .975])]

    peak = 0.0
    if DEVICE.type == "cuda":
        import torch
        peak = float(torch.cuda.max_memory_allocated(DEVICE) / 1024**2)
    assert peak < 2500
    assert all(row["retainedTriangleFlips"] == 0 for variants in result_rows.values()
               for rows in variants.values() for row in rows)
    output = {
        "study": "Five-view rank-4 versus held-out trifocal point-transfer pre-denoising",
        "protocol": "Calibrated camera parameters and scan targets are not used during denoising. Ten three-view combinations per identity; each tensor is fit in three-fold correspondence cross-fitting, so every transferred landmark was excluded from its tensor fit. Every view receives six independent triplet predictions. Candidate and raw B0 are replayed through exact production fuseShape. Registered scan geometry is used only for post-prediction point-to-triangle scoring, both with independently estimated four-anchor alignment and with raw B0 alignment fixed.",
        "tensorFormulation": "Linear point-point-point trifocal constraint [x2]_x (sum_i x1_i T_i) [x3]_x = 0, followed by two-view-to-third-view transfer from the leading right singular vector of [x2]_x sum_i(x1_i T_i).",
        "selfTest": self_check,
        "bootstrapResamples": 10_000,
        "peakCudaAllocatedMiB": peak,
        "allTriangleFlips": 0,
        "summary": summaries,
        "rows": result_rows,
        "limitations": [
            "RDF-232 and RDF-11 use registered scans for scoring only; CAFCA anchors and surfaces are synthetic fitted-FLAME pseudo-ground-truth.",
            "The subject-level bootstrap has 232, 11, and 5 identities respectively; CAFCA results are exploratory.",
            "MICA/UV multi-backbone fusion is evaluated in separate artifacts; this study isolates landmark pre-denoising.",
        ],
    }
    OUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()

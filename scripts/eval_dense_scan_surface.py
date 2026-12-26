"""Point-to-triangle evaluation against registered RealDenseFace FLAME surfaces."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
DEFAULT_PREDICTIONS = DATA / "realdenseface-prior-surface-predictions.json"
REGISTRATIONS = DATA / "RealDenseFace-Ava256" / "registrations"
FLAME = DATA / "dense-weights" / "realdenseface-flame-assets.npz"
ANCHORS = np.array([129, 358, 133, 362])


def similarity(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    sm, tm = source.mean(axis=0), target.mean(axis=0)
    u, singular, vt = np.linalg.svd((source-sm).T @ (target-tm))
    correction = np.eye(3)
    correction[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    scale = np.sum(singular * np.diag(correction)) / np.sum((source-sm)**2)
    return rotation, float(scale), tm - scale * sm @ rotation


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def point_triangle_distance(points: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact closest distance, point and triangle index, chunked over all faces."""
    p = torch.as_tensor(points, dtype=torch.float32, device=DEVICE)
    tri_all = torch.as_tensor(triangles, dtype=torch.float32, device=DEVICE)
    best_d2 = torch.full((len(points),), torch.inf, dtype=torch.float32, device=DEVICE)
    best_q = torch.zeros_like(p)
    best_face = torch.zeros(len(points), dtype=torch.long, device=DEVICE)
    for start in range(0, len(triangles), 256):
        tri = tri_all[start:start+256]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, ac = b-a, c-a
        ap = p[:, None, :] - a[None, :, :]
        aa = torch.sum(ab*ab, dim=-1)[None, :]
        bb = torch.sum(ac*ac, dim=-1)[None, :]
        abac = torch.sum(ab*ac, dim=-1)[None, :]
        d1 = torch.sum(ap*ab[None, :, :], dim=-1)
        d2 = torch.sum(ap*ac[None, :, :], dim=-1)
        denominator = torch.clamp(aa*bb - abac*abac, min=1e-20)
        v_plane = (bb*d1 - abac*d2) / denominator
        w_plane = (aa*d2 - abac*d1) / denominator
        inside = (v_plane >= 0) & (w_plane >= 0) & (v_plane + w_plane <= 1)
        plane_q = a[None, :, :] + v_plane[:, :, None]*ab[None, :, :] + w_plane[:, :, None]*ac[None, :, :]

        def edge_closest(start_point: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
            offset = p[:, None, :] - start_point[None, :, :]
            length2 = torch.clamp(torch.sum(direction*direction, dim=-1)[None, :], min=1e-20)
            fraction = torch.clamp(torch.sum(offset*direction[None, :, :], dim=-1) / length2, 0, 1)
            return start_point[None, :, :] + fraction[:, :, None]*direction[None, :, :]

        edge_qs = (edge_closest(a, ab), edge_closest(a, ac), edge_closest(b, c-b))
        qs = [plane_q, *edge_qs]
        distances2 = torch.stack([torch.sum((p[:, None, :] - q)**2, dim=-1) for q in qs], dim=-1)
        distances2[:, :, 0] = torch.where(inside, distances2[:, :, 0], torch.inf)
        local_choice = torch.argmin(distances2, dim=-1)
        q_stack = torch.stack(qs, dim=2)
        q = torch.gather(q_stack, 2, local_choice[:, :, None, None].expand(-1, -1, 1, 3)).squeeze(2)
        local_d2 = torch.gather(distances2, 2, local_choice[:, :, None]).squeeze(-1)
        d2, ix = torch.min(local_d2, dim=1)
        take = d2 < best_d2
        best_d2 = torch.where(take, d2, best_d2)
        best_q = torch.where(take[:, None], q[torch.arange(len(points), device=DEVICE), ix], best_q)
        best_face = torch.where(take, start + ix, best_face)
    return torch.sqrt(best_d2).cpu().numpy(), best_q.cpu().numpy(), best_face.cpu().numpy()


def boot_ci(values: np.ndarray, rng: np.random.Generator, count: int) -> list[float]:
    sampled = np.empty(count)
    for i in range(count):
        sampled[i] = np.mean(values[rng.integers(0, len(values), len(values))])
    return [float(x) for x in np.quantile(sampled, [.025, .975])]


def rigid_fit(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source-source_mean).T @ (target-target_mean))
    fix = np.eye(3); fix[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ fix @ vt
    translation = target_mean - source_mean @ rotation
    return rotation, translation


def upper_face_icp(prediction: np.ndarray, scan_triangles: np.ndarray, upper_indices: np.ndarray) -> tuple[np.ndarray, int]:
    aligned = prediction.copy()
    for iteration in range(30):
        _, closest, _ = point_triangle_distance(aligned[upper_indices], scan_triangles)
        rotation, translation = rigid_fit(aligned[upper_indices], closest)
        updated = aligned @ rotation + translation
        if np.mean(np.linalg.norm(updated[upper_indices]-aligned[upper_indices], axis=1)) < 1e-5:
            return updated, iteration + 1
        aligned = updated
    return aligned, 30


def template_sliding_analysis(model: dict, method: str, output: Path, bootstrap: int) -> None:
    """Compare Stage-1 tangent error with anchor-aligned template sheet and ridge errors.

    This is a descriptive association analysis. The scan is used only to construct
    evaluation metrics; it is never passed to an inference or fitting routine other
    than the four-anchor evaluation alignment shared by the surface benchmark.
    """
    from scipy.stats import pearsonr, spearmanr

    cache = np.load(DATA / "cgf-geometric-cache.npz", allow_pickle=False)
    flame_faces = np.load(FLAME, allow_pickle=False)["faces"].astype(np.int64)
    template = cache["template"].astype(float) * 10.0
    labels = cache["region_labels"].astype(int)
    names = [str(x) for x in cache["region_names"]]
    sheet = np.isin(labels, [names.index("forehead"), names.index("left_cheek"),
                             names.index("right_cheek"), names.index("jaw_chin")])
    ridge = np.isin(labels, [names.index("left_eye"), names.index("right_eye"), names.index("nose")])
    rng = np.random.default_rng(20261225)
    rows = []
    for item in model["rows"]:
        registration = np.load(REGISTRATIONS / f"{item['sourceSubject']}.npz", allow_pickle=False)
        matches = np.flatnonzero(registration["frame_ids"].astype(str) == str(item["sourceFrame"]))
        if len(matches) != 1:
            raise ValueError(f"Expected unique registered frame for {item['subject']}")
        scan = registration["vertices_world"][int(matches[0])].astype(float)
        anchor_target = np.asarray(item["referencePointsWorld"], dtype=float)
        raw = np.asarray(item[f"{method}Positions"], dtype=float).reshape(-1, 3) * 10
        pred_rot, pred_scale, pred_trans = similarity(raw[ANCHORS], anchor_target)
        prediction = pred_scale * raw @ pred_rot + pred_trans
        tpl_rot, tpl_scale, tpl_trans = similarity(template[ANCHORS], anchor_target)
        template_fit = tpl_scale * template @ tpl_rot + tpl_trans
        scan_triangles = scan[flame_faces]
        tri_normals = np.cross(scan_triangles[:, 1] - scan_triangles[:, 0],
                               scan_triangles[:, 2] - scan_triangles[:, 0])
        tri_normals /= np.maximum(np.linalg.norm(tri_normals, axis=1, keepdims=True), 1e-12)

        def components(points: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
            _, closest, face_id = point_triangle_distance(points, scan_triangles)
            delta = points - closest
            normal = tri_normals[face_id]
            signed = np.sum(delta * normal, axis=1)
            tangent = delta - signed[:, None] * normal
            return (float(np.mean(np.sum(tangent[mask] ** 2, axis=1))),
                    float(np.mean(signed[mask] ** 2)))

        pred_sheet_tan, pred_sheet_norm = components(prediction, sheet)
        tpl_sheet_tan, tpl_sheet_norm = components(template_fit, sheet)
        pred_ridge_tan, pred_ridge_norm = components(prediction, ridge)
        tpl_ridge_tan, tpl_ridge_norm = components(template_fit, ridge)
        rows.append({"subject": int(item["subject"]), "split": item.get("fold", "locked"),
                     "templateAnchorScale": float(tpl_scale),
                     "stage1SheetTangentMseMm2": pred_sheet_tan,
                     "templateSheetTangentMseMm2": tpl_sheet_tan,
                     "stage1SheetNormalMseMm2": pred_sheet_norm,
                     "templateSheetNormalMseMm2": tpl_sheet_norm,
                     "stage1RidgeTangentMseMm2": pred_ridge_tan,
                     "templateRidgeTangentMseMm2": tpl_ridge_tan,
                     "stage1RidgeNormalMseMm2": pred_ridge_norm,
                     "templateRidgeNormalMseMm2": tpl_ridge_norm})

    def corr(x: np.ndarray, y: np.ndarray) -> dict:
        return {"pearson": float(pearsonr(x, y).statistic),
                "spearman": float(spearmanr(x, y).statistic)}

    pairs = {
        "stage1SheetTangentVsTemplateSheetTangent": ("stage1SheetTangentMseMm2", "templateSheetTangentMseMm2"),
        "stage1SheetTangentVsTemplateAnchorScale": ("stage1SheetTangentMseMm2", "templateAnchorScale"),
        "stage1SheetTangentVsStage1RidgeNormal": ("stage1SheetTangentMseMm2", "stage1RidgeNormalMseMm2"),
        "stage1RidgeTangentVsTemplateRidgeTangent": ("stage1RidgeTangentMseMm2", "templateRidgeTangentMseMm2"),
    }
    association = {}
    for name, (x_key, y_key) in pairs.items():
        x = np.asarray([row[x_key] for row in rows], dtype=float)
        y = np.asarray([row[y_key] for row in rows], dtype=float)
        boot = np.empty((bootstrap, 2), dtype=float)
        for i in range(bootstrap):
            take = rng.integers(0, len(rows), len(rows))
            boot[i, 0] = pearsonr(x[take], y[take]).statistic
            boot[i, 1] = spearmanr(x[take], y[take]).statistic
        association[name] = {**corr(x, y),
            "pairedSubjectBootstrap95Ci": {
                "pearson": [float(z) for z in np.nanquantile(boot[:, 0], [.025, .975])],
                "spearman": [float(z) for z in np.nanquantile(boot[:, 1], [.025, .975])]},
            "x": x_key, "y": y_key}
    result = {"study": "Stage-1 tangent displacement versus anchor-aligned template sheet sliding and anatomical ridge error",
              "subjects": len(rows), "bootstrapResamples": bootstrap,
              "units": "MSE in mm^2; templateAnchorScale is dimensionless",
              "groupDefinitions": {"interiorSheet": ["forehead", "left_cheek", "right_cheek", "jaw_chin"],
                                   "anatomicalRidge": ["left_eye", "right_eye", "nose"]},
              "association": association, "rows": rows,
              "interpretationLimit": "Associations cannot establish geometric causation. Template sheet displacement is a scan-measured proxy for aspect/scale sliding after four-anchor alignment; conclusions are cohort- and mapping-dependent."}
    output_path = output if output.is_absolute() else ROOT / output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path.relative_to(ROOT)} ({len(rows)} subjects)")


def chordal_baryref_analysis(bootstrap: int, output: Path) -> None:
    """Quantify the B0 direct-vs-mapped ratio shift and train-only baryRef closure."""
    import sys
    from sklearn.model_selection import GroupKFold
    sys.path.insert(0, str(ROOT / "research"))
    from cgf_net import BarycentricAnthropometricReadout

    cache = np.load(DATA / "cgf-geometric-cache.npz", allow_pickle=False)
    template = cache["template"].astype(float)
    triangles = cache["triangles"].astype(np.int64)
    predictions = {}
    for split, path in (("train", ROOT / "artifacts/paper_studies/b0_oof_predictions.json"),
                        ("locked", ROOT / "artifacts/paper_studies/b0_locked_predictions.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        predictions[split] = {int(row["subject"]): np.asarray(row["depth4Positions"], dtype=float).reshape(468, 3)
                              for row in doc["rows"]}

    def assemble(prefix: str, split: str) -> tuple[np.ndarray, ...]:
        ids = cache[f"{prefix}_b_subject"].astype(int)
        row_map = predictions[split]
        keep = np.asarray([int(s) in row_map for s in ids])
        meshes = np.stack([row_map[int(s)] for s in ids[keep]])
        targets = cache[f"{prefix}_b_target"][keep]
        refs = cache[f"{prefix}_b_ref_ratio"][keep].astype(float)
        subjects = ids[keep]
        mesh_ratio = np.linalg.norm(meshes[:, 129] - meshes[:, 358], axis=1) / np.maximum(
            np.linalg.norm(meshes[:, 133] - meshes[:, 362], axis=1), 1e-8)
        mapped_ratio = np.linalg.norm(targets[:, 129] - targets[:, 358], axis=1) / np.maximum(
            np.linalg.norm(targets[:, 133] - targets[:, 362], axis=1), 1e-8)
        return subjects, meshes, refs, mesh_ratio, mapped_ratio

    train = assemble("tr", "train")
    locked = assemble("va", "locked")
    train_subjects, train_meshes, train_refs, train_ratio, train_mapped = train
    if len(train_subjects) != 232 or len(locked[0]) != 11:
        raise ValueError(f"Expected 232 OOF and 11 locked B0 rows; got {len(train_subjects)} and {len(locked[0])}")

    # Each OOF row receives a barycentric readout fitted without its subject.
    groups = train_subjects.copy()
    folds = GroupKFold(n_splits=5)
    train_bary = np.empty(len(train_subjects), dtype=float)
    fold_ids = np.empty(len(train_subjects), dtype=int)
    for fold, (fit_i, test_i) in enumerate(folds.split(train_meshes, groups=groups)):
        readout = BarycentricAnthropometricReadout().fit(train_meshes[fit_i], train_refs[fit_i], template, triangles)
        train_bary[test_i] = readout.predict_ratios(train_meshes[test_i])
        fold_ids[test_i] = fold
    locked_readout = BarycentricAnthropometricReadout().fit(train_meshes, train_refs, template, triangles)
    locked_bary = locked_readout.predict_ratios(locked[1])

    rng = np.random.default_rng(20261225)
    def metrics(block: tuple[np.ndarray, ...], bary_ratio: np.ndarray) -> dict:
        subjects, meshes, refs, pred_ratio, mapped_ratio = block
        direct_ape = np.abs(pred_ratio / refs - 1) * 100
        mapped_ape = np.abs(pred_ratio / mapped_ratio - 1) * 100
        bary_ape = np.abs(bary_ratio / refs - 1) * 100
        direct_signed = (pred_ratio / refs - 1) * 100
        mapped_signed = (pred_ratio / mapped_ratio - 1) * 100
        def ci(values: np.ndarray) -> list[float]:
            boot = np.asarray([values[rng.integers(0, len(values), len(values))].mean() for _ in range(bootstrap)])
            return [float(x) for x in np.quantile(boot, [.025, .975])]
        return {"subjects": int(len(subjects)),
                "meanApePercent": {"directScan": float(direct_ape.mean()), "mapped468": float(mapped_ape.mean()),
                                   "trainOnlyBaryRef": float(bary_ape.mean())},
                "bootstrap95CiPercent": {"directScan": ci(direct_ape), "mapped468": ci(mapped_ape), "trainOnlyBaryRef": ci(bary_ape)},
                "pairedContrastsPp": {
                    "directMinusMapped": {"mean": float(np.mean(direct_ape-mapped_ape)), "ci95": ci(direct_ape-mapped_ape)},
                    "directMinusBaryRef": {"mean": float(np.mean(direct_ape-bary_ape)), "ci95": ci(direct_ape-bary_ape)},
                    "mappedMinusBaryRef": {"mean": float(np.mean(mapped_ape-bary_ape)), "ci95": ci(mapped_ape-bary_ape)}},
                "signedRelativeErrorPercent": {
                    "directScanMean": float(direct_signed.mean()),
                    "mapped468Mean": float(mapped_signed.mean()),
                    "directMinusMapped": {"mean": float(np.mean(direct_signed-mapped_signed)),
                                          "ci95": ci(direct_signed-mapped_signed)}},
                "targetSwapDirectionCounts": {"subjectsMappedTargetHasLowerApe": int(np.sum(mapped_ape < direct_ape)),
                                               "subjectsMappedTargetHasHigherApe": int(np.sum(mapped_ape > direct_ape)),
                                               "ties": int(np.sum(mapped_ape == direct_ape))},
                "subjectCounterfactualRows": [{"subject": int(subject), "predictedRatio": float(pred),
                    "directScanRatio": float(ref), "mapped468TargetRatio": float(mapped),
                    "directSignedRelativeErrorPercent": float(sd), "mappedSignedRelativeErrorPercent": float(sm),
                    "directApePercent": float(ad), "mappedApePercent": float(am),
                    "directMinusMappedApePp": float(ad-am)}
                    for subject, pred, ref, mapped, sd, sm, ad, am in
                    zip(subjects, pred_ratio, refs, mapped_ratio, direct_signed, mapped_signed, direct_ape, mapped_ape, strict=True)],
                "meanMappedTargetApeAgainstScanPercent": float(np.mean(np.abs(mapped_ratio / refs - 1) * 100)),
                "folds": fold_ids.tolist() if len(subjects) == len(fold_ids) else None}
    result = {"study": "B0 ratio-gap target propagation and train-only detached baryRef readout",
              "protocol": "B0 Face Studio predictions are held fixed. Direct ratio uses registered scan reference anchors; mapped ratio uses target ratios read from the corresponding mapped 468 target. OOF baryRef weights are fitted within each subject-disjoint training fold and applied only to its held-out fold. Locked baryRef weights are fitted on all 232 training subjects and applied once to the 11 locked subjects.",
              "bootstrapResamples": bootstrap,
              "train_oof": metrics(train, train_bary), "locked_validation": metrics(locked, locked_bary),
              "interpretation": "For each subject, direct-minus-mapped is the exact paired score change caused by replacing the registered continuous-scan ratio target with the mapped-468 target while holding the B0 prediction fixed. Thus the entire reported paired score difference is target-definition sensitivity by construction, and the endpoint-shift rows quantify the deterministic anchor mapping change. Because APE contains an absolute value, this score difference cannot be partitioned additively into chordal inset and continuous-surface reconstruction-error shares. BaryRef closure is evaluated separately with train-only readout fitting."}
    transfer_path = ROOT / "artifacts/paper_studies/uv_chordal_anchor_ratio_propagation.json"
    transfer = json.loads(transfer_path.read_text(encoding="utf-8"))
    transfer_summary = {}
    for split_name, source_name in (("train_oof", "train"), ("locked_validation", "validation")):
        selected = [row for row in transfer["rows"] if row["split"] == source_name]
        def sample(key: str) -> np.ndarray:
            return np.asarray([row[key] for row in selected], dtype=float)
        fields = {"ratioShiftPercent": sample("ratioShiftPercent"),
                  "alarWidthMappedMinusScanMm": sample("mappedTargetWidthMm") - sample("directScanWidthMm"),
                  "icdMappedMinusScanMm": sample("mappedTargetIcdMm") - sample("directScanIcdMm"),
                  "endpointMeanDisplacementMm": np.asarray([np.mean(row["anchorNormsMm"]) for row in selected])}
        transfer_summary[split_name] = {}
        for name, values in fields.items():
            boot = np.asarray([values[rng.integers(0, len(values), len(values))].mean() for _ in range(bootstrap)])
            transfer_summary[split_name][name] = {"mean": float(values.mean()),
                "ci95": [float(x) for x in np.quantile(boot, [.025, .975])]}
        transfer_summary[split_name]["subjects"] = len(selected)
    result["mappedAnchorTransfer"] = transfer_summary
    output_path = output if output.is_absolute() else ROOT / output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path.relative_to(ROOT)}")


def export_v3_locked_predictions(output: Path) -> None:
    """Replay the frozen CGF-v3 Full checkpoint on 11 locked geometric-cache rows."""
    import sys
    sys.path.insert(0, str(ROOT / "research"))
    import run_cgf_v3_all_external as v3

    cache = np.load(DATA / "cgf-geometric-cache.npz", allow_pickle=False)
    references = json.loads((DATA / "realdenseface-av256-validation" / "reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
    enc, fusion, refiner, _, alpha, faces, adj, rigid, ckpt = v3.load_v3_ckpt("CGF-v3-Full")
    rows = []
    for i, subject_value in enumerate(cache["va_b_subject"]):
        subject = int(subject_value)
        reference = references[str(subject)]
        prediction, _, flips, _ = v3.infer_single_v3(
            enc, fusion, refiner, cache["va_b_X"][i].copy(), cache["va_b_X_views"][i].copy(),
            cache["va_b_d_rays"][i].copy(), cache["va_b_vis"][i].copy(),
            cache["va_b_m_full"][i].astype(np.float64), cache["va_b_m_loo"][i].copy(),
            alpha, faces, adj, rigid, domain="rdf", eta_perp=0.0, use_ood=True)
        if flips != 0:
            raise AssertionError(f"CGF-v3 Full locked subject {subject} had {flips} topology flips")
        rows.append({"subject": subject, "sourceSubject": reference["source_subject"],
                     "sourceFrame": reference["source_frame"],
                     "referencePointsWorld": reference["reference_points_world"],
                     "referenceRatio": float(reference["ratio"]),
                     "depth4Positions": prediction.tolist(), "topologyFlips": flips})
    destination = output if output.is_absolute() else ROOT / output
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"dataset": "RealDenseFace-Ava256", "model": "CGF-v3-Full",
        "checkpoint": str((ROOT / "artifacts/cgf_v3_checkpoints/CGF-v3-Full.pt").relative_to(ROOT)),
        "split": "locked validation; 11 subjects; evaluation only", "subjects": len(rows),
        "topologyFlips": 0, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {destination.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--method", choices=["depth1", "depth4"], default="depth4")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "paper_studies" / "dense_scan_surface.json")
    parser.add_argument("--template-sliding-analysis", action="store_true",
                        help="Run subject-level sheet/ridge tangent association analysis and exit")
    parser.add_argument("--chordal-baryref-analysis", action="store_true",
                        help="Run same-prediction B0 ratio target and train-only baryRef analysis and exit")
    parser.add_argument("--export-v3-locked-predictions", action="store_true",
                        help="Run frozen CGF-v3 Full inference on the 11 locked cached inputs and exit")
    parser.add_argument("--sliding-output", type=Path,
                        default=ROOT / "artifacts" / "paper_studies" / "tangent_template_sliding_association.json")
    parser.add_argument("--also-predictions", type=Path, nargs="*", default=[],
                        help="Additional prediction JSONs to combine for the optional sliding analysis")
    args = parser.parse_args()
    if args.chordal_baryref_analysis:
        chordal_baryref_analysis(args.bootstrap, args.output)
        return
    if args.export_v3_locked_predictions:
        export_v3_locked_predictions(args.output)
        return
    model = json.loads(args.predictions.read_text(encoding="utf-8"))
    if args.template_sliding_analysis:
        combined = list(model["rows"])
        seen = {str(row["sourceSubject"]) for row in combined}
        for extra_path in args.also_predictions:
            extra = json.loads(extra_path.read_text(encoding="utf-8"))
            for row in extra["rows"]:
                if str(row["sourceSubject"]) in seen:
                    raise ValueError(f"Duplicate source identity across sliding-analysis inputs: {row['sourceSubject']}")
                seen.add(str(row["sourceSubject"]))
                combined.append(row)
        model = {**model, "rows": combined}
        template_sliding_analysis(model, args.method, args.sliding_output, args.bootstrap)
        return
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)
    flame = np.load(FLAME, allow_pickle=False)
    faces = flame["faces"].astype(np.int64)
    region_faces = flame["key_region_faces"].astype(np.int64)
    subjects = []
    for item in model["rows"]:
        registration = np.load(REGISTRATIONS / f"{item['sourceSubject']}.npz", allow_pickle=False)
        matches = np.flatnonzero(registration["frame_ids"].astype(str) == str(item["sourceFrame"]))
        if len(matches) != 1:
            raise ValueError(f"Expected unique registered frame for {item['subject']}")
        scan = registration["vertices_world"][int(matches[0])].astype(float)
        anchor_target = np.asarray(item["referencePointsWorld"], dtype=float)
        raw = np.asarray(item[f"{args.method}Positions"], dtype=float).reshape(-1, 3) * 10
        rotation, scale, translation = similarity(raw[ANCHORS], anchor_target)
        prediction = scale * raw @ rotation + translation
        scan_triangles = scan[faces]
        point_error, closest, nearest_face = point_triangle_distance(prediction, scan_triangles)
        normal = np.cross(scan[faces[:, 1]]-scan[faces[:, 0]], scan[faces[:, 2]]-scan[faces[:, 0]])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        n = normal[nearest_face]
        displacement = prediction - closest
        signed_normal = np.sum(displacement*n, axis=1)
        tangent = displacement - signed_normal[:, None]*n
        face_distance, _, _ = point_triangle_distance(prediction, scan[region_faces])
        cache = np.load(DATA / "cgf-geometric-cache.npz", allow_pickle=False)
        labels = cache["region_labels"]
        upper = np.flatnonzero(np.isin(labels, [0, 1, 2]))
        icp_prediction, icp_iterations = upper_face_icp(prediction, scan_triangles, upper)
        icp_error, _, _ = point_triangle_distance(icp_prediction, scan_triangles)
        icp_regions = {}
        before_regions = {}
        region_boot_values = {}
        for region_id, region_name in enumerate(cache["region_names"]):
            region_mask = labels == region_id
            distances_before = point_error[region_mask]
            distances_after = icp_error[region_mask]
            key = str(region_name)
            before_regions[key] = float(distances_before.mean())
            icp_regions[key] = float(distances_after.mean())
            region_boot_values[key] = {"before": float(distances_before.mean()), "after": float(distances_after.mean())}
        subjects.append({"subject": item["subject"], "pointToSurfaceMeanMm": float(point_error.mean()),
                         "regionsPointToSurfaceBeforeIcpMm": before_regions,
                         "upperFaceIcpPointToSurfaceMeanMm": float(icp_error.mean()),
                         "upperFaceIcpRegionsMm": icp_regions, "upperFaceIcpIterations": icp_iterations,
                         "regionFacePointToSurfaceMeanMm": float(face_distance.mean()),
                         "normalRmseMm": float(np.sqrt(np.mean(signed_normal**2))),
                         "tangentRmseMm": float(np.sqrt(np.mean(np.sum(tangent**2, axis=1)))),
                         "normalMeanSquaredMm2": float(np.mean(signed_normal**2)),
                         "tangentMeanSquaredMm2": float(np.mean(np.sum(tangent**2, axis=1))),
                         "normalSquaredFraction": float(np.sum(signed_normal**2)/(np.sum(signed_normal**2)+np.sum(tangent**2)+1e-12)),
                         "meanDistanceMm": float(point_error.mean())})
        print(f"subject {item['subject']}: surface {point_error.mean():.3f} mm, normal {subjects[-1]['normalRmseMm']:.3f}, tangent {subjects[-1]['tangentRmseMm']:.3f}", flush=True)
    rng = np.random.default_rng(20261226)
    values = np.array([row["pointToSurfaceMeanMm"] for row in subjects])
    icp_values = np.array([row["upperFaceIcpPointToSurfaceMeanMm"] for row in subjects])
    normal_energy = np.array([row["normalMeanSquaredMm2"] for row in subjects])
    tangent_energy = np.array([row["tangentMeanSquaredMm2"] for row in subjects])
    variance_share = normal_energy / np.maximum(normal_energy + tangent_energy, 1e-12)
    paired_variance_boot = np.empty(args.bootstrap)
    for sample in range(args.bootstrap):
        chosen = rng.integers(0, len(subjects), len(subjects))
        n_energy, t_energy = normal_energy[chosen].mean(), tangent_energy[chosen].mean()
        paired_variance_boot[sample] = n_energy / max(n_energy + t_energy, 1e-12)
    region_summary = {}
    for region_name in [str(x) for x in np.load(DATA / "cgf-geometric-cache.npz", allow_pickle=False)["region_names"]]:
        before = np.array([row["regionsPointToSurfaceBeforeIcpMm"][region_name] for row in subjects])
        after = np.array([row["upperFaceIcpRegionsMm"][region_name] for row in subjects])
        region_summary[region_name] = {"beforeIcpMeanMm": float(before.mean()), "beforeIcpBootstrap95CiMm": boot_ci(before, rng, args.bootstrap),
                                      "afterIcpMeanMm": float(after.mean()), "afterIcpBootstrap95CiMm": boot_ci(after, rng, args.bootstrap)}
    result = {"dataset": model["dataset"], "executionDevice": str(DEVICE), "peakCudaAllocatedMiB": float(torch.cuda.max_memory_allocated(DEVICE)/(1024**2)) if DEVICE.type == "cuda" else None,
              "protocol": "Scan-derived four-anchor similarity initialization, followed by rigid upper-face ICP using canonical forehead and eye regions. Exact closest-point-to-triangle algorithm in chunked float32 Torch CUDA (or CPU fallback) from each predicted 468 vertex to registered 5,023-vertex FLAME triangles. Region-face result uses the provided key_region_faces topology. Local normal/tangent decomposition uses the closest triangle's normal.",
              "predictionMethod": args.method, "subjects": subjects, "subjectMeanPointToSurfaceMm": float(values.mean()),
              "subjectBootstrap95CiMm": boot_ci(values, rng, args.bootstrap), "upperFaceIcpSubjectMeanPointToSurfaceMm": float(icp_values.mean()),
              "upperFaceIcpSubjectBootstrap95CiMm": boot_ci(icp_values, rng, args.bootstrap), "bootstrapResamples": args.bootstrap,
              "normalTangentDecomposition": {"estimand": "subject-paired bootstrap of mean per-subject squared displacement energies; reported share is normal energy divided by normal plus tangent energy",
                  "meanNormalRmseMm": float(np.mean(np.sqrt(normal_energy))),
                  "meanTangentRmseMm": float(np.mean(np.sqrt(tangent_energy))),
                  "meanNormalSquaredFraction": float(variance_share.mean()),
                  "pooledNormalSquaredFraction": float(normal_energy.mean() / max(normal_energy.mean() + tangent_energy.mean(), 1e-12)),
                  "pooledNormalSquaredFractionBootstrap95Ci": [float(x) for x in np.quantile(paired_variance_boot, [.025, .975])]},
              "regionPointToSurface": region_summary,
              "limitations": ["The supplied five-view prediction artifact covers 11 of 13 held-out validation identities. Subjects 3 and 4 have missing five-view FaceStudio replay rows, although their separate 24-camera candidate detector rows are available. The source-identity audit confirms the 13 validation identities are disjoint from the official training manifest.", "Upper-face ICP is a rigid refinement initialized by the four scan anchors. Its region mask is canonical forehead and eyes."]}
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

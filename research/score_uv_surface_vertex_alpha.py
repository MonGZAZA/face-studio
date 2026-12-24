"""Nested test of scan-learned per-vertex UVFaceFusion blend weights.

The candidate learns a canonical 468-vertex alpha field from aligned
FaceStudio/UVFaceFusion residuals. Shrinkage and graph smoothing are selected
inside subject-disjoint AST folds. The selected method is then transferred to
MultiFace without using its scan surfaces for fitting or selection.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
from benchmark_uv_surface_projection import (  # noqa: E402
    bootstrap_ci, canonical_fs, metrics, project_template, rigid_align, transfer_uv,
)
from dense_ply_io import read_ply  # noqa: E402
from score_dense_surface_ast import best_rigid_icp, chamfer, normalize, read_obj, sample  # noqa: E402
from score_3dmdlab_surface import transform_mesh  # noqa: E402
from score_3dmdlab_face_studio_surface import (  # noqa: E402
    surface_error, face_region_surface_error, uniform_surface,
)
import pickle  # noqa: E402
import trimesh  # noqa: E402

BASE_ALPHA = (0., .3, .6, 1.)
SHRINKAGE = (0., .25, .5, 1., 2., 4., 8.)
SMOOTH = (0., .25, .5)
SMOOTH_STEPS = (0, 1, 3)
SETTINGS = ([(base, shrink, 0., 0) for base in BASE_ALPHA for shrink in SHRINKAGE]
            + [(base, shrink, smooth, steps) for base in BASE_ALPHA
               for shrink in SHRINKAGE for smooth in SMOOTH[1:]
               for steps in SMOOTH_STEPS[1:]])


def graph_neighbors(faces: np.ndarray, n: int) -> list[np.ndarray]:
    neighbors = [set() for _ in range(n)]
    for a, b, c in faces:
        neighbors[a].update((int(b), int(c)))
        neighbors[b].update((int(a), int(c)))
        neighbors[c].update((int(a), int(b)))
    return [np.asarray(sorted(row), dtype=np.int64) for row in neighbors]


def smooth_alpha(alpha: np.ndarray, neighbors: list[np.ndarray], weight: float, steps: int) -> np.ndarray:
    result = alpha.copy()
    if weight <= 0 or steps <= 0:
        return result
    for _ in range(steps):
        mean = np.asarray([result[n].mean() if len(n) else result[i]
                           for i, n in enumerate(neighbors)])
        result = (1 - weight) * result + weight * mean
    return result


def fit_alpha(rows: list[dict], setting: tuple, neighbors: list[np.ndarray]) -> np.ndarray:
    base, shrink, smooth, steps = setting
    numerator = np.zeros(468, dtype=np.float64)
    denominator = np.zeros(468, dtype=np.float64)
    for row in rows:
        fs_aligned = rigid_align(row["fusion"], row["reference"])
        uv_aligned = rigid_align(row["uv"], row["reference"])
        delta = uv_aligned - fs_aligned
        residual = row["reference"] - fs_aligned
        numerator += np.einsum("ij,ij->i", delta, residual)
        denominator += np.einsum("ij,ij->i", delta, delta)
    raw = np.divide(numerator, denominator, out=np.full(468, base), where=denominator > 1e-12)
    alpha = base + (raw - base) / (1 + shrink)
    alpha = np.clip(alpha, 0, 1)
    return smooth_alpha(alpha, neighbors, smooth, steps)


def predict(fusion: np.ndarray, uv: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return fusion + alpha[:, None] * (uv - fusion)


def fold_select(train: list[dict], neighbors: list[np.ndarray]) -> tuple:
    folds = sorted(set(row["subject"] % 5 for row in train))
    if len(folds) < 3:
        raise ValueError("Need at least three inner subject folds")
    candidate_scores = []
    for setting in SETTINGS:
        validation_errors = []
        for inner_fold in folds:
            inner_train = [row for row in train if row["subject"] % 5 != inner_fold]
            inner_val = [row for row in train if row["subject"] % 5 == inner_fold]
            if not inner_val or len(inner_train) < 10:
                continue
            alpha = fit_alpha(inner_train, setting, neighbors)
            validation_errors.extend(metrics(predict(row["fusion"], row["uv"], alpha),
                                             row["reference"])["wholeVertexMm"]
                                     for row in inner_val)
        candidate_scores.append(float(np.mean(validation_errors)))
    return SETTINGS[int(np.argmin(candidate_scores))]


def read_ast(neighbors):
    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    truth = np.fromfile(DATA / "ast-face/registered.f32", dtype=np.float32).reshape(-1, 468, 3)
    source = json.loads((DATA / "five-view-mesh-predictions.json").read_text())
    dense_root = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    rows = []
    for item in source["rows"]:
        subject = int(item["subject"])
        fs = np.asarray(item["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        uv, faces = read_ply(dense_root / str(subject) / "result.ply")
        if not np.array_equal(faces, uv_faces):
            raise ValueError(f"Unexpected UV topology for AST subject {subject}")
        rows.append({"subject": subject, "fold": subject % 7, "fusion": fs,
                     "uv": transfer_uv(uv, faces, face_ids, bary, fs),
                     "reference": truth[subject].astype(np.float64)})
    return rows, uv_faces, mapping_distance


def main() -> None:
    fs_template, fs_faces = canonical_fs()
    neighbors = graph_neighbors(fs_faces, 468)
    rows, uv_faces, mapping_distance = read_ast(neighbors)
    outer = []
    for fold in range(7):
        train = [row for row in rows if row["fold"] != fold]
        test = [row for row in rows if row["fold"] == fold]
        setting = fold_select(train, neighbors)
        alpha = fit_alpha(train, setting, neighbors)
        for row in test:
            baseline = metrics(row["fusion"], row["reference"])
            candidate = metrics(predict(row["fusion"], row["uv"], alpha), row["reference"])
            template_trust = np.exp(-.5 * (mapping_distance / .1) ** 2)
            template_candidate = metrics(predict(row["fusion"], row["uv"], .6 * template_trust), row["reference"])
            outer.append({"subject": row["subject"], "fold": fold, "setting": setting,
                          "baseline": baseline, "candidate": candidate, "templateCandidate": template_candidate,
                          "alphaMean": float(alpha.mean()), "alphaStd": float(alpha.std()),
                          "alphaMin": float(alpha.min()), "alphaMax": float(alpha.max())})

    full_setting = fold_select(rows, neighbors)
    full_alpha = fit_alpha(rows, full_setting, neighbors)
    base = np.asarray([r["baseline"]["wholeVertexMm"] for r in sorted(outer, key=lambda x: x["subject"])])
    candidate = np.asarray([r["candidate"]["wholeVertexMm"] for r in sorted(outer, key=lambda x: x["subject"])])
    delta = candidate - base

    # Frozen transfer to independent MultiFace scan surfaces.
    inputs = json.loads((DATA / "multiface-uv-surface-projection-inputs.json").read_text())
    face_ids, bary, _ = project_template(fs_template, read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")[0], uv_faces)
    mf_rows = []
    for item in inputs["rows"]:
        dataset, subject = item["dataset"], int(item["subject"])
        uv_path = DATA / "dense-benchmark/uvfacefusion" / f"{dataset}-all/subjects/{subject}/result.ply"
        uv, faces = read_ply(uv_path)
        if not np.array_equal(faces, uv_faces):
            raise ValueError(f"Unexpected UV topology for {dataset}/{subject}")
        fs = np.asarray(item["positionsCm"], dtype=np.float64).reshape(468, 3)
        uv_on_fs = transfer_uv(uv, faces, face_ids, bary, fs)
        pred = predict(fs, uv_on_fs, full_alpha)
        template_trust = np.exp(-.5 * (mapping_distance / .1) ** 2)
        template_pred = predict(fs, uv_on_fs, .6 * template_trust)
        reference = read_obj(DATA / dataset / "reference-surfaces" / f"{subject}.obj")
        target = sample(reference, 12_000, 7000 + subject)
        results = {}
        for offset, (name, vertices, triangles) in enumerate((
            ("Face Studio", fs, fs_faces), ("template-distance blend", template_pred, fs_faces),
            ("per-vertex blend", pred, fs_faces),
            ("UVFaceFusion", uv, uv_faces),
        )):
            points = sample(vertices, 12_000, 8000 + subject + offset * 100_000)
            points, _ = normalize(points, target)
            aligned, _ = best_rigid_icp(points, target)
            results[name] = chamfer(aligned, target, unit_to_mm=1.0)
        mf_rows.append({"dataset": dataset, "subject": subject, "metrics": results})

    # Independent iBUG 3dMDLab transfer. Freeze the AST-learned field and
    # compare it with both Face Studio and the prior template-distance blend.
    fs_data = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text())
    fs_by_id = {int(r["subject"]): r for r in fs_data["rows"]}
    manifest = json.loads((DATA / "3dmdlab-real/input-manifest.json").read_text())["rows"]
    uv_dir = DATA / "dense-benchmark/uvfacefusion/3dmdlab-real-all/subjects"
    with (ROOT / "research/external/itwmm/evaluation/lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm_indices = np.asarray(pickle.load(stream), dtype=np.int64)
    scan_stable_ids = np.asarray([36, 39, 42, 45, 48, 54, 8])
    template_trust = np.exp(-.5 * (mapping_distance / .1) ** 2)
    ibug_rows = []
    for manifest_row in manifest:
        subject = int(manifest_row["subject"])
        fs = np.asarray(fs_by_id[subject]["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        uv, faces = read_ply(uv_dir / str(subject) / "result.ply")
        if not np.array_equal(faces, uv_faces):
            raise ValueError(f"Unexpected UV topology for 3dMDLab subject {subject}")
        uv_on_fs = transfer_uv(uv, faces, face_ids, bary, fs)
        ibug_vertex_candidate = predict(fs, uv_on_fs, full_alpha)
        template_candidate = predict(fs, uv_on_fs, .6 * template_trust)
        for scan_row in manifest_row["reference_scans"]:
            scan_mesh = trimesh.load(DATA / "3dmdlab-real" / scan_row["scan"], force="mesh", process=False)
            scan_landmarks = np.asarray(scan_mesh.vertices)[lsfm_indices]
            stable = scan_landmarks[scan_stable_ids]
            ratio_anchors = scan_landmarks[np.asarray([31, 35, 39, 42])]
            scan_ratio = float(np.linalg.norm(ratio_anchors[0] - ratio_anchors[1]) /
                               np.linalg.norm(ratio_anchors[2] - ratio_anchors[3]))
            scan_vertices = np.asarray(scan_mesh.vertices)
            scan_sample = uniform_surface(scan_vertices, np.asarray(scan_mesh.faces), 7182 + subject)
            iwd = float(np.linalg.norm(ratio_anchors[2] - ratio_anchors[3]))
            nose = ratio_anchors[:2].mean(axis=0)
            row = {"subject": subject, "captureKey": scan_row["capture_key"], "scanRatio": scan_ratio}
            for name, pred in (("baseline", fs), ("templateBlend", template_candidate), ("perVertex", ibug_vertex_candidate)):
                aligned = transform_mesh(pred, pred[np.asarray([33,133,362,263,61,291,152])], stable)
                scan_sample_pred = uniform_surface(aligned, fs_faces, 20261222 + subject)
                pred_ratio = float(np.linalg.norm(pred[129] - pred[358]) / np.linalg.norm(pred[133] - pred[362]))
                row[f"{name}RatioErrorPercent"] = abs(pred_ratio / scan_ratio - 1) * 100
                row[f"{name}NoseSurface"] = surface_error(scan_sample_pred, scan_sample, nose, iwd)
                row[f"{name}FaceSurface"] = face_region_surface_error(scan_sample_pred, scan_sample, scan_landmarks, iwd)
            ibug_rows.append(row)

    mf_delta = np.asarray([r["metrics"]["per-vertex blend"]["chamfer_l1_mm"]
                           - r["metrics"]["Face Studio"]["chamfer_l1_mm"] for r in mf_rows])
    mf_template_delta = np.asarray([r["metrics"]["template-distance blend"]["chamfer_l1_mm"]
                                    - r["metrics"]["Face Studio"]["chamfer_l1_mm"] for r in mf_rows])
    mf_new_vs_template_delta = np.asarray([r["metrics"]["per-vertex blend"]["chamfer_l1_mm"]
                                           - r["metrics"]["template-distance blend"]["chamfer_l1_mm"] for r in mf_rows])
    template_candidate = np.asarray([r["templateCandidate"]["wholeVertexMm"]
                                     for r in sorted(outer, key=lambda x: x["subject"])])
    new_vs_template_delta = candidate - template_candidate
    ibug_summary = {}
    for metric in ("RatioErrorPercent", "NoseSurface", "FaceSurface"):
        for region_metric in (("baseline", "templateBlend", "perVertex") if metric == "RatioErrorPercent" else
                              ("baseline", "templateBlend", "perVertex")):
            field = region_metric + metric if metric == "RatioErrorPercent" else region_metric + metric
            by_subject = {s: float(np.mean([r[field]["symmetricChamferMeanPercentIwd"] if metric != "RatioErrorPercent" else r[field]
                                             for r in ibug_rows if r["subject"] == s]))
                          for s in sorted({r["subject"] for r in ibug_rows})}
            ibug_summary[field] = float(np.mean(list(by_subject.values())))
        for method in ("templateBlend", "perVertex"):
            field = method + metric if metric == "RatioErrorPercent" else method + metric
            base_field = "baseline" + metric
            by_subject_delta = np.asarray([np.mean([r[field]["symmetricChamferMeanPercentIwd"] if metric != "RatioErrorPercent" else r[field]
                                                    for r in ibug_rows if r["subject"] == s]) -
                                           np.mean([r[base_field]["symmetricChamferMeanPercentIwd"] if metric != "RatioErrorPercent" else r[base_field]
                                                    for r in ibug_rows if r["subject"] == s])
                                           for s in sorted({r["subject"] for r in ibug_rows})])
            ibug_summary[field + "MinusBaseline"] = {"mean": float(by_subject_delta.mean()),
                "ci95": bootstrap_ci(by_subject_delta, seed=20261224), "subjectsImproved": int(np.sum(by_subject_delta < 0))}
    output = {
        "protocol": "Nested seven-fold AST subject CV. Per-vertex UV alpha is fit from training-only aligned residuals, shrunk toward a fold-selected global alpha and optionally smoothed on the 468-mesh graph. Shrinkage, smoothing and base alpha are selected by five-fold inner subject CV. Full-AST hyperparameters and vertex field are frozen for six MultiFace scan-surface evaluations.",
        "astSubjects": len(rows), "outerSelections": [{"subject": r["subject"], "fold": r["fold"],
                                                         "setting": r["setting"], "alphaMean": r["alphaMean"],
                                                         "alphaStd": r["alphaStd"], "alphaMin": r["alphaMin"],
                                                         "alphaMax": r["alphaMax"]} for r in outer],
        "astNested": {"baselineWholeVertexMm": float(base.mean()),
                      "candidateWholeVertexMm": float(candidate.mean()),
                      "pairedDeltaMm": float(delta.mean()), "pairedBootstrap95CiMm": bootstrap_ci(delta),
                      "subjectsImproved": int(np.sum(delta < 0)),
                      "templateBlendWholeVertexMm": float(template_candidate.mean()),
                      "newMinusTemplateBlendMm": float(new_vs_template_delta.mean()),
                      "newMinusTemplateBlendCi95Mm": bootstrap_ci(new_vs_template_delta),
                      "subjectsImprovedVsTemplateBlend": int(np.sum(new_vs_template_delta < 0)),
                      "baselineAlarWidthMaeMm": float(np.mean([r["baseline"]["alarWidthAbsErrorMm"] for r in outer])),
                      "candidateAlarWidthMaeMm": float(np.mean([r["candidate"]["alarWidthAbsErrorMm"] for r in outer])),
                      "templateBlendAlarWidthMaeMm": float(np.mean([r["templateCandidate"]["alarWidthAbsErrorMm"] for r in outer])),
                      "baselineRatioMapePercent": float(np.mean([r["baseline"]["ratioMapePercent"] for r in outer])),
                      "candidateRatioMapePercent": float(np.mean([r["candidate"]["ratioMapePercent"] for r in outer])),
                      "templateBlendRatioMapePercent": float(np.mean([r["templateCandidate"]["ratioMapePercent"] for r in outer]))},
        "fullAstSetting": full_setting,
        "fullAlphaField": {"mean": float(full_alpha.mean()), "std": float(full_alpha.std()),
                           "min": float(full_alpha.min()), "max": float(full_alpha.max()),
                           "values": full_alpha.tolist()},
        "multiface": {"subjects": len(mf_rows),
                      "baselineChamferL1Mm": float(np.mean([r["metrics"]["Face Studio"]["chamfer_l1_mm"] for r in mf_rows])),
                      "candidateChamferL1Mm": float(np.mean([r["metrics"]["per-vertex blend"]["chamfer_l1_mm"] for r in mf_rows])),
                      "pairedDeltaMm": float(mf_delta.mean()),
                      "pairedBootstrap95CiMm": bootstrap_ci(mf_delta, seed=20261223),
                      "subjectsImproved": int(np.sum(mf_delta < 0)),
                      "templateBlendChamferL1Mm": float(np.mean([r["metrics"]["template-distance blend"]["chamfer_l1_mm"] for r in mf_rows])),
                      "templateBlendDeltaMm": float(mf_template_delta.mean()),
                      "newMinusTemplateBlendDeltaMm": float(mf_new_vs_template_delta.mean()),
                      "newMinusTemplateBlendCi95Mm": bootstrap_ci(mf_new_vs_template_delta, seed=20261223),
                      "subjectsImprovedVsTemplateBlend": int(np.sum(mf_new_vs_template_delta < 0)),
                      "perSubject": mf_rows},
        "ibug3dmdlab": {"subjects": len({r["subject"] for r in ibug_rows}), "scans": len(ibug_rows),
                        "selectionUsesScans": False, "rows": ibug_rows, "summary": ibug_summary},
    }
    path = DATA / "dense-benchmark/uv-surface-vertex-alpha.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in output.items() if k != "fullAlphaField" and k != "outerSelections"}, indent=2))


if __name__ == "__main__":
    main()

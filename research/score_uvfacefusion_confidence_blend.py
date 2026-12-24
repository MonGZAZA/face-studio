"""Nested AST selection of a UVFaceFusion-confidence-weighted mesh blend.

The candidate only changes the research blend between current Face Studio and
the already reconstructed UVFaceFusion mesh. Fold selection uses AST subjects;
the independent MultiFace scan surfaces are scored only after freezing the
full-AST setting.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np
import trimesh
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
from benchmark_uv_surface_projection import (  # noqa: E402
    bootstrap_ci, canonical_fs, metrics, project_template, rigid_align, transfer_uv,
)
from dense_ply_io import read_ply  # noqa: E402
from score_dense_surface_ast import best_rigid_icp, chamfer, normalize, read_obj, sample  # noqa: E402
from score_uvfacefusion_confidence_probe import sample_bilinear  # noqa: E402

ALPHA = np.arange(0, 1.0001, .1)
GAMMA = (.5, 1., 2., 4.)


def canonical_uv_at_fs_vertices(face_ids, bary, uv_faces, uv_coords):
    triangles = uv_coords[uv_faces[face_ids]]
    return np.einsum("ij,ijk->ik", bary, triangles)


def main() -> None:
    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    vertex_uv = canonical_uv_at_fs_vertices(face_ids, bary, uv_faces, uv_coords)

    prediction_data = json.loads((DATA / "five-view-mesh-predictions.json").read_text())
    truth = np.fromfile(DATA / "ast-face/registered.f32", dtype=np.float32).reshape(-1, 468, 3)
    dense_root = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    probe_root = DATA / "dense-benchmark/uvfacefusion/confidence-probe/all"
    ast = []
    for source in prediction_data["rows"]:
        subject = int(source["subject"])
        sidecar = probe_root / str(subject) / "fusion-diagnostics.npz"
        if not sidecar.is_file():
            continue
        fs = np.asarray(source["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        uv_vertices, uv_faces_actual = read_ply(dense_root / str(subject) / "result.ply")
        if not np.array_equal(uv_faces_actual, uv_faces):
            raise ValueError(f"Unexpected UV topology for AST subject {subject}")
        uv_on_fs = transfer_uv(uv_vertices, uv_faces, face_ids, bary, fs)
        reference = truth[subject].astype(np.float64)
        base_metric = metrics(fs, reference)
        uv_metric = metrics(uv_on_fs, reference)
        with np.load(sidecar, allow_pickle=False) as archive:
            signal = {key: sample_bilinear(archive[key], vertex_uv) for key in archive.files}
        ast.append({"subject": subject, "fold": subject % 7, "fusion": fs,
                    "uv": uv_on_fs, "reference": reference, "signal": signal,
                    "base": base_metric, "uvMetric": uv_metric})

    if len(ast) < 70:
        raise RuntimeError(f"Full AST pass is incomplete: only {len(ast)} sidecars are available")

    settings = [("template", "canonicalDistance", 0., alpha, scale)
                for alpha in ALPHA for scale in (.02, .04, .06, .10, .20, 1e6)]
    keys = sorted(set.intersection(*(set(row["signal"]) for row in ast)))
    for key in keys:
        direction = -1. if key.endswith("uncertainty") else 1.
        for flip in (False, True):
            effective_direction = -direction if flip else direction
            for gamma in GAMMA:
                for alpha in ALPHA:
                    settings.append(("learned", key, effective_direction, alpha, gamma))

    metric_cache: list[dict[tuple, dict]] = []
    for row in ast:
        per_setting = {}
        for mode, key, direction, alpha, scale in settings:
            if mode == "template":
                trust = np.exp(-.5 * (mapping_distance / scale) ** 2)
            else:
                ranks = (rankdata(row["signal"][key], method="average") - 1) / (len(row["signal"][key]) - 1)
                trust = ranks if direction > 0 else 1 - ranks
                trust = np.maximum(trust, 0) ** scale
            candidate = row["fusion"] + alpha * trust[:, None] * (row["uv"] - row["fusion"])
            per_setting[(mode, key, direction, alpha, scale)] = metrics(candidate, row["reference"])
        metric_cache.append(per_setting)

    outer = []
    for fold in range(7):
        train = [i for i, row in enumerate(ast) if row["fold"] != fold]
        test = [i for i, row in enumerate(ast) if row["fold"] == fold]
        selected = min(settings, key=lambda setting: np.mean([
            metric_cache[i][setting]["wholeVertexMm"] for i in train]))
        for i in test:
            outer.append({"subject": ast[i]["subject"], "fold": fold, "selected": selected,
                          "baseline": ast[i]["base"], "candidate": metric_cache[i][selected]})

    full_setting = min(settings, key=lambda setting: np.mean([
        metric_cache[i][setting]["wholeVertexMm"] for i in range(len(ast))]))
    full_ast = [metric_cache[i][full_setting] for i in range(len(ast))]
    baseline_by_subject = {row["subject"]: row["base"]["wholeVertexMm"] for row in ast}
    candidate_by_subject = {row["subject"]: row["candidate"]["wholeVertexMm"] for row in outer}
    subjects_in_order = [row["subject"] for row in ast]
    ast_baseline = np.asarray([baseline_by_subject[subject] for subject in subjects_in_order])
    ast_candidate = np.asarray([candidate_by_subject[subject] for subject in subjects_in_order])
    paired_delta = ast_candidate - ast_baseline

    # Independent MultiFace transfer using the frozen full-AST setting.
    multiface_inputs = json.loads((DATA / "multiface-uv-surface-projection-inputs.json").read_text())
    mf_root = DATA / "dense-benchmark/uvfacefusion/confidence-probe"
    mf_rows = []
    for source in multiface_inputs["rows"]:
        dataset, subject = source["dataset"], int(source["subject"])
        run_name = f"{dataset}-all"
        sidecar = mf_root / run_name / str(subject) / "fusion-diagnostics.npz"
        if not sidecar.is_file():
            raise RuntimeError(f"Missing MultiFace confidence output: {sidecar}")
        uv_path = DATA / "dense-benchmark/uvfacefusion" / run_name / "subjects" / str(subject) / "result.ply"
        uv_vertices, uv_faces_actual = read_ply(uv_path)
        if not np.array_equal(uv_faces_actual, uv_faces):
            raise ValueError(f"Unexpected UV topology for {dataset}/{subject}")
        fs = np.asarray(source["positionsCm"], dtype=np.float64).reshape(468, 3)
        uv_on_fs = transfer_uv(uv_vertices, uv_faces, face_ids, bary, fs)
        with np.load(sidecar, allow_pickle=False) as archive:
            signal = {key: sample_bilinear(archive[key], vertex_uv) for key in archive.files}
        mode, key, direction, alpha, scale = full_setting
        if mode == "template":
            trust = np.exp(-.5 * (mapping_distance / scale) ** 2)
        else:
            ranks = (rankdata(signal[key], method="average") - 1) / (len(signal[key]) - 1)
            trust = (ranks if direction > 0 else 1 - ranks)
            trust = np.maximum(trust, 0) ** scale
        candidate = fs + alpha * trust[:, None] * (uv_on_fs - fs)
        scan = read_obj(DATA / dataset / "reference-surfaces" / f"{subject}.obj")
        target = sample(scan, 12_000, 7000 + subject)
        method_metrics = {}
        for offset, (name, vertices, faces) in enumerate((
            ("Face Studio", fs, fs_faces), ("confidence blend", candidate, fs_faces),
            ("UVFaceFusion", uv_vertices, uv_faces),
        )):
            cloud = sample(vertices, 12_000, 8000 + subject + offset * 100_000)
            cloud, _ = normalize(cloud, target)
            aligned, _ = best_rigid_icp(cloud, target)
            method_metrics[name] = chamfer(aligned, target, unit_to_mm=1.0)
        mf_rows.append({"dataset": dataset, "subject": subject, "metrics": method_metrics,
                        "baseline": method_metrics["Face Studio"]["chamfer_l1_mm"],
                        "candidate": method_metrics["confidence blend"]["chamfer_l1_mm"]})

    mf_delta = np.asarray([row["candidate"] - row["baseline"] for row in mf_rows])
    output = {
        "protocol": "Seven-fold subject-disjoint AST selection of alpha and a monotone rank-based UV confidence/uncertainty gate; frozen full-AST setting transferred to six MultiFace scan surfaces. AST uses fixed seven-point rigid alignment without scale or ICP; MultiFace retains its established normalized-ICP Chamfer diagnostic.",
        "astSubjects": len(ast),
        "fullAstSetting": full_setting,
        "astNested": {
            "baselineWholeVertexMm": float(ast_baseline.mean()),
            "candidateWholeVertexMm": float(ast_candidate.mean()),
            "pairedDeltaCandidateMinusBaselineMm": float(paired_delta.mean()),
            "pairedBootstrap95CiMm": bootstrap_ci(paired_delta),
            "subjectsImproved": int(np.sum(paired_delta < 0)),
            "outerSelections": [{"subject": row["subject"], "fold": row["fold"],
                                 "setting": row["selected"],
                                 "baselineWholeVertexMm": row["baseline"]["wholeVertexMm"],
                                 "candidateWholeVertexMm": row["candidate"]["wholeVertexMm"]}
                                for row in outer],
        },
        "fullAstSelectionMetrics": {"baselineMeanWholeVertexMm": float(ast_baseline.mean()),
                                    "candidateMeanWholeVertexMm": float(np.mean([x["wholeVertexMm"] for x in full_ast]))},
        "multiface": {"subjects": len(mf_rows), "baselineChamferL1Mm": float(np.mean([r["baseline"] for r in mf_rows])),
                      "candidateChamferL1Mm": float(np.mean([r["candidate"] for r in mf_rows])),
                      "pairedDeltaMm": float(mf_delta.mean()), "pairedBootstrap95CiMm": bootstrap_ci(mf_delta, seed=20261223),
                      "subjectsImproved": int(np.sum(mf_delta < 0)), "perSubject": mf_rows},
    }
    path = DATA / "dense-benchmark/uvfacefusion-confidence-blend.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key != "astNested"}, indent=2))
    print(json.dumps({"astNested": {key: value for key, value in output["astNested"].items() if key != "outerSelections"}}, indent=2))


if __name__ == "__main__":
    main()

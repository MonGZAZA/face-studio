"""Train a scan-supervised correction whose input is UVFaceFusion geometry."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from experiment_realdenseface_dense_cue_multiobjective_sweep import direct_metrics
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs, fit_model, predict, dense_shape
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
OUT = DATA / "uvfacefusion-native-mesh-correction-results.json"
MESH_DIR = DATA / "uvfacefusion-native-mesh-correction-meshes"
MULTIFACE_RAW = DATA / "realdenseface-shape-correction-multiface-predictions.json"
RIDGES = (.1, 1., 10., 100.)
RANKS = (25, 50, 75, 100)


def bootstrap(x: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(50_000, len(x)), replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(b, [.025, .975])]


def ratio_mape(pred: np.ndarray, targets: list[dict]) -> float:
    vals = [abs(ratio(p) / float(row["referenceRatio"]) - 1) * 100 for p, row in zip(pred, targets, strict=True)]
    return float(np.mean(vals))


def main() -> None:
    data = json.loads(TARGETS.read_text())
    tr, va = data["datasets"]["train"]["rows"], data["datasets"]["validation"]["rows"]
    x_fs = np.asarray([r["positionsCm"] for r in tr], dtype=float)
    y = np.asarray([corrected_target(r).reshape(-1) for r in tr], dtype=float)
    vx_fs = np.asarray([r["positionsCm"] for r in va], dtype=float)
    vy = np.asarray([corrected_target(r).reshape(-1) for r in va], dtype=float)
    uv, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    fs_template, fs_faces = canonical_fs()
    face_ids, bary, map_distance = project_template(fs_template, uv, uv_faces)
    train_root = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/subjects"
    val_root = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects"
    x = np.asarray([dense_shape(int(row["subject"]), train_root, face_ids, bary,
                    np.asarray(row["positionsCm"]).reshape(468, 3), uv_faces) for row in tr]).reshape(len(tr), -1)
    vx = np.asarray([dense_shape(int(row["subject"]), val_root, face_ids, bary,
                    np.asarray(row["positionsCm"]).reshape(468, 3), uv_faces) for row in va]).reshape(len(va), -1)
    subjects = np.asarray([int(r["subject"]) for r in tr])
    cv = []
    for rank in RANKS:
        for ridge in RIDGES:
            scores = []
            for fold in range(5):
                fit_idx = np.flatnonzero(subjects % 5 != fold)
                hold_idx = np.flatnonzero(subjects % 5 == fold)
                model = fit_model(x[fit_idx], y[fit_idx], x[fit_idx].reshape(-1, 468, 3),
                                  "coordinates", ridge, rank=rank)
                pred = predict(model, x[hold_idx], x[hold_idx].reshape(-1, 468, 3)).reshape(-1, 468, 3)
                for local, idx in enumerate(hold_idx):
                    scores.append({"subject": int(subjects[idx]),
                        "wholeVertexErrorMm": float(np.linalg.norm(pred[local]-y[idx].reshape(468,3),axis=1).mean()*10),
                        "ratioApePercent": float(abs(ratio(pred[local].reshape(-1))/tr[idx]["referenceRatio"]-1)*100)})
            cv.append({"rank": rank, "ridge": ridge,
                "wholeVertexErrorMm": float(np.mean([r["wholeVertexErrorMm"] for r in scores])),
                "ratioMapePercent": float(np.mean([r["ratioApePercent"] for r in scores]))})
    selected = min(cv, key=lambda r: r["wholeVertexErrorMm"])
    model = fit_model(x, y, x.reshape(-1,468,3), "coordinates", selected["ridge"], rank=selected["rank"])
    pred_val = predict(model, vx, vx.reshape(-1,468,3)).reshape(-1,468,3)
    MESH_DIR.mkdir(exist_ok=True)
    val_rows = []
    for i, row in enumerate(va):
        cand = direct_metrics(pred_val[i], row, vy[i])
        uvff = direct_metrics(vx[i], row, vy[i])
        raw = direct_metrics(vx_fs[i], row, vy[i])
        path = MESH_DIR / f"realdenseface-validation-{int(row['subject']):03d}.ply"
        write_ply(path, pred_val[i], fs_faces)
        val_rows.append({"subject": int(row["subject"]), "candidate": cand, "uvfacefusionMapped": uvff,
                         "rawFaceStudio": raw, "measurementsCm": measurements(pred_val[i]),
                         "meshPly": str(path.relative_to(DATA))})
    validation = {}
    for baseline in ("uvfacefusionMapped", "rawFaceStudio"):
        validation[baseline] = {}
        for metric in ("wholeVertexMeanMm", "nose12VertexMeanMm", "ratioApePercent"):
            delta = np.asarray([r["candidate"][metric]-r[baseline][metric] for r in val_rows])
            validation[baseline][metric] = {"candidateMean": float(np.mean([r["candidate"][metric] for r in val_rows])),
                "baselineMean": float(np.mean([r[baseline][metric] for r in val_rows])),
                "candidateMinusBaseline": float(delta.mean()), "ci95": bootstrap(delta, 20261310+len(validation[baseline]))}
    # Frozen transfer: no Multiface labels used in fit or configuration selection.
    full_model = model
    mf = json.loads(MULTIFACE_RAW.read_text())
    ext_rows = []
    for item in mf["rows"]:
        dataset, sid = item["dataset"], int(item["subject"])
        base = np.asarray(item["rawPositionsCm"], dtype=float).reshape(468,3)
        uv_path = DATA / "dense-benchmark/uvfacefusion" / f"{dataset}-all/subjects/{sid}/result.ply"
        uv_vertices, faces = read_ply(uv_path)
        if not np.array_equal(faces, uv_faces): raise ValueError(f"UV topology mismatch {dataset}/{sid}")
        mapped = np.einsum("ij,ijk->ik", bary, uv_vertices[uv_faces[face_ids]])
        from score_3dmdlab_surface import transform_mesh
        mapped = transform_mesh(mapped, mapped[np.asarray([33,133,362,263,61,291,152])], base[np.asarray([33,133,362,263,61,291,152])])
        candidate = predict(full_model, mapped.reshape(1,-1), mapped.reshape(1,468,3))[0].reshape(468,3)
        root = DATA / dataset
        manifest = json.loads((root/"input-manifest.json").read_text())
        capture = next(r for r in manifest["rows"] if int(r["subject"])==sid)
        marks = json.loads((root/"reference-marks.json").read_text())
        ref_points = __import__("score_spiga_ratio").reference(capture["annotation_photos"],
            [marks[item["identity"]][p["camera"]] for p in capture["annotation_photos"]])
        truth = float(np.linalg.norm(ref_points[0]-ref_points[1])/np.linalg.norm(ref_points[2]-ref_points[3]))
        candidate_ratio = ratio(candidate.reshape(-1)); uv_ratio = ratio(mapped.reshape(-1)); raw_ratio = ratio(base.reshape(-1))
        path = MESH_DIR / f"{dataset}-{sid}.ply"
        write_ply(path, candidate, fs_faces)
        ext_rows.append({"dataset":dataset,"subject":sid,"referenceRatio":truth,"candidateRatio":candidate_ratio,
            "uvfacefusionRatio":uv_ratio,"rawRatio":raw_ratio,
            "candidateApePercent":abs(candidate_ratio/truth-1)*100,
            "uvfacefusionApePercent":abs(uv_ratio/truth-1)*100,
            "rawApePercent":abs(raw_ratio/truth-1)*100,
            "measurementsCm":measurements(candidate.reshape(-1)),"meshPly":str(path.relative_to(DATA))})
    ext_errors={name:np.asarray([abs(r[f"{name}Ratio"]/r["referenceRatio"]-1)*100 for r in ext_rows])
                for name in ("candidate","uvfacefusion","raw")}
    ext_summary={name:float(vals.mean()) for name,vals in ext_errors.items()}
    ext_comparisons={}
    for baseline in ("uvfacefusion","raw"):
        delta=ext_errors["candidate"]-ext_errors[baseline]
        ext_comparisons[baseline]={"candidateMinusBaselineMapePp":float(delta.mean()),
            "ci95Pp":bootstrap(delta,20261340+len(ext_comparisons)),
            "subjectsImproved":int(np.sum(delta<0)),"subjectsWorse":int(np.sum(delta>0))}
    result={"hypothesis":"A frozen scan correction learned directly from UVFaceFusion-mapped geometry will preserve its strong surface shape while improving mesh-derived nasal measurements.",
      "trainingSubjects":len(tr),"validationSubjects":len(va),"selection":"Five-fold subject-held-out CV on RealDenseFace training identities selects PCA rank and ridge by whole-vertex error only. Multiface is frozen external evaluation.",
      "selected":selected,"trainCv":cv,"mappingDistance":{"mean":float(map_distance.mean()),"p95":float(np.quantile(map_distance,.95))},
      "validationComparisons":validation,"validationRows":val_rows,
      "multifaceExternal":{"subjects":len(ext_rows),"ratioMapePercent":ext_summary,
        "pairedRatioComparisons":ext_comparisons,"rows":ext_rows,
        "limitation":"Multiface has separate manual scan-derived landmarks for ratio. Full surface is evaluated by the separate fixed-anchor nasal-region diagnostic."}}
    OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("selected","validationComparisons","multifaceExternal")},indent=2))


if __name__ == "__main__": main()

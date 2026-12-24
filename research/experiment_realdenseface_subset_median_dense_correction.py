"""Train the dense scan corrector on scan-free median subset fusion inputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import dense_shape, fit_model, predict, canonical_fs
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_realdenseface_shape_correction_surface import similarity_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SUBSET_INPUTS = DATA / "realdenseface-view-subset-scan-ablation.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
TRAIN_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/subjects"
VAL_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects"
OUT = DATA / "realdenseface-median-dense-correction-predictions.json"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)
MODES = ("coordinates", "coordinates_plus_dense_shape", "coordinates_plus_dense_residual")
PENALTIES = (.1, 1., 10., 100.)


def median_inputs(rows: list[dict]) -> dict[int, np.ndarray]:
    result = {}
    for row in rows:
        meshes = np.asarray([p["positionsCm"] for p in row["predictions"]], dtype=np.float64).reshape(-1, 468, 3)
        result[int(row["subject"])] = np.median(meshes, axis=0)
    return result


def target_in_base_frame(row: dict, base_cm: np.ndarray) -> np.ndarray:
    source_mm = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
    base_mm = np.asarray(base_cm, dtype=np.float64).reshape(468, 3) * 10.
    scan_anchors = np.asarray(row["referencePointsWorld"], dtype=np.float64)
    truth_mm = corrected_target(row).reshape(468, 3) * 10.
    source_r, source_s, source_t = similarity_transform(source_mm[ANCHORS], scan_anchors)
    base_r, base_s, base_t = similarity_transform(base_mm[ANCHORS], scan_anchors)
    truth_world = source_s * truth_mm @ source_r + source_t
    truth_base = (truth_world - base_t) @ base_r.T / base_s
    return truth_base / 10.


def main() -> None:
    subset_data = json.loads(SUBSET_INPUTS.read_text(encoding="utf-8"))
    target_data = json.loads(TARGETS.read_text(encoding="utf-8"))
    base = {split: median_inputs(subset_data["datasets"][split]["rows"])
            for split in ("train", "validation")}
    rows = {split: {int(r["subject"]): r for r in target_data["datasets"][split]["rows"]}
            for split in ("train", "validation")}
    train_ids = sorted(set(base["train"]) & set(rows["train"]))
    val_ids = sorted(set(base["validation"]) & set(rows["validation"]))
    train = [rows["train"][sid] for sid in train_ids]
    validation = [rows["validation"][sid] for sid in val_ids]
    x = np.asarray([base["train"][sid].reshape(-1) for sid in train_ids], dtype=np.float64)
    y = np.asarray([target_in_base_frame(rows["train"][sid], base["train"][sid]).reshape(-1)
                    for sid in train_ids], dtype=np.float64)
    y = y.reshape(len(train_ids), -1)
    vx = np.asarray([base["validation"][sid].reshape(-1) for sid in val_ids], dtype=np.float64)
    vy = np.asarray([target_in_base_frame(rows["validation"][sid], base["validation"][sid]).reshape(-1)
                     for sid in val_ids], dtype=np.float64).reshape(len(val_ids), -1)

    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    fs_template, fs_faces = canonical_fs()
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    dense_train = np.asarray([dense_shape(sid, TRAIN_UV, face_ids, bary, base["train"][sid], uv_faces)
                              for sid in train_ids])
    dense_val = np.asarray([dense_shape(sid, VAL_UV, face_ids, bary, base["validation"][sid], uv_faces)
                            for sid in val_ids])
    subject_array = np.asarray(train_ids)
    reference_ratios = np.asarray([rows["train"][sid]["referenceRatio"] for sid in train_ids])
    candidates = []
    for mode in MODES:
        for penalty in PENALTIES:
            geom, ratios = [], []
            for fold in range(5):
                fit = np.flatnonzero(subject_array % 5 != fold)
                held = np.flatnonzero(subject_array % 5 == fold)
                model = fit_model(x[fit], y[fit], dense_train[fit], mode, penalty, rank=50)
                pred = predict(model, x[held], dense_train[held])
                geom.extend((np.linalg.norm((pred - y[held]).reshape(-1, 468, 3), axis=2).mean(axis=1) * 10.).tolist())
                ratios.extend((np.abs(np.asarray([ratio(p) for p in pred]) / reference_ratios[held] - 1.) * 100.).tolist())
            candidates.append({"mode": mode, "ridge": penalty,
                               "oofWholeVertexErrorMm": float(np.mean(geom)),
                               "oofRatioMapePercent": float(np.mean(ratios))})
    selected = min(candidates, key=lambda c: c["oofWholeVertexErrorMm"])
    model = fit_model(x, y, dense_train, selected["mode"], selected["ridge"], rank=50)
    prediction = predict(model, vx, dense_val).reshape(-1, 468, 3)
    out_dir = DATA / "realdenseface-median-dense-correction-meshes"
    out_dir.mkdir(exist_ok=True)
    output_rows = []
    for i, sid in enumerate(val_ids):
        raw = vx[i]
        corrected = prediction[i]
        target = vy[i].reshape(468, 3)
        ply = out_dir / f"subject-{sid:03d}.ply"
        write_ply(ply, corrected, fs_faces)
        measured_raw = measurements(raw.reshape(468, 3))
        measured_corrected = measurements(corrected)
        output_rows.append({**rows["validation"][sid],
                            "positionsCm": raw.reshape(-1).tolist(),
                            "blendedPositionsCm": corrected.reshape(-1).tolist(),
                            "targetPositionsCm": target.reshape(-1).tolist(),
                            "predictedAlarWidthOverInnerCanthal": ratio(corrected),
                            "meshMeasurements": {"raw": measured_raw, "correction": measured_corrected},
                            "triangles": fs_faces.tolist(), "meshPly": str(ply.relative_to(DATA))})
    result = {
        "dataset": "RealDenseFace-Ava256 held-out validation",
        "method": "Median of the 26 >=2-view Face Studio subsets, followed by a rank-50 scan-target PCA ridge correction with projected five-view UVFaceFusion dense geometry cues.",
        "trainingSubjects": len(train_ids), "validationSubjects": len(val_ids),
        "selectionProtocol": "Five-fold subject-held-out selection over 12 mode/ridge candidates using whole mapped-vertex error on 232 training identities. Each scan target and candidate was transformed into its own four-scan-anchor frame. Validation labels were excluded.",
        "selected": selected, "candidates": candidates,
        "mappingDistanceCanonicalUnits": {"mean": float(mapping_distance.mean()), "p95": float(np.quantile(mapping_distance, .95))},
        "rows": output_rows,
    }
    OUT.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
                      "trainingSubjects": len(train_ids), "validationSubjects": len(val_ids),
                      "validationMeshes": len(output_rows)}, indent=2))


if __name__ == "__main__":
    main()

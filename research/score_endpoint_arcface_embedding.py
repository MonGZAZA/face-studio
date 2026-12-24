"""Test frozen ArcFace embeddings as cues for scan-supervised ratio correction."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import score_endpoint_direct_ratio_head as direct
import score_endpoint_offset_head as endpoint
import score_endpoint_yaw_ordered as yaw
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_eye_width import face_bounds


class ArcFace:
    def __init__(self, path: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.landmarks = None

    def embedding(self, frame: np.ndarray, bounds: np.ndarray) -> np.ndarray:
        horizontal, vertical, origin, scale = self.landmarks.distributions(frame, bounds)
        points = np.column_stack((horizontal.argmax(axis=1), vertical.argmax(axis=1))) / scale + origin
        eyes = sorted([points[60:68].mean(axis=0), points[68:76].mean(axis=0)], key=lambda p: p[0])
        mouth = sorted([points[76], points[82]], key=lambda p: p[0])
        source = np.asarray([eyes[0], eyes[1], points[54:60].mean(axis=0), mouth[0], mouth[1]], np.float32)
        target = np.asarray([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                             [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
        transform, _ = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)
        if transform is None:
            raise ValueError("ArcFace five-point alignment failed")
        crop = cv2.warpAffine(frame, transform, (112, 112), borderMode=cv2.BORDER_REPLICATE)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = ((rgb.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        vector = self.session.run(None, {self.input: np.ascontiguousarray(tensor)})[0].reshape(-1).astype(np.float64)
        return vector / max(np.linalg.norm(vector), 1e-12)


def attach_embeddings(rows, data: Path, extractor: ArcFace):
    for row in rows:
        dataset, subject = row["dataset"], str(row["subject"])
        root = data / dataset
        frames = [cv2.imread(str(root / "captures" / subject / f"{view}.png")) for view in range(5)]
        if any(frame is None for frame in frames):
            raise ValueError(f"Missing input frame for {dataset}/{subject}")
        folder = data / "dense-benchmark/uvfacefusion" / f"{dataset}-all" / "subjects" / subject
        bounds = face_bounds(folder, [frame.shape[1::-1] for frame in frames])
        vectors = [extractor.embedding(frame, bound) for frame, bound in zip(frames, bounds, strict=True)]
        row["embedding"] = np.mean(vectors, axis=0)


def project_embedding(train: np.ndarray, test: np.ndarray, k: int):
    if k == 0:
        return np.empty((len(train), 0)), np.empty((len(test), 0))
    center = train.mean(axis=0)
    _, _, vh = np.linalg.svd(train - center, full_matrices=False)
    basis = vh[:min(k, len(vh))].T
    return (train - center) @ basis, (test - center) @ basis


def fit_predict(train_rows, test_rows, k: int, lam: float):
    geo_train = np.asarray([r["feature"] for r in train_rows])
    geo_test = np.asarray([r["feature"] for r in test_rows])
    emb_train = np.asarray([r["embedding"] for r in train_rows])
    emb_test = np.asarray([r["embedding"] for r in test_rows])
    p_train, p_test = project_embedding(emb_train, emb_test, k)
    x_train, x_test = np.c_[geo_train, p_train], np.c_[geo_test, p_test]
    y_train = np.log(np.asarray([r["truth_ratio"] / r["raw"] for r in train_rows]))
    mean, scale = x_train.mean(axis=0), x_train.std(axis=0)
    scale[scale < 1e-8] = 1.0
    z_train, z_test = (x_train - mean) / scale, (x_test - mean) / scale
    design = np.c_[np.ones(len(z_train)), z_train]
    penalty = np.eye(design.shape[1]) * lam
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ y_train)
    return np.asarray([r["raw"] for r in test_rows]) * np.exp(np.c_[np.ones(len(z_test)), z_test] @ beta)


def error(pred, rows):
    truth = np.asarray([r["truth_ratio"] for r in rows])
    return float(np.mean(np.abs(pred / truth - 1)) * 100)


def select(train_rows, ks, lambdas):
    scores = {}
    for k in ks:
        for lam in lambdas:
            guesses = np.zeros(len(train_rows))
            for held in range(len(train_rows)):
                fit = [r for i, r in enumerate(train_rows) if i != held]
                guesses[held] = fit_predict(fit, [train_rows[held]], k, lam)[0]
            scores[(k, lam)] = error(guesses, train_rows)
    return min(scores, key=scores.get), {f"k={k},lambda={lam}": v for (k, lam), v in scores.items()}


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    extractor = ArcFace(data / "dense-weights/glintr100.onnx")
    extractor.landmarks = detector
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: yaw.yaw_base(*args)
    source = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    attach_embeddings(source, data, extractor)
    pan_final = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    attach_embeddings(pan_final, data, extractor)
    final_refs = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    for row in pan_final:
        ref = final_refs[row["subject"]]
        row["truth_ratio"] = float(ref["reference"]["ratio"])
        row["interval"] = ref["reference"]["ratio_interval"]

    fresh_refs = json.loads((data / "pan-shot-fresh/reference-results.json").read_text())["subjects"]
    fresh_app = {str(r["subject"]): float(r["ratio"]) for r in json.loads((data / "pan-shot-fresh/face-studio-replay.json").read_text())["rows"]}
    fresh = []
    for subject, ref in fresh_refs.items():
        if ref.get("ratio") is None or subject not in fresh_app:
            continue
        row = yaw.yaw_base(data, "pan-shot-fresh", subject, detector, template, faces, uvs, anchors)
        attach_embeddings([row], data, extractor)
        row["truth_ratio"] = float(ref["ratio"])
        row["interval"] = ref["ratio_interval"]
        fresh.append(row)

    ks, lambdas = (0, 1, 2, 4, 8), (0.01, 0.1, 1.0, 10.0, 100.0)
    selected, selection_scores = select(source, ks, lambdas)
    oof_geo, oof_embed = np.zeros(len(source)), np.zeros(len(source))
    fold_settings = []
    for held in range(len(source)):
        train = [r for i, r in enumerate(source) if i != held]
        setting, _ = select(train, ks, lambdas)
        fold_settings.append({"subject": source[held]["subject"], "components": setting[0], "lambda": setting[1]})
        oof_geo[held] = fit_predict(train, [source[held]], 0, setting[1])[0]
        oof_embed[held] = fit_predict(train, [source[held]], setting[0], setting[1])[0]
    source_mape = {"geometry_only_nested": error(oof_geo, source), "geometry_plus_arcface_nested": error(oof_embed, source)}
    model_geo, model_embed = [], []
    for rows in (pan_final, fresh):
        model_geo.append(fit_predict(source, rows, 0, select(source, ks, lambdas)[0][1]))
        model_embed.append(fit_predict(source, rows, *selected))
    output = {
        "protocol": "Frozen glintr100 ArcFace embeddings, five aligned views averaged per subject; PCA fit on training subjects only; hyperparameters selected by subject-held-out MAPE on Multiface; independent Pan Shot final/fresh transfer.",
        "subjects": {"multiface": len(source), "pan_shot_final": len(pan_final), "pan_shot_fresh": len(fresh)},
        "selected": {"embedding_components": selected[0], "lambda": selected[1]},
        "source_nested_mape_percent": source_mape,
        "source_selection_scores": selection_scores,
        "source_outer_settings": fold_settings,
        "pan_shot_mape_percent": {"geometry_only": error(np.concatenate(model_geo), pan_final + fresh),
                                  "geometry_plus_arcface": error(np.concatenate(model_embed), pan_final + fresh)},
        "pan_shot_final_mape_percent": {"geometry_only": error(model_geo[0], pan_final),
                                        "geometry_plus_arcface": error(model_embed[0], pan_final)},
        "pan_shot_fresh_mape_percent": {"geometry_only": error(model_geo[1], fresh),
                                        "geometry_plus_arcface": error(model_embed[1], fresh)},
        "rows": {"source_oof": [{"subject": r["subject"], "geometry": float(oof_geo[i]), "arcface": float(oof_embed[i]), "truth": r["truth_ratio"]} for i, r in enumerate(source)],
                 "pan_shot": [{"subject": r["subject"], "geometry": float(g), "arcface": float(a), "truth": r["truth_ratio"], "interval": r["interval"]}
                              for group, gs, ars in zip((pan_final, fresh), model_geo, model_embed, strict=True)
                              for r, g, a in zip(group, gs, ars, strict=True)]},
    }
    destination = data / "endpoint-arcface-embedding.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k not in ("source_selection_scores", "rows")}, indent=2))


if __name__ == "__main__":
    main()

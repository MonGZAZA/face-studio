"""Geometry-prioritized outer-fold fusion of MICA with Face Studio/UV meshes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_3dmdlab_surface import transform_mesh
from score_dense_benchmark import barycentric
from score_realdenseface_dense_uv_correction import write_ply
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_mica_nose_geometry_ast import score_nose_excluded

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "dense-benchmark" / "mica-componentwise-fusion-ast.json"
MESH_DIR = DATA / "dense-benchmark" / "mica-componentwise-fusion-ast-meshes"
ANCHORS = np.asarray([129, 358, 133, 362])
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])
CENTRAL = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 98, 327])
ALARS = np.asarray([129, 358])
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
SIGMAS = (0.04, 0.08, 0.16, 0.32)
METRICS = ("whole468MeanErrorMm", "nose12MeanErrorMm", "noseLengthMaeMm",
           "noseHeightMaeMm", "widthIwdRatioApePercent")


def rigid_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map source to target with rotation/translation only; preserve MICA scale."""
    sm, tm = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - sm).T @ (target - tm))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r, tm - sm @ r


def main() -> None:
    fs, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    fids, fbary, _ = project_template(fs, uv_template, uv_faces)
    targets = np.einsum("ij,ijk->ik", fbary, uv_coords[uv_faces[fids]])
    obj_lines = (DATA / "pixel3dmm/assets/head_template.obj").read_text().splitlines()
    uvs = np.asarray([line.split()[1:3] for line in obj_lines if line.startswith("vt ")], dtype=np.float64)
    uvs[:, 1] = 1 - uvs[:, 1]
    corners = np.asarray([[part.split("/")[:2] for part in line.split()[1:]]
                          for line in obj_lines if line.startswith("f ")], dtype=np.int64) - 1
    mica_faces = corners[:, :, 0]
    tf, tw = [], []
    for i, query in enumerate(targets):
        hit, weights = barycentric(query, uvs[corners[:, :, 1]])
        if len(hit) != 1:
            raise ValueError(f"Canonical point {i} has {len(hit)} containing MICA UV triangles")
        tf.append(hit[0]); tw.append(weights[0])
    tf, tw = np.asarray(tf, dtype=np.int64), np.asarray(tw, dtype=np.float64)

    fusion = json.loads((DATA / "five-view-mesh-predictions.json").read_text())
    fs_rows = {int(r["subject"]): r for r in fusion["rows"]}
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", dtype="<f4").reshape(-1, 468, 3)
    mica_dir, mica_json = DATA / "dense-benchmark/mica-ast-meshes", DATA / "mica-ast"
    uv_dir = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    subjects = []
    for sid in sorted(fs_rows):
        mp, up = mica_dir / f"subject-{sid:03d}.ply", uv_dir / str(sid) / "result.ply"
        if not mp.exists() or not up.exists() or sid >= len(truth_all):
            continue
        mv, mf = read_ply(mp)
        if not np.array_equal(mf, mica_faces):
            raise ValueError(f"MICA mesh topology mismatch on {sid}")
        m = np.einsum("ij,ijk->ik", tw, mv[mica_faces[tf]]) / 10.0
        saved = json.loads((mica_json / f"mica-predictions-{sid}.json").read_text())
        # Keep MICA's metric scale. Convert mm to cm, then fit rotation and
        # translation to the canonical anchor frame without scale optimization.
        rot, trans = rigid_transform(np.asarray(saved["landmarks_mm"]) / 10.0, fs[ANCHORS])
        m = m @ rot + trans
        f = np.asarray(fs_rows[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        uvv, uf = read_ply(up)
        if not np.array_equal(uf, uv_faces):
            raise ValueError(f"UVFaceFusion topology mismatch on {sid}")
        u = np.einsum("ij,ijk->ik", fbary, uvv[uv_faces[fids]])
        stable = np.asarray([33, 133, 263, 362, 61, 291, 152])
        u = transform_mesh(u, u[stable], f[stable])
        truth = np.asarray(truth_all[sid], dtype=np.float64)
        iwd = np.linalg.norm(fs[133] - fs[362])
        dw = np.min(np.linalg.norm(fs[:, None] - fs[ALARS][None, :], axis=2), axis=1)
        dn = np.min(np.linalg.norm(fs[:, None] - fs[CENTRAL][None, :], axis=2), axis=1)
        cand = []
        calibrated = np.asarray(fs_rows[sid]["ratioCalibratedMeshCorrection"], dtype=np.float64).reshape(468, 3)
        stacked = np.asarray(fs_rows[sid]["stackedRatioMeshCorrection"], dtype=np.float64).reshape(468, 3)
        bases = {"FaceStudio": f, "UVFaceFusion": u, "RatioCalibratedFaceStudio": calibrated,
                 "StackedRatioFaceStudio": stacked}
        for base_name, base in bases.items():
            for aw in ALPHAS:
                for an in ALPHAS:
                    for sigma in SIGMAS:
                        ww = np.exp(-0.5 * (dw / (sigma * iwd)) ** 2)
                        wn = np.exp(-0.5 * (dn / (sigma * iwd)) ** 2)
                        weight = np.clip(aw * ww + an * wn, 0, 1)
                        pred = base + weight[:, None] * (m - base)
                        cand.append({"base": base_name, "alphaAlar": aw, "alphaCentralNose": an,
                                     "sigmaEyeWidths": sigma, "positions": pred,
                                     "metrics": score_nose_excluded(pred, truth)})
        subjects.append({"subject": sid, "candidates": cand,
                         "FaceStudio": score_nose_excluded(f, truth),
                         "UVFaceFusion": score_nose_excluded(u, truth),
                         "RatioCalibratedFaceStudio": score_nose_excluded(calibrated, truth),
                         "StackedRatioFaceStudio": score_nose_excluded(stacked, truth)})
    if len(subjects) < 90:
        raise ValueError(f"Only {len(subjects)} subjects; expected at least 90")

    held = []
    for fold in range(5):
        train = [r for r in subjects if r["subject"] % 5 != fold]
        test = [r for r in subjects if r["subject"] % 5 == fold]
        denominator = {key: max(1e-8, min(np.mean([r[name][key] for r in train])
                                               for name in ("FaceStudio", "UVFaceFusion", "RatioCalibratedFaceStudio",
                                                            "StackedRatioFaceStudio")))
                       for key in METRICS}
        configs = [(b, aw, an, s) for b in ("FaceStudio", "UVFaceFusion", "RatioCalibratedFaceStudio",
                                            "StackedRatioFaceStudio")
                   for aw in ALPHAS for an in ALPHAS for s in SIGMAS]
        selected, selected_loss = None, float("inf")
        for config in configs:
            b, aw, an, s = config
            # Geometry carries twice the weight of each individual measurement.
            weights = {"whole468MeanErrorMm": 2., "nose12MeanErrorMm": 2.,
                       "noseLengthMaeMm": 1., "noseHeightMaeMm": 1.,
                       "widthIwdRatioApePercent": 1.}
            losses = []
            for r in train:
                c = next(c for c in r["candidates"] if
                         (c["base"], c["alphaAlar"], c["alphaCentralNose"], c["sigmaEyeWidths"]) == config)
                losses.append(sum(weights[k] * c["metrics"][k] / denominator[k] for k in METRICS) / sum(weights.values()))
            loss = float(np.mean(losses))
            if loss < selected_loss:
                selected, selected_loss = config, loss
        b, aw, an, sigma = selected
        for r in test:
            c = next(c for c in r["candidates"] if
                     (c["base"], c["alphaAlar"], c["alphaCentralNose"], c["sigmaEyeWidths"]) == selected)
            held.append({"subject": r["subject"], "fold": fold,
                         "selected": {"base": b, "alphaAlar": aw,
                                      "alphaCentralNose": an, "sigmaEyeWidths": sigma,
                                      "trainObjective": selected_loss},
                         "metrics": c["metrics"], "FaceStudio": r["FaceStudio"],
                         "UVFaceFusion": r["UVFaceFusion"],
                         "RatioCalibratedFaceStudio": r["RatioCalibratedFaceStudio"],
                         "StackedRatioFaceStudio": r["StackedRatioFaceStudio"],
                         "positionsCm": c["positions"].tolist()})
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for r in held:
        write_ply(MESH_DIR / f"subject-{r['subject']:03d}.ply", np.asarray(r["positionsCm"]), fs_faces)
    summary = {name: {key: float(np.mean([r["metrics" if name == "candidate" else name][key] for r in held]))
                      for key in METRICS} for name in ("candidate", "FaceStudio", "UVFaceFusion",
                                                       "RatioCalibratedFaceStudio", "StackedRatioFaceStudio")}
    rng = np.random.default_rng(20261226)
    paired = {}
    for baseline in ("FaceStudio", "UVFaceFusion", "RatioCalibratedFaceStudio", "StackedRatioFaceStudio"):
        paired[baseline] = {}
        for key in METRICS:
            delta = np.asarray([r["metrics"][key] - r[baseline][key] for r in held])
            boot = rng.choice(delta, size=(30_000, len(delta)), replace=True).mean(axis=1)
            paired[baseline][key] = {"meanCandidateMinusBaseline": float(delta.mean()),
                                     "bootstrap95CI": [float(v) for v in np.quantile(boot, [.025, .975])],
                                     "improved": int((delta < 0).sum()), "worse": int((delta > 0).sum())}
    result = {"dataset": "AST-Face controlled renders with registered 468-point reference",
              "subjects": len(held), "outerFolds": 5,
              "method": "Two independent Gaussian masks: one over alar endpoints, one over central bridge/tip points; each blends a selected Face Studio, UVFaceFusion, ratio-calibrated, or stacked-ratio base toward barycentrically transferred MICA geometry. MICA's released metric scale is preserved (mm-to-cm unit conversion; only rotation and translation are fitted).",
              "selection": "Held-out fold is never used for selection. On each other-four-fold training set, choose base, alar alpha, central-nose alpha, and shared sigma by a geometry-prioritized objective (whole and 12-point nasal error each weight 2; nose length, nasal height, width/IWD ratio each weight 1), normalized by the better raw baseline.",
              "grid": {"alphas": list(ALPHAS), "sigmaEyeWidths": list(SIGMAS), "configurationCount": 4 * len(ALPHAS) ** 2 * len(SIGMAS)},
              "summary": summary, "paired": paired,
              "limitations": ["AST-Face has been used in previous development work; this is not a fresh final test.",
                              "Controlled render inputs and registered 468-point targets do not establish phone-photo or dense physical scan generalization.",
                              "MICA is still monocular per view; five predictions are vertex-averaged."], "rows": held}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(held), "summary": summary, "paired": paired,
                      "selected": {str(k): sum(1 for r in held if (r["selected"]["base"],
                          r["selected"]["alphaAlar"], r["selected"]["alphaCentralNose"],
                          r["selected"]["sigmaEyeWidths"]) == k) for k in sorted({
                          (r["selected"]["base"], r["selected"]["alphaAlar"],
                           r["selected"]["alphaCentralNose"], r["selected"]["sigmaEyeWidths"]) for r in held})}}, indent=2))


if __name__ == "__main__":
    main()

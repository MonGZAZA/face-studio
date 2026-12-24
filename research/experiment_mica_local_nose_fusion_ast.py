"""Nested subject-held-out test of local MICA-to-Face-Studio nasal fusion.

The candidate uses a fixed UV barycentric transfer into MICA's FLAME topology,
then blends MICA into the Face Studio mesh with a Gaussian nasal-region mask.
Each outer fold selects alpha and support radius from the other subjects only.
AST is a development cohort and results are not an independent final test.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_3dmdlab_surface import transform_mesh
from score_dense_benchmark import barycentric
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_realdenseface_shape_correction_surface import similarity_transform
from score_mica_nose_geometry_ast import score_nose_excluded

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "dense-benchmark" / "mica-local-nose-fusion-ast.json"
MESH_DIR = DATA / "dense-benchmark" / "mica-local-nose-fusion-ast-meshes"
ANCHORS = np.asarray([129, 358, 133, 362])
NOSE_IDS = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])
ALPHA_GRID = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
SIGMA_GRID_IWD = (0.02, 0.04, 0.08, 0.16, 0.32, 1.0)
FOLDS = 5


def main() -> None:
    fs, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_face_ids, uv_bary, _ = project_template(fs, uv_template, uv_faces)
    target_uv = np.einsum("ij,ijk->ik", uv_bary, uv_coords[uv_faces[uv_face_ids]])
    obj_lines = (DATA / "pixel3dmm/assets/head_template.obj").read_text().splitlines()
    mica_uv = np.asarray([line.split()[1:3] for line in obj_lines if line.startswith("vt ")], dtype=np.float64)
    mica_uv[:, 1] = 1 - mica_uv[:, 1]
    corners = np.asarray([[part.split("/")[:2] for part in line.split()[1:]]
                          for line in obj_lines if line.startswith("f ")], dtype=np.int64) - 1
    mica_faces = corners[:, :, 0]
    transfer_faces, transfer_weights = [], []
    for i, query in enumerate(target_uv):
        hit, weights = barycentric(query, mica_uv[corners[:, :, 1]])
        if len(hit) != 1:
            raise ValueError(f"Canonical point {i}: expected one MICA UV triangle, found {len(hit)}")
        transfer_faces.append(int(hit[0])); transfer_weights.append(weights[0])
    transfer_faces = np.asarray(transfer_faces, dtype=np.int64)
    transfer_weights = np.asarray(transfer_weights, dtype=np.float64)

    fusion = json.loads((DATA / "five-view-mesh-predictions.json").read_text())
    fs_rows = {int(r["subject"]): r for r in fusion["rows"]}
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", dtype="<f4").reshape(-1, 468, 3)
    mica_dir, mica_json_dir = DATA / "dense-benchmark/mica-ast-meshes", DATA / "mica-ast"
    uv_dir = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    uv_template_faces = uv_faces
    records = []
    for sid in sorted(fs_rows):
        mp, up = mica_dir / f"subject-{sid:03d}.ply", uv_dir / str(sid) / "result.ply"
        if not mp.exists() or not up.exists() or sid >= len(truth_all):
            continue
        mica_vertices_mm, mf = read_ply(mp)
        if not np.array_equal(mf, mica_faces):
            raise ValueError(f"MICA topology mismatch for subject {sid}")
        mica_points_cm = np.einsum("ij,ijk->ik", transfer_weights,
                                   mica_vertices_mm[mica_faces[transfer_faces]]) / 10.0
        mj = json.loads((mica_json_dir / f"mica-predictions-{sid}.json").read_text())
        rotation, scale, translation = similarity_transform(
            np.asarray(mj["landmarks_mm"], dtype=np.float64) / 10, fs[ANCHORS])
        mica_points = mica_points_cm * scale @ rotation + translation
        face_studio = np.asarray(fs_rows[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        uv_vertices, uvf = read_ply(up)
        if not np.array_equal(uvf, uv_template_faces):
            raise ValueError(f"UVFaceFusion topology mismatch for subject {sid}")
        uv_points = np.einsum("ij,ijk->ik", uv_bary, uv_vertices[uv_faces[uv_face_ids]])
        stable = np.asarray([33, 133, 263, 362, 61, 291, 152])
        uv_points = transform_mesh(uv_points, uv_points[stable], face_studio[stable])
        target = np.asarray(truth_all[sid], dtype=np.float64)
        iwd = np.linalg.norm(fs[133] - fs[362])
        distances = np.min(np.linalg.norm(fs[:, None] - fs[NOSE_IDS][None, :], axis=2), axis=1)
        candidates = []
        for base_name, base in (("FaceStudio", face_studio), ("UVFaceFusion", uv_points)):
            for alpha in ALPHA_GRID:
                for sigma in SIGMA_GRID_IWD:
                    weights = np.exp(-0.5 * (distances / (sigma * iwd)) ** 2)
                    pred = base + alpha * weights[:, None] * (mica_points - base)
                    candidates.append({"base": base_name, "alpha": alpha, "sigmaEyeWidths": sigma,
                                       "positions": pred, "metrics": score_nose_excluded(pred, target)})
        raw_fs = score_nose_excluded(face_studio, target)
        raw_uv = score_nose_excluded(uv_points, target)
        records.append({"subject": sid, "candidates": candidates,
                        "FaceStudio": raw_fs, "UVFaceFusion": raw_uv})
    if len(records) < 90:
        raise ValueError(f"Expected at least 90 matched subjects, got {len(records)}")

    # Use a normalized joint objective: each component has equal weight after
    # normalization by the better of the two raw mesh baselines on train folds.
    objective_keys = ("whole468MeanErrorMm", "nose12MeanErrorMm", "noseLengthMaeMm",
                      "noseHeightMaeMm", "widthIwdRatioApePercent")
    heldout = []
    for fold in range(FOLDS):
        train = [r for r in records if r["subject"] % FOLDS != fold]
        test = [r for r in records if r["subject"] % FOLDS == fold]
        baseline_scale = {key: max(1e-8, min(np.mean([r["FaceStudio"][key] for r in train]),
                                                np.mean([r["UVFaceFusion"][key] for r in train])))
                          for key in objective_keys}
        grid = [(base, alpha, sigma) for base in ("FaceStudio", "UVFaceFusion")
                for alpha in ALPHA_GRID for sigma in SIGMA_GRID_IWD]
        chosen = None; chosen_loss = float("inf")
        for base, alpha, sigma in grid:
            train_candidates = [next(c for c in r["candidates"]
                                     if c["base"] == base and c["alpha"] == alpha and c["sigmaEyeWidths"] == sigma)
                                for r in train]
            loss = float(np.mean([np.mean([c["metrics"][key] / baseline_scale[key]
                                           for key in objective_keys]) for c in train_candidates]))
            if loss < chosen_loss:
                chosen, chosen_loss = (base, alpha, sigma), loss
        base, alpha, sigma = chosen
        for r in test:
            c = next(c for c in r["candidates"]
                     if c["base"] == base and c["alpha"] == alpha and c["sigmaEyeWidths"] == sigma)
            heldout.append({"subject": r["subject"], "outerFold": fold,
                            "selected": {"base": base, "alpha": alpha, "sigmaEyeWidths": sigma,
                                         "trainJointLoss": chosen_loss},
                            "metrics": c["metrics"], "FaceStudio": r["FaceStudio"],
                            "UVFaceFusion": r["UVFaceFusion"], "positionsCm": c["positions"].tolist()})
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for r in heldout:
        write_ply(MESH_DIR / f"subject-{r['subject']:03d}.ply", np.asarray(r["positionsCm"]), fs_faces)

    method_names = ("candidate", "FaceStudio", "UVFaceFusion")
    summary = {name: {key: float(np.mean([r["metrics" if name == "candidate" else name][key] for r in heldout]))
                      for key in objective_keys}
               for name in method_names}
    paired = {}
    rng = np.random.default_rng(20261225)
    for baseline in ("FaceStudio", "UVFaceFusion"):
        paired[baseline] = {}
        for key in objective_keys:
            delta = np.asarray([r["metrics"][key] - r[baseline][key] for r in heldout])
            draws = rng.choice(delta, size=(30_000, len(delta)), replace=True).mean(axis=1)
            paired[baseline][key] = {"meanCandidateMinusBaseline": float(delta.mean()),
                                     "bootstrap95CI": [float(x) for x in np.quantile(draws, [.025, .975])],
                                     "subjectsImproved": int((delta < 0).sum()),
                                     "subjectsWorse": int((delta > 0).sum())}
    result = {"dataset": "AST-Face registered neutral meshes; controlled rendered views",
              "subjects": len(heldout), "folds": FOLDS,
              "hypothesis": "MICA's scalar nose strengths can be transferred into a stronger mesh baseline with a locally weighted nasal fusion.",
              "selection": "Five outer subject folds. Each fold selects base, alpha and Gaussian support from the other four folds only, minimizing equal-weight mean of five metrics normalized by the better raw baseline on training subjects.",
              "candidate": "FaceStudio or UVFaceFusion base + alpha * Gaussian(distance-to-12-nasal-landmarks / sigma) * (MICA-FaceStudio), with alpha in [0,1].",
              "candidatesPerSubject": len(ALPHA_GRID) * len(SIGMA_GRID_IWD) * 2,
              "mapping": "Unique barycentric UV transfer from Face Studio canonical template through shared FLAME atlas into native MICA topology; MICA anchor readout aligns the transformed mesh. All 468 canonical query UVs had exactly one containing triangle.",
              "metrics": list(objective_keys), "summary": summary, "paired": paired,
              "limitations": ["AST-Face has already informed prior experiments, so this is development evidence, not an untouched final test.",
                              "Inputs are controlled renders, not ordinary phone photographs.",
                              "Target is registered 468-point geometry rather than an independent dense physical scan.",
                              "MICA prediction is the mean of five independent monocular outputs, not native multi-view inference."],
              "rows": heldout}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(heldout), "summary": summary,
                      "paired": paired,
                      "selectedHyperparameters": {str(p): sum(1 for r in heldout if
                          (r["selected"]["base"], r["selected"]["alpha"], r["selected"]["sigmaEyeWidths"]) == p)
                          for p in sorted({(r["selected"]["base"], r["selected"]["alpha"], r["selected"]["sigmaEyeWidths"])
                                           for r in heldout})}}, indent=2))


if __name__ == "__main__":
    main()

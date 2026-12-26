"""Locked RDF pilot of a four-anchor MICA prior in CGF's weakest ray direction."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import spsolve

from eval_dense_scan_surface import similarity
from eval_m3dfb_dense_metrology import DEVICE, FLAME, REG, point_triangle, score_row
from resolve_ratio_secant_gap import ANCHORS, ape, ratio

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "artifacts/paper_studies"
DATA = ROOT / "research-data/realdenseface-av256-validation"
OUT = ROOT / "artifacts/external_benchmarks/rdf_mica_ray_consensus.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normals(mesh, faces):
    a, b, c = np.moveaxis(mesh[faces], 1, 0)
    return np.cross(b-a, c-a)


def mesh_laplacian(faces, n):
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    i, j = edges.T
    adjacency = sparse.csr_matrix((np.ones(2*len(edges)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    return sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency


def consensus(mesh, mica_mm, rays, visibility, laplacian, faces, baseline):
    rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    weights = np.mean(visibility[:, ANCHORS], axis=1)
    weights /= weights.sum()
    information = np.eye(3) - np.einsum("v,vi,vj->ij", weights, rays, rays)
    eigenvalues, axes = np.linalg.eigh(information)
    axis = axes[:, 0]
    # Fit the MICA frame using predictions only. Observe only its remaining shape residual.
    rot, scale, offset = similarity(mica_mm, mesh[ANCHORS])
    aligned_mica = scale * mica_mm @ rot + offset
    residual = (aligned_mica - mesh[ANCHORS]) @ axis
    gain = float(np.clip(1 - eigenvalues[0] / max(eigenvalues[1], 1e-12), 0, 1))
    # Dirichlet constraints at the four anchors. Screen the graph in unanchored regions.
    unknown = np.setdiff1d(np.arange(len(mesh)), ANCHORS)
    system = laplacian + .1*sparse.eye(len(mesh), format="csr")
    depth = np.empty(len(mesh))
    depth[ANCHORS] = gain * residual
    depth[unknown] = spsolve(system[unknown][:, unknown], -system[unknown][:, ANCHORS] @ depth[ANCHORS])
    delta = depth[:, None] * axis
    normal = normals(baseline, faces)
    for factor in (1, .5, .25, .125, .0625, 0):
        merged = mesh + factor*delta
        if np.all(np.sum(normals(merged, faces)*normal, axis=1) > 0):
            break
    else:
        raise AssertionError("Original CGF output fails its B0 orientation reference")
    assert np.max(np.linalg.norm((merged-mesh) @ axes[:, 1:], axis=1)) < 1e-10
    return merged, gain, factor


def main():
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)
    replay = {int(row["subject"]): row for row in read(DATA / "face-studio-replay.json")["rows"]}
    frozen = read(PAPER / "cgf-v5-full_locked_predictions.json")
    b0 = {int(row["subject"]): row for row in read(PAPER / "b0_locked_predictions.json")["rows"]}
    if frozen["manifestSha256"] != read(DATA / "face-studio-replay.json")["manifestSha256"]:
        raise ValueError("Frozen mesh and RGB replay manifests differ")
    cache = np.load(ROOT / "research-data/cgf-geometric-cache.npz", allow_pickle=False)
    faces = cache["triangles"].astype(int)
    labels = cache["region_labels"]
    cache_index = {int(s): i for i, s in enumerate(cache["va_b_subject"])}
    laplacian = mesh_laplacian(faces, len(labels)).tocsr()
    with np.load(FLAME, allow_pickle=False) as files:
        scan_faces = files["faces"].astype(int)
    rows = []
    for row in frozen["rows"]:
        sid = int(row["subject"])
        i = cache_index[sid]
        mica = read(DATA / f"mica-predictions-{sid}.json")
        if mica["photo_sha256"] != replay[sid]["sha256"] or len(set(mica["photo_sha256"])) != 5:
            raise ValueError(f"Photo hash or view count mismatch for {sid}")
        mesh = np.asarray(row["depth4Positions"], float).reshape(468, 3)*10
        baseline = np.asarray(b0[sid]["depth4Positions"], float).reshape(468, 3)*10
        anchors = np.asarray(mica["per_photo_landmarks_mm"], float)
        assert anchors.shape == (5, 4, 3)
        merged, gain, factor = consensus(mesh, anchors.mean(axis=0), cache["va_b_d_rays"][i].astype(float),
                                         cache["va_b_vis"][i].astype(float), laplacian, faces, baseline)
        with np.load(REG / f'{row["sourceSubject"]}.npz', allow_pickle=False) as files:
            matches = np.flatnonzero(files["frame_ids"].astype(str) == str(row["sourceFrame"]))
            assert len(matches) == 1
            scan = files["vertices_world"][matches[0]].astype(float)
        assert len(scan) == 5023
        target = cache["va_b_target"][i].astype(float)*10
        reference_ratio = float(cache["va_b_ref_ratio"][i])
        ref = np.asarray(row["referencePointsWorld"], float)
        rotation, metric_scale, translation = similarity(mesh[ANCHORS], ref)
        metrics = []
        for positions in (mesh, merged):
            output = {**row, "depth4Positions": positions/10}
            dense = score_row(output, scan, scan_faces, faces, baseline, labels)
            squared = np.sum((positions-target)**2, axis=1)
            fixed = metric_scale * positions @ rotation + translation
            pred_to_scan = point_triangle(fixed, scan[scan_faces])[0].mean()
            scan_to_pred = point_triangle(scan, fixed[faces])[0].mean()
            metrics.append({"wholeRmseMm": float(np.sqrt(squared.mean())),
                            "noseRmseMm": float(np.sqrt(squared[labels == 3].mean())),
                            "directRatioApePercent": float(ape(ratio(positions[ANCHORS]), reference_ratio)),
                            "symmetricDenseMeanMm": dense["symmetricMeanMm"],
                            "fixedAlignmentSymmetricMeanMm": float((pred_to_scan + scan_to_pred)/2),
                            "centralSymmetricMeanMm": dense["centralSymmetricMeanMm"]})
        rows.append({"subject": sid, "gain": gain, "topologyRetention": factor,
                     "peakVertexDisplacementMm": float(np.linalg.norm(merged-mesh, axis=1).max()),
                     "baseline": metrics[0], "consensus": metrics[1]})
    assert len(rows) == len(cache_index) == 11 and {r["subject"] for r in rows} == cache_index.keys()
    peak = torch.cuda.max_memory_allocated(DEVICE)/1024**2 if DEVICE.type == "cuda" else 0
    assert peak < 2500
    ids = np.random.default_rng(2637).integers(len(rows), size=(10000, len(rows)))
    summary = {}
    for key in rows[0]["baseline"]:
        before = np.array([row["baseline"][key] for row in rows])
        after = np.array([row["consensus"][key] for row in rows])
        delta = after-before
        summary[key] = {"baseline": float(before.mean()), "consensus": float(after.mean()),
                        "pairedDelta": float(delta.mean()), "ci95": np.quantile(delta[ids].mean(axis=1), [.025, .975]).tolist()}
    OUT.write_text(json.dumps({"study": "Frozen v5 Full + uniform MICA four-anchor prior",
                               "cohort": "RDF-11 locked, five hash-matched images per subject",
                               "bootstrapResamples": 10000, "topologyFlips": 0, "peakCudaMiB": peak,
                               "summary": summary, "rows": rows}, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()

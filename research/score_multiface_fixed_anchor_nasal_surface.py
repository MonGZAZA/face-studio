"""Fixed-landmark scan surface comparison in a predeclared central-nasal ROI."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from benchmark_uv_surface_projection import project_template
from score_multiface_fixed_frame import load_template
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_realdenseface_shape_correction_surface import similarity_transform
from score_spiga_ratio import reference
from dense_ply_io import read_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "multiface-fixed-anchor-nasal-surface-score.json"
ANCHORS = np.asarray([129, 358, 133, 362])
STABLE = np.asarray([33, 133, 362, 263, 61, 291, 152])


def sample_surface(v: np.ndarray, f: np.ndarray, count: int, seed: int) -> np.ndarray:
    tri = v[f]
    area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1) / 2
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(f), count, p=area / area.sum())
    uv = rng.random((count, 2))
    flip = uv.sum(axis=1) > 1
    uv[flip] = 1 - uv[flip]
    t = tri[ids]
    return t[:, 0] + uv[:, :1]*(t[:, 1]-t[:, 0]) + uv[:, 1:]*(t[:, 2]-t[:, 0])


def crop(points: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    # ROI uses only independently annotated scan landmarks: x/y span the
    # nasal bridge, alar base and inner-eye corners; z excludes the back of head.
    lo, hi = anchors.min(axis=0), anchors.max(axis=0)
    keep = ((points[:, 0] >= lo[0]-10) & (points[:, 0] <= hi[0]+10) &
            (points[:, 1] >= lo[1]-8) & (points[:, 1] <= hi[1]+8) &
            (points[:, 2] >= lo[2]-30) & (points[:, 2] <= hi[2]+20))
    return points[keep]


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    da = cKDTree(b).query(a, workers=-1)[0]
    db = cKDTree(a).query(b, workers=-1)[0]
    return {"meshToScanMeanMm": float(da.mean()), "scanToMeshMeanMm": float(db.mean()),
            "symmetricMeanMm": float((da.mean()+db.mean())/2),
            "symmetricP95Mm": float(np.quantile(np.r_[da, db], .95))}


def ci(delta: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    b = rng.choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(b, [.025, .975])]


def main() -> None:
    mixed = json.loads((DATA / "realdenseface-shape-correction-multiface-predictions.json").read_text())
    fs, fs_faces = canonical_fs()
    uv, uv_faces, _ = load_template(DATA, "uvfacefusion")
    face_ids, bary, _ = project_template(fs, uv, uv_faces)
    rows, missing_scans = [], []
    for i, item in enumerate(mixed["rows"]):
        dataset, subject = item["dataset"], str(item["subject"])
        root = DATA / dataset
        manifest = json.loads((root / "input-manifest.json").read_text())
        capture = next(r for r in manifest["rows"] if str(r["subject"]) == subject)
        marks_by_identity = json.loads((root / "reference-marks.json").read_text())
        marks = [marks_by_identity[item["identity"]][p["camera"]] for p in capture["annotation_photos"]]
        scan_anchors = reference(capture["annotation_photos"], marks)
        scan_path = root / "reference-surfaces" / f"{subject}.obj"
        if not scan_path.exists():
            missing_scans.append({"dataset": dataset, "subject": int(subject), "reason": "neutral tracked mesh archive not staged"})
            continue
        scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
        scan_pts = sample_surface(np.asarray(scan_mesh.vertices), np.asarray(scan_mesh.faces), 50_000, 8110+i)
        scan_roi = crop(scan_pts, scan_anchors)
        raw = np.asarray(item["rawPositionsCm"], dtype=float).reshape(468, 3) * 10
        mixed_mesh = np.asarray(item["mixedCorrectedPositionsCm"], dtype=float).reshape(468, 3) * 10
        rank_path = DATA / "realdenseface-rank100-multiface-meshes" / f"{dataset}-{subject}.ply"
        rank_trimesh = trimesh.load(rank_path, force="mesh", process=False)
        rank_cm, rank_faces = np.asarray(rank_trimesh.vertices), np.asarray(rank_trimesh.faces)
        rank_mesh = rank_cm * 10
        uv_path = DATA / "dense-benchmark/uvfacefusion" / f"{dataset}-all/subjects/{subject}/result.ply"
        uv_vertices, actual_faces = read_ply(uv_path)
        if not np.array_equal(actual_faces, uv_faces) or not np.array_equal(rank_faces, fs_faces):
            raise ValueError(f"Unexpected mesh topology for {dataset}/{subject}")
        mapped = np.einsum("ij,ijk->ik", bary, uv_vertices[uv_faces[face_ids]]) * 10
        r, s, t = similarity_transform(mapped[STABLE], raw[STABLE])
        mapped = s * mapped @ r + t
        hybrid = mapped + (mixed_mesh - raw)
        native_path = DATA / "uvfacefusion-native-mesh-correction-meshes" / f"{dataset}-{subject}.ply"
        native_surface = np.asarray(trimesh.load(native_path, force="mesh", process=False).vertices) * 10
        local_path = DATA / "uvfacefusion-local-nasal-refinement-meshes" / f"{dataset}-{subject}.ply"
        local_surface = np.asarray(trimesh.load(local_path, force="mesh", process=False).vertices) * 10
        alar_path = DATA / "uvfacefusion-local-alar-refinement-meshes" / f"{dataset}-{subject}.ply"
        alar_surface = np.asarray(trimesh.load(alar_path, force="mesh", process=False).vertices) * 10
        candidates = {"rawFaceStudio": raw, "mixedCorrection": mixed_mesh,
                      "rank100Correction": rank_mesh, "uvfacefusionMapped": mapped,
                      "uvfacefusionPlusMixedDelta": hybrid,
                      "uvfacefusionNativeScanCorrection": native_surface,
                      "uvfacefusionLocalNasalRefinement": local_surface,
                      "uvfacefusionLocalAlarEndpointRefinement": alar_surface}
        measures = {}
        for j, (name, mesh) in enumerate(candidates.items()):
            r, s, t = similarity_transform(mesh[ANCHORS], scan_anchors)
            aligned = s * mesh @ r + t
            pred_pts = crop(sample_surface(aligned, fs_faces, 50_000, 9310+i*10+j), scan_anchors)
            if len(pred_pts) < 100 or len(scan_roi) < 100:
                raise ValueError(f"Insufficient nasal ROI samples: {dataset}/{subject}/{name}")
            measures[name] = {**compare(pred_pts, scan_roi), "predictedRoiPoints": len(pred_pts)}
        rows.append({"dataset": dataset, "subject": int(subject), "scanRoiPoints": len(scan_roi), "metrics": measures})
    methods = ("rawFaceStudio", "mixedCorrection", "rank100Correction", "uvfacefusionMapped",
               "uvfacefusionPlusMixedDelta", "uvfacefusionNativeScanCorrection",
               "uvfacefusionLocalNasalRefinement", "uvfacefusionLocalAlarEndpointRefinement")
    summary = {m: float(np.mean([r["metrics"][m]["symmetricMeanMm"] for r in rows])) for m in methods}
    paired = {}
    for name in methods[1:]:
        delta = np.asarray([r["metrics"][name]["symmetricMeanMm"]-r["metrics"]["rawFaceStudio"]["symmetricMeanMm"] for r in rows])
        paired[name] = {"candidateMinusRawMm": float(delta.mean()), "ci95Mm": ci(delta, 20261300+len(paired)),
                        "subjectsImproved": int(np.sum(delta < 0)), "subjectsWorse": int(np.sum(delta > 0))}
    paired_uvff = {}
    for name in methods:
        if name == "uvfacefusionMapped":
            continue
        delta = np.asarray([r["metrics"][name]["symmetricMeanMm"]-r["metrics"]["uvfacefusionMapped"]["symmetricMeanMm"] for r in rows])
        paired_uvff[name] = {"candidateMinusUvfacefusionMm": float(delta.mean()),
            "ci95Mm": ci(delta, 20261320+len(paired_uvff)),
            "subjectsImproved": int(np.sum(delta < 0)), "subjectsWorse": int(np.sum(delta > 0))}
    result = {"dataset": "Multiface subjects with locally accessible neutral tracked meshes", "subjects": len(rows),
        "protocol": "Each 468-point mesh is mapped to the scan's metric frame by a fixed similarity fit using the same four manually marked alar/inner-eye scan points. No ICP or scan-surface fitting. Score is symmetric point-to-surface mean and p95 in a fixed central nasal/perinasal crop: x/y bounds are the four scan anchors' extrema plus 10/8 mm; z is anchor extrema plus -30/+20 mm. 50k area-weighted samples per surface, deterministic seeds.",
        "limitation": "The four alignment anchors are also near the evaluated region, and the crop is a landmark-defined ROI. Treat this as a fixed-anchor nasal-region diagnostic, not an independent full-face surface leaderboard.",
        "meanSymmetricErrorMm": summary, "pairedAgainstRaw": paired,
        "pairedAgainstUvfacefusion": paired_uvff, "missingScanGroundTruth": missing_scans, "rows": rows}
    OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("subjects", "meanSymmetricErrorMm", "pairedAgainstRaw")}, indent=2))


if __name__ == "__main__":
    main()

"""Compare UVFaceFusion and VGGTFace on RealDenseFace scan targets.

VGGTFace's different topology is sampled onto the Face Studio canonical 468
locations through the shared FLAME UV map. Geometry uses the same registered
scan-derived target, non-nasal similarity alignment, and held-out subjects.
Ratio scalars are fit only on the separate 232-identity RealDenseFace training split.
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape
from score_realdenseface_shape_correction_surface import similarity_transform
from score_dense_benchmark import barycentric, measure, reference_anchors, vgg_reference

DATA = Path("research-data")
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
UV_ROOT = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects"
VGG_ROOT = DATA / "dense-benchmark/vggtface/realdenseface-av256-validation-all/subjects"
UV_TRAIN_ROOT = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/subjects"
VGG_TRAIN_ROOT = DATA / "dense-benchmark/vggtface/realdenseface-av256-train-all/subjects"
OUT = DATA / "dense-benchmark/realdenseface-dense-baseline-transfer.json"
ALIGN = np.asarray([33, 133, 263, 362, 61, 291, 152], dtype=np.int64)
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)


def summarize(values: np.ndarray) -> dict:
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "p90": float(np.quantile(values, .9))}


def paired(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = candidate - baseline
    rng = np.random.default_rng(seed)
    samples = delta[rng.integers(0, len(delta), size=(50_000, len(delta)))].mean(axis=1)
    return {"meanDeltaCandidateMinusBaseline": float(delta.mean()),
            "subjectBootstrap95": [float(x) for x in np.quantile(samples, [.025, .975])],
            "subjectsImproved": int(np.sum(delta < 0)), "subjectsWorsened": int(np.sum(delta > 0))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-only", action="store_true",
                        help="Score held-out geometry and raw ratios without training-split ratio calibration")
    args = parser.parse_args()
    targets = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]
    if not args.raw_only:
        expected_train = {int(row["subject"]) for row in targets["train"]["rows"]}
        completed_train = {int(path.name) for path in VGG_TRAIN_ROOT.iterdir()
                           if path.is_dir() and (path / "result.ply").is_file()}
        if not expected_train <= completed_train:
            missing = sorted(expected_train - completed_train)
            extra = sorted(completed_train - expected_train)
            raise RuntimeError(f"VGGTFace labeled training coverage incomplete: missing={missing}; extras={extra}")
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv_coords)
    _, _, vgg_anchors = vgg_reference(DATA, uv_anchors)
    fs_template, _ = canonical_fs()
    face_ids, weights, _ = project_template(fs_template, uv_template, uv_faces)
    fs_uvs = np.einsum("ij,ijk->ik", weights, uv_coords[uv_faces[face_ids]])
    vgg_template, vgg_faces, _ = vgg_reference(DATA, uv_anchors)
    vgg_uvs_path = DATA / "vggtface/assets/flame_template_uvs.npy"
    vgg_uvs = np.load(vgg_uvs_path, allow_pickle=False)
    # Recreate the upstream subdivided/pruned UV topology through the public
    # helper, which returns the same faces and vertices used by vgg_reference.
    from score_dense_benchmark import subdivide
    base, base_faces = read_ply(DATA / "vggtface/assets/flame_template.ply")
    base, base_faces, vgg_uvs = subdivide(base, base_faces, vgg_uvs)
    import pickle
    with (DATA / "vggtface/assets/boundary_indices.pkl").open("rb") as stream:
        removed = pickle.load(stream)["mouth_indices_refine"]
    retain = np.ones(len(base), dtype=bool); retain[removed] = False
    kept = retain[base_faces].all(axis=1); remap = np.cumsum(retain) - 1
    vgg_faces = remap[base_faces[kept]]; vgg_uvs = vgg_uvs[retain]
    mapped_faces, mapped_weights, mapped_ids = [], [], []
    for vertex_id, point in enumerate(fs_uvs):
        # Search all UV triangles and pick the frontal hit at UV seams.
        found, bary = barycentric(point, vgg_uvs[vgg_faces])
        if not len(found):
            continue
        uv_y = np.einsum("ij,ij->i", bary, vgg_uvs[vgg_faces[found]][:, :, 1])
        choice = int(np.argmax(uv_y))
        mapped_faces.append(vgg_faces[found[choice]])
        mapped_weights.append(bary[choice])
        mapped_ids.append(vertex_id)
    mapped_faces = np.asarray(mapped_faces, dtype=np.int64)
    mapped_weights = np.asarray(mapped_weights, dtype=np.float64)
    mapped_ids = np.asarray(mapped_ids, dtype=np.int64)
    if not np.all(np.isin(NOSE, mapped_ids)):
        raise ValueError("VGGTFace UV topology does not cover every predefined nose vertex")

    def read_predictions(split: str, rows: list[dict]) -> dict:
        uv_root = UV_TRAIN_ROOT if split == "train" else UV_ROOT
        vgg_root = VGG_TRAIN_ROOT if split == "train" else VGG_ROOT
        predictions = {"FaceStudio": {}, "UVFaceFusion": {}, "VGGTFace": {}}
        for row in rows:
            sid = int(row["subject"])
            fs = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
            uv = dense_shape(sid, uv_root, face_ids, weights, fs, uv_faces)
            vgg, faces = read_ply(vgg_root / str(sid) / "result.ply")
            if len(vgg_faces) != len(faces) or not np.array_equal(vgg_faces, faces):
                raise ValueError(f"VGGTFace topology mismatch for subject {sid}")
            vgg468 = np.full((468, 3), np.nan, dtype=np.float64)
            vgg468[mapped_ids] = np.einsum("ij,ijk->ik", mapped_weights, vgg[mapped_faces])
            predictions["FaceStudio"][sid] = (fs, float(np.linalg.norm(fs[129] - fs[358]) /
                                                            np.linalg.norm(fs[133] - fs[362])))
            predictions["UVFaceFusion"][sid] = (uv, measure(read_ply(uv_root / str(sid) / "result.ply")[0], uv_anchors)[0])
            predictions["VGGTFace"][sid] = (vgg468, measure(vgg, vgg_anchors)[0])
        if split == "validation":
            report = json.loads((DATA / "uvfacefusion-3-view-vertex-corrector-0-1-2.json").read_text(encoding="utf-8"))
            correction_rows = {int(row["subject"]): row for row in report["predictions"]}
            if not set(predictions["FaceStudio"]) <= set(correction_rows):
                raise ValueError("Frozen corrector report does not cover every validation subject")
            corrected = {}
            for sid in predictions["FaceStudio"]:
                mesh = np.asarray(correction_rows[sid]["topologyGuardedLocalRatioWarpPositionsCm"],
                                  dtype=np.float64).reshape(468, 3)
                ratio = float(np.linalg.norm(mesh[129] - mesh[358]) /
                              np.linalg.norm(mesh[133] - mesh[362]))
                corrected[sid] = (mesh, ratio)
            predictions["ThreeViewCorrector"] = corrected
        return predictions

    validation_rows = targets["validation"]["rows"]
    validation = read_predictions("validation", validation_rows)
    if args.raw_only:
        scalars = {}
    else:
        train = read_predictions("train", targets["train"]["rows"])
        train_ratio = {int(row["subject"]): float(row["referenceRatio"]) for row in targets["train"]["rows"]}
        scalars = {method: float(np.exp(np.median([
            np.log(train_ratio[sid] / train[method][sid][1]) for sid in train_ratio]))) for method in train}
    val_ratio = {int(row["subject"]): float(row["referenceRatio"]) for row in validation_rows}

    per_subject, summary = {}, {}
    for row in validation_rows:
        sid = int(row["subject"]); target = corrected_target(row).reshape(468, 3)
        reference = val_ratio[sid]
        per_subject[str(sid)] = {}
        for method, (mesh, ratio) in ((name, validation[name][sid]) for name in validation):
            rotation, scale, translation = similarity_transform(mesh[ALIGN], target[ALIGN])
            aligned = scale * mesh @ rotation + translation
            geometry = np.linalg.norm(aligned - target, axis=1) * 10.
            valid = mapped_ids
            raw_ape = abs(ratio / reference - 1.) * 100.
            calibrated_ape = (abs(scalars[method] * ratio / reference - 1.) * 100.
                              if method in scalars else None)
            per_subject[str(sid)][method] = {"wholeMappedPointsMaeMm": float(geometry[valid].mean()),
                "mappedPointCount": int(len(valid)),
                "nose12MaeMm": float(geometry[NOSE].mean()), "ratioApePercent": float(raw_ape),
                **({} if calibrated_ape is None else
                   {"trainCalibratedRatioApePercent": float(calibrated_ape)})}
    for method in validation:
        metrics = ["wholeMappedPointsMaeMm", "nose12MaeMm", "ratioApePercent"]
        if method in scalars:
            metrics.append("trainCalibratedRatioApePercent")
        summary[method] = {metric: summarize(np.asarray([per_subject[str(int(row["subject"]))][method][metric]
                                                        for row in validation_rows]))
                           for metric in metrics}
    result = {"dataset": f"RealDenseFace-Ava256; {len(targets['train']['rows'])} training and {len(validation_rows)} held-out validation identities",
              "subjects": [int(row["subject"]) for row in validation_rows], "views": [0, 1, 2, 3, 4],
              "target": "registered scan-derived corrected FLAME target; dense distances are corresponding-point errors, not raw scan-surface distances",
              "alignment": "seven non-nasal corresponding points 33,133,263,362,61,291,152; excludes alae 129/358",
              "vggMapping": {"method": "VGGTFace canonical UV sampled onto Face Studio vertices; frontal hit selected at UV seams",
                             "mappedFaceStudioVertexIds": mapped_ids.tolist(),
                             "mappedPointCount": int(len(mapped_ids)),
                             "excludedFaceStudioVertexIds": sorted(set(range(468)) - set(mapped_ids.tolist()))},
              "ratioCalibration": {"method": "omitted; this run reports raw ratios only" if args.raw_only else
                                             "median log ratio multiplier fitted on all 232 training identities, then frozen",
                                   "multipliers": None if args.raw_only else scalars},
              "summary": summary, "perSubject": per_subject,
              "paired": {method: {baseline: {metric: paired(
                  np.asarray([per_subject[str(int(row["subject"]))][method][metric] for row in validation_rows]),
                  np.asarray([per_subject[str(int(row["subject"]))][baseline][metric] for row in validation_rows]),
                  20261255 + i)
                  for i, metric in enumerate(["wholeMappedPointsMaeMm", "nose12MaeMm", "ratioApePercent"] +
                                              (["trainCalibratedRatioApePercent"] if method in scalars else []))}
                  for baseline in ("FaceStudio", "UVFaceFusion")}
                  for method in ("UVFaceFusion", "VGGTFace", "ThreeViewCorrector")},
              "limitations": ["RealDenseFace validation has prior project use; this is not a fresh final test.",
                              "Targets are registered scan-derived FLAME fits rather than raw scanner surface points.",
                              "The ratio calibration uses the separate training split; validation does not select the multiplier.",
                              "VGGTFace's UV-to-468 sampling is an approximate surface correspondence."]}
    output = OUT.with_name("realdenseface-dense-baseline-raw-only.json") if args.raw_only else OUT
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "summary": summary,
                      "multipliers": scalars, "paired": result["paired"]}, indent=2))


if __name__ == "__main__":
    main()

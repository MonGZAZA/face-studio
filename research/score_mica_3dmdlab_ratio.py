"""Score two-view MICA mesh-derived nose-width/IOD on the locked 3dMDLab pilot."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_dense_benchmark import barycentric
from score_realdenseface_dense_surface_shape_cues import canonical_fs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "dense-benchmark" / "mica-3dmdlab-ratio-score.json"
ANCHORS = np.asarray([129, 358, 133, 362])


def main() -> None:
    fs, _ = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    face_ids, face_weights, _ = project_template(fs, uv_template, uv_faces)
    queries = np.einsum("ij,ijk->ik", face_weights, uv_coords[uv_faces[face_ids]])

    obj_lines = (DATA / "pixel3dmm/assets/head_template.obj").read_text().splitlines()
    uvs = np.asarray([line.split()[1:3] for line in obj_lines if line.startswith("vt ")], dtype=np.float64)
    uvs[:, 1] = 1 - uvs[:, 1]
    corners = np.asarray([[part.split("/")[:2] for part in line.split()[1:]]
                          for line in obj_lines if line.startswith("f ")], dtype=np.int64) - 1
    mica_faces = corners[:, :, 0]
    target_faces, target_weights = [], []
    for query in queries:
        hit, weights = barycentric(query, uvs[corners[:, :, 1]])
        if len(hit) != 1:
            raise ValueError(f"Ambiguous MICA UV lookup: {len(hit)} containing faces")
        target_faces.append(hit[0]); target_weights.append(weights[0])
    target_faces = np.asarray(target_faces, dtype=np.int64)
    target_weights = np.asarray(target_weights, dtype=np.float64)

    base = json.loads((DATA / "dense-benchmark/3dmdlab-face-studio-surface-comparison.json").read_text())
    rows = []
    for row in base["rows"]:
        sid = int(row["subject"])
        mesh_path = DATA / "dense-benchmark/mica-3dmdlab-meshes" / f"subject-{sid:03d}.ply"
        vertices, faces = read_ply(mesh_path)
        if not np.array_equal(faces, mica_faces):
            raise ValueError(f"Unexpected MICA topology for subject {sid}")
        mapped = np.einsum("ij,ijk->ik", target_weights, vertices[mica_faces[target_faces]])
        alar_width = np.linalg.norm(mapped[129] - mapped[358])
        iwd = np.linalg.norm(mapped[133] - mapped[362])
        mica_ratio = float(alar_width / iwd)
        ape = abs(mica_ratio - float(row["scanRatio"])) / float(row["scanRatio"]) * 100
        rows.append({
            "subject": sid,
            "captureKey": row["captureKey"],
            "scanRatio": float(row["scanRatio"]),
            "MICA": {"predictedRatio": mica_ratio, "apePercent": ape},
            "baselines": {
                name: {"predictedRatio": float(row["predictedRatios"][name]),
                       "apePercent": float(row["ratioErrorsPercent"][name])}
                for name in ("Face Studio", "UVFaceFusion")
            },
        })

    identities = sorted({r["subject"] for r in rows})
    if len(identities) != 4 or len(rows) != 8:
        raise ValueError(f"Expected 4 people and 8 scan captures, got {len(identities)} and {len(rows)}")
    identity = {sid: [r for r in rows if r["subject"] == sid] for sid in identities}
    methods = ("MICA", "Face Studio", "UVFaceFusion")
    subject_ape = {name: np.asarray([np.mean([r["MICA"]["apePercent"] if name == "MICA"
                                              else r["baselines"][name]["apePercent"] for r in identity[sid]])
                                    for sid in identities]) for name in methods}
    rng = np.random.default_rng(20261226)
    paired = {}
    for baseline in ("Face Studio", "UVFaceFusion"):
        delta = subject_ape["MICA"] - subject_ape[baseline]
        boot = rng.choice(delta, size=(100_000, len(delta)), replace=True).mean(axis=1)
        paired[baseline] = {
            "meanSubjectApeDeltaMicaMinusBaseline": float(delta.mean()),
            "subjectBootstrap95CI": [float(v) for v in np.quantile(boot, [.025, .975])],
            "subjectsImproved": int(np.sum(delta < 0)),
            "subjectsWorsened": int(np.sum(delta > 0)),
        }
    result = {
        "dataset": "iBUG 3dMDLab, four people and eight paired scans",
        "protocol": "MICA identity mesh averaged from the same two photos supplied to Face Studio; mapped to Face Studio's 468-point topology by the released UV atlas. Ratio computed from mesh vertices 129/358 divided by 133/362. No 3dMD scans used in inference or parameter selection.",
        "MICA": {"meanCaptureApePercent": float(np.mean([r["MICA"]["apePercent"] for r in rows])),
                 "meanSubjectApePercent": float(subject_ape["MICA"].mean())},
        "baselines": {name: {"meanCaptureApePercent": float(np.mean([r["baselines"][name]["apePercent"] for r in rows])),
                             "meanSubjectApePercent": float(subject_ape[name].mean())}
                      for name in methods[1:]},
        "paired": paired,
        "limitations": [
            "Only four independent people; subject-bootstrap intervals are descriptive and imprecise.",
            "This evaluates one scan-derived ratio, not dense surface accuracy or other nasal dimensions.",
            "The 3dMDLab pilot has already been used for prior diagnostic experiments and is not a fresh final test cohort.",
            "Cross-topology MICA-to-Face-Studio readout uses UV barycentric transfer and inherits that mapping's error.",
        ],
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()

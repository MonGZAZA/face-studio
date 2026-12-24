"""Prepare a five-view FaceScape ratio benchmark without guessing landmarks.

The official FaceScape package stores calibrated multi-view tuples under
``<id>/<expression>/`` and a matching mesh under a separate mesh root.  This
script selects five valid views by camera yaw and writes a manifest.  It
requires an explicit JSON mapping (or the official landmark_indices.npz plus
four key names) for the two nasal and two inner-eye landmarks; silently
choosing arbitrary mesh vertices would invalidate the ratio benchmark.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def read_params(path):
    params = json.loads(Path(path).read_text())
    views = []
    for key, value in params.items():
        if not key.endswith("_valid") or not bool(value):
            continue
        prefix = key[:-6]
        required = [f"{prefix}_{suffix}" for suffix in ("K", "Rt", "width", "height")]
        if not all(item in params for item in required):
            continue
        rt = np.asarray(params[f"{prefix}_Rt"], dtype=float)
        if rt.shape == (4, 4):
            rt = rt[:3]
        if rt.shape != (3, 4):
            raise ValueError(f"Unexpected Rt shape for view {prefix}: {rt.shape}")
        center = -rt[:, :3].T @ rt[:, 3]
        yaw = float(np.degrees(np.arctan2(center[0], center[2])))
        views.append({"view": int(prefix), "yaw_deg": yaw, "K": params[f"{prefix}_K"],
                      "height": int(params[f"{prefix}_height"]),
                      "distortion": params.get(f"{prefix}_distortion", [])})
    if len(views) < 5:
        raise ValueError(f"Only {len(views)} valid calibrated views in {path}; need at least five")
    return sorted(views, key=lambda row: row["yaw_deg"])


def select_five_views(views, max_yaw_error_deg=20.0):
    # Fixed protocol: nearest valid views to approximately -60, -30, 0, 30, 60 degrees.
    targets = (-60.0, -30.0, 0.0, 30.0, 60.0)
    chosen = []
    used = set()
    for target in targets:
        candidates = sorted(((abs(row["yaw_deg"] - target), row["view"], row)
                             for row in views if row["view"] not in used), key=lambda item: (item[0], item[1]))
        if not candidates or candidates[0][0] > max_yaw_error_deg:
            nearest = None if not candidates else candidates[0][0]
            raise ValueError(f"No unused valid view within {max_yaw_error_deg} degrees of target {target}; nearest={nearest}")
        row = candidates[0][2]
        used.add(row["view"])
        chosen.append(row)
    return chosen


def load_landmark_mapping(path):
    mapping = json.loads(Path(path).read_text())
    required = ("left_alare", "right_alare", "left_endocanthion", "right_endocanthion")
    if set(required) - set(mapping):
        raise ValueError(f"Landmark mapping must contain {required}")
    values = {key: int(mapping[key]) for key in required}
    if len(set(values.values())) != 4 or min(values.values()) < 0:
        raise ValueError("Landmark indices must be four distinct non-negative integers")
    return values


def read_ply_vertices(path):
    raw = Path(path).read_bytes()
    header_end = raw.find(b"end_header")
    if header_end < 0:
        raise ValueError(f"PLY header missing: {path}")
    header = raw[:header_end].decode("ascii", errors="strict").splitlines()
    count = int(next(line for line in header if line.startswith("element vertex ")).split()[-1])
    data_offset = raw.find(b"\n", header_end) + 1
    if any(line.startswith("format ascii") for line in header):
        body = raw[data_offset:].decode("ascii").splitlines()
        vertices = np.asarray([[float(x) for x in line.split()[:3]] for line in body[:count]], dtype=float)
    elif any(line.startswith("format binary_little_endian") for line in header):
        properties = [line for line in header if line.startswith("property ")]
        if properties[:3] != ["property float x", "property float y", "property float z"]:
            raise ValueError("FaceScape PLY must begin with float x/y/z vertex properties")
        vertices = np.frombuffer(raw, dtype="<f4", count=count * 3, offset=data_offset).reshape(count, 3).astype(float)
    else:
        raise ValueError("Unsupported PLY encoding; expected ASCII or binary little-endian")
    if vertices.shape != (count, 3) or not np.isfinite(vertices).all():
        raise ValueError(f"Invalid vertex table in {path}")
    return vertices


def build_manifest(image_root, mesh_root, landmark_map, expressions=("1_neutral",)):
    rows = []
    for identity_dir in sorted(Path(image_root).iterdir()):
        if not identity_dir.is_dir() or not identity_dir.name.isdigit():
            continue
        for expression in expressions:
            tuple_dir = identity_dir / expression
            params_path = tuple_dir / "params.json"
            mesh_path = Path(mesh_root) / identity_dir.name / f"{expression.split('_', 1)[0]}_{expression.split('_', 1)[1]}.ply"
            if not params_path.exists() or not mesh_path.exists():
                continue
            available_views = [view for view in read_params(params_path)
                               if (tuple_dir / f"{view['view']}.jpg").exists()]
            if len(available_views) < 5:
                continue
            views = select_five_views(available_views)
            vertices = read_ply_vertices(mesh_path)
            points = np.asarray([vertices[landmark_map[key]] for key in
                                 ("left_alare", "right_alare", "left_endocanthion", "right_endocanthion")])
            ratio = float(np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3]))
            rows.append({"identity": identity_dir.name, "expression": expression,
                         "mesh": str(mesh_path), "landmark_indices": landmark_map,
                         "truth_ratio": ratio, "views": [{**view, "image": str(tuple_dir / f"{view['view']}.jpg")} for view in views]})
    if not rows:
        raise ValueError("No complete FaceScape tuples found")
    return {"protocol": {"view_targets_yaw_deg": [-60, -30, 0, 30, 60], "expression": list(expressions),
                          "landmark_source": "explicit FaceScape topology-uniform mesh indices"}, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--mesh-root", required=True)
    parser.add_argument("--landmark-map", required=True, help="JSON with left_alare/right_alare/left_endocanthion/right_endocanthion indices")
    parser.add_argument("--output", required=True)
    parser.add_argument("--expression", default="1_neutral", help="Expression tuple directory, e.g. 1_neutral or 4_anger")
    args = parser.parse_args()
    manifest = build_manifest(args.image_root, args.mesh_root, load_landmark_mapping(args.landmark_map), (args.expression,))
    Path(args.output).write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"rows": len(manifest["rows"]), "output": args.output}, indent=2))


if __name__ == "__main__":
    main()

"""Verify a Face Studio ASCII PLY + measurements JSON export pair.

Checks that both files identify the same mesh, that the PLY is structurally
valid, and that the exact uncalibrated proportion metrics can be recomputed
from its exported vertices. Coordinates and linear measurements are in cm.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _fnv1a64(text: str) -> str:
    value = 0xCBF29CE484222325
    for char in text:
        value ^= ord(char)
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def read_ascii_ply(path: Path):
    lines = path.read_text(encoding="ascii").splitlines()
    if not lines or lines[0] != "ply":
        raise ValueError(f"{path} is not a PLY file")
    if "format ascii 1.0" not in lines:
        raise ValueError("Only ASCII PLY 1.0 exports are supported")
    vertices = faces = None
    expected_hash = None
    end = None
    for i, line in enumerate(lines):
        fields = line.split()
        if fields[:2] == ["element", "vertex"]:
            vertices = int(fields[2])
        elif fields[:2] == ["element", "face"]:
            faces = int(fields[2])
        elif fields[:2] == ["comment", "geometry-fingerprint"]:
            expected_hash = fields[2].removeprefix("fnv1a64:")
        elif line == "end_header":
            end = i + 1
            break
    if end is None or vertices is None or faces is None or expected_hash is None:
        raise ValueError("PLY header is missing counts, fingerprint, or end_header")
    body = lines[end:]
    if len(body) != vertices + faces:
        raise ValueError(f"PLY body has {len(body)} rows; expected {vertices + faces}")
    coords: list[tuple[float, float, float]] = []
    coord_tokens: list[str] = []
    for row in body[:vertices]:
        parts = row.split()
        if len(parts) != 3:
            raise ValueError("Each vertex row must contain exactly x y z")
        xyz = tuple(float(part) for part in parts)
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError("PLY contains a non-finite coordinate")
        coords.append(xyz)
        coord_tokens.extend(parts)
    triangles: list[tuple[int, int, int]] = []
    triangle_tokens: list[str] = []
    for row in body[vertices:]:
        parts = row.split()
        if len(parts) != 4 or parts[0] != "3":
            raise ValueError("Each face row must contain 3 and three vertex indices")
        tri = tuple(int(part) for part in parts[1:])
        if any(index < 0 or index >= vertices for index in tri):
            raise ValueError("PLY face index is out of bounds")
        triangles.append(tri)
        triangle_tokens.extend(str(index) for index in tri)
    canonical = "\n".join([f"v{vertices}", f"f{faces}", *coord_tokens, *triangle_tokens])
    actual_hash = _fnv1a64(canonical)
    if actual_hash != expected_hash:
        raise ValueError(f"PLY fingerprint mismatch: header {expected_hash}, recomputed {actual_hash}")
    return coords, triangles, f"fnv1a64:{actual_hash}"


def _distance(points, a: int, b: int) -> float:
    return math.dist(points[a], points[b])


def _ratio_values(points):
    y = lambda i: points[i][1]
    icd = _distance(points, 133, 362)
    alar = _distance(points, 129, 358)
    mouth = _distance(points, 61, 291)
    eye_width = (_distance(points, 133, 33) + _distance(points, 362, 263)) / 2
    middle = y(9) - y(2)
    lower = y(2) - y(152)
    stomion = (y(13) + y(14)) / 2
    upper_lower = (y(2) - stomion) / (stomion - y(152))
    return {
        "nose-icd": alar / icd,
        "mouth-nose": mouth / alar,
        "eye-icd": eye_width / icd,
        "thirds": middle / lower,
        "lower-split": upper_lower,
    }


def verify(mesh_path: Path, json_path: Path, tolerance: float = 1e-8) -> dict:
    export = json.loads(json_path.read_text(encoding="utf-8"))
    points, triangles, fingerprint = read_ascii_ply(mesh_path)
    if export.get("meshFile") != mesh_path.name:
        raise ValueError(f"JSON names {export.get('meshFile')!r}, not {mesh_path.name!r}")
    if export.get("geometryFingerprint") != fingerprint:
        raise ValueError("PLY and JSON geometry fingerprints do not match")
    geometry = export.get("geometry", {})
    if geometry.get("vertices") != len(points) or geometry.get("triangles") != len(triangles):
        raise ValueError("PLY counts do not match the JSON geometry descriptor")
    if geometry.get("coordinateUnit") != "cm":
        raise ValueError("Expected centimetre coordinates")
    reported = {item["id"]: float(item["value"]) for item in export.get("measurements", [])}
    recomputed = _ratio_values(points)
    checked = {}
    for metric_id, expected in recomputed.items():
        if metric_id not in reported:
            continue
        difference = abs(reported[metric_id] - expected)
        checked[metric_id] = {"json": reported[metric_id], "mesh": expected, "abs_diff": difference}
        if difference > tolerance:
            raise ValueError(f"{metric_id} differs by {difference:g} (tolerance {tolerance:g})")
    if not checked:
        raise ValueError("No independently recomputable core ratio metrics were present in JSON")
    return {
        "status": "verified",
        "mesh": str(mesh_path),
        "measurements": str(json_path),
        "vertex_count": len(points),
        "triangle_count": len(triangles),
        "geometry_fingerprint": fingerprint,
        "checked_ratios": checked,
        "tolerance": tolerance,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="Exported face-studio-mesh.ply")
    parser.add_argument("measurements", type=Path, help="Paired face-studio-measurements.json")
    parser.add_argument("--tolerance", type=float, default=1e-8)
    args = parser.parse_args()
    print(json.dumps(verify(args.mesh, args.measurements, args.tolerance), indent=2))


if __name__ == "__main__":
    main()

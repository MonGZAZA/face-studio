"""Local nasal contour pilot using image edges and a deformable canonical patch."""
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ratio_geometry import project


def canonical_triangles():
    source = Path(__file__).resolve().parents[1] / 'src/data/canonicalFace.ts'
    command = 'const {CANONICAL_TRIANGLES} = await import(process.argv[1]); console.log(Array.from(CANONICAL_TRIANGLES).join(","));'
    result = subprocess.check_output(['node', '--input-type=module', '-e', command, source.as_uri()], text=True)
    return np.fromstring(result, sep=',', dtype=int).reshape(-1, 3)


def local_edges(canonical, triangles, nose_points, radius=1.5):
    adjacent = defaultdict(list)
    for index, triangle in enumerate(triangles):
        for a, b in zip(triangle, np.roll(triangle, 1), strict=True):
            adjacent[tuple(sorted((a, b)))].append(index)
    groups = []
    for nose in nose_points:
        close = set(np.flatnonzero(np.linalg.norm(canonical - canonical[nose], axis=1) <= radius))
        group = [(edge, incident) for edge, incident in adjacent.items() if len(incident) == 2 and set(edge) <= close]
        groups.append((np.array([e for e, _ in group]), np.array([t for _, t in group])))
    return groups


def points_frontmost(midpoints, pixels, depths, triangles, tolerance=0.03):
    """Reject edge midpoints occluded by a closer triangle in the same view."""
    if not len(midpoints):
        return np.empty(0, dtype=bool)
    polygon = pixels[triangles]
    ab = polygon[:, 1] - polygon[:, 0]
    ac = polygon[:, 2] - polygon[:, 0]
    cross = ab[:, 0] * ac[:, 1] - ac[:, 0] * ab[:, 1]
    away = midpoints[:, None, :2] - polygon[None, :, 0]
    safe = np.where(np.abs(cross) > 1e-8, cross, 1)
    u = (away[..., 0] * ac[:, 1] - away[..., 1] * ac[:, 0]) / safe
    v = (ab[:, 0] * away[..., 1] - ab[:, 1] * away[..., 0]) / safe
    inside = (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1.00001) & (np.abs(cross) > 1e-8)
    triangle_z = depths[triangles]
    reciprocal_z = ((1 - u - v) / triangle_z[:, 0] + u / triangle_z[:, 1] + v / triangle_z[:, 2])
    return ~np.any(inside & (reciprocal_z > 1 / (midpoints[:, 2:3] - tolerance)), axis=1)


def contour_refine(canonical, triangles, groups, target, initial, cameras, intrinsics, frames):
    base = canonical.copy()
    weights = np.maximum(0, 1 - (np.linalg.norm(base[:, None, :] - base[target[:2]], axis=2) / 1.25) ** 2) ** 2
    shifts = initial[:2] - base[target[:2]]
    base += weights @ shifts
    base[target] = initial
    gradients = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 15, 45)
        gradients.append(cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3))

    def cost(vertices, group):
        edges, incident = group
        residuals = []
        for camera, distance_map in zip(cameras, gradients, strict=True):
            positions = vertices @ camera[:, :3].T + camera[:, 3]
            xy = project((intrinsics @ camera)[None], vertices)[0]
            triangle = positions[triangles]
            normals = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
            front = (normals * -triangle[:, 0]).sum(axis=1) > 0
            edges_in_view = edges[front[incident[:, 0]] != front[incident[:, 1]]]
            if not len(edges_in_view):
                continue
            camera_points = positions[edges_in_view].mean(axis=1)
            projected = camera_points @ intrinsics.T
            pixel = projected[:, :2] / projected[:, 2:]
            frontmost = points_frontmost(np.column_stack((pixel, camera_points[:, 2])), xy, positions[:, 2], triangles)
            valid = np.rint(pixel[frontmost]).astype(int)
            height, width = distance_map.shape
            valid = valid[(valid[:, 0] >= 0) & (valid[:, 0] < width) & (valid[:, 1] >= 0) & (valid[:, 1] < height)]
            residuals.extend(distance_map[valid[:, 1], valid[:, 0]])
        return residuals

    endpoints = initial.copy()
    used = 0
    for side, group in enumerate(groups):
        initial_cost = cost(base, group)
        if len(initial_cost) < 2 or np.median(initial_cost) > 8:
            continue
        used += 1
        def score(delta):
            shifted = base.copy()
            shifted[:, 0] += weights[:, side] * delta
            residual = cost(shifted, group)
            if len(residual) < max(2, len(initial_cost) // 2):
                return np.inf
            return np.mean(np.minimum(residual, 12)) + 3 * abs(delta)
        adjustment = min(np.linspace(-0.3, 0.3, 13), key=score)
        endpoints[side, 0] += adjustment
    return endpoints, used

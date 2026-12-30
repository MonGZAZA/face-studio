"""Check whether RDF's 468-point topology supports exact horizontal flip TTA."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

root = Path('/content/workspace')
geo_path = root / 'research-data/cgf-geometric-cache.npz'
out_dir = root / 'artifacts/agent2_colab_explorer'
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / 'agent2_w80_mirror_map_feasibility_result.json'
with np.load(geo_path, allow_pickle=False) as z:
    shapes = z['tr_b_m_full'].astype(np.float64)
    faces = z['triangles'].astype(np.int64)
mean = shapes.mean(axis=0)
mid = 0.5 * (mean[:, 0].min() + mean[:, 0].max())
mirrored = mean.copy()
mirrored[:, 0] = 2 * mid - mirrored[:, 0]
scale = float(np.linalg.norm(np.ptp(mean, axis=0)))
cost = np.linalg.norm(mirrored[:, None, :] - mean[None, :, :], axis=2)
rows, cols = linear_sum_assignment(cost)
perm = np.empty(len(rows), dtype=np.int64)
perm[rows] = cols
bijective = bool(np.array_equal(np.sort(perm), np.arange(len(perm))))
involution = bool(np.array_equal(perm[perm], np.arange(len(perm))))
mapped_faces = np.sort(perm[faces], axis=1)
face_set = {tuple(x) for x in np.sort(faces, axis=1)}
mapped_set = {tuple(x) for x in mapped_faces}
topology_preserved = mapped_set == face_set and len(mapped_faces) == len(face_set)
matched = cost[np.arange(len(perm)), perm]
result = {
    'vertices': int(len(perm)), 'triangles': int(len(faces)),
    'bijective': bijective, 'involution': involution,
    'triangle_topology_preserved': bool(topology_preserved),
    'mirror_residual_rms_fraction_face_diagonal': float(np.sqrt(np.mean(matched**2)) / scale),
    'mirror_residual_max_fraction_face_diagonal': float(matched.max() / scale),
    'mirror_residual_rms_mm': float(np.sqrt(np.mean(matched**2))),
    'mirror_residual_max_mm': float(matched.max()),
    'permutation': perm.tolist(),
    'pass': bool(bijective and involution and topology_preserved),
    'method': 'Hungarian assignment of mean RDF-232 468-vertex shape reflected about its x midplane; topology and involution checked exactly',
}
out_path.write_text(json.dumps(result, indent=2))
print(json.dumps({k: v for k, v in result.items() if k != 'permutation'}, indent=2))

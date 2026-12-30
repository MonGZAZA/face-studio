"""Audit W80's derived mirror permutation against MediaPipe's canonical OBJ."""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
URL = 'https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj'
raw = urllib.request.urlopen(URL, timeout=30).read()
verts, faces = [], []
for line in raw.decode('utf-8').splitlines():
    if line.startswith('v '):
        verts.append([float(x) for x in line.split()[1:4]])
    elif line.startswith('f '):
        faces.append([int(x.split('/')[0]) - 1 for x in line.split()[1:4]])
v = np.asarray(verts, dtype=np.float64)
tri = np.asarray(faces, dtype=np.int64)
mid = 0.5 * (v[:, 0].min() + v[:, 0].max())
reflected = v.copy()
reflected[:, 0] = 2 * mid - reflected[:, 0]
cost = np.linalg.norm(reflected[:, None, :] - v[None, :, :], axis=2)
rows, cols = linear_sum_assignment(cost)
perm = np.empty(len(rows), dtype=np.int64)
perm[rows] = cols
old = json.loads((OUT / 'agent2_w80_mirror_map_feasibility_result.json').read_text())
old_perm = np.asarray(old['permutation'], dtype=np.int64)
mapped_faces = {tuple(x) for x in np.sort(perm[tri], axis=1)}
face_set = {tuple(x) for x in np.sort(tri, axis=1)}
matched = cost[np.arange(len(perm)), perm]
result = {
    'source_url': URL,
    'source_sha256': hashlib.sha256(raw).hexdigest(),
    'vertices': int(len(v)), 'triangles': int(len(tri)),
    'bijective': bool(np.array_equal(np.sort(perm), np.arange(len(perm)))),
    'involution': bool(np.array_equal(perm[perm], np.arange(len(perm)))),
    'triangle_topology_preserved': bool(mapped_faces == face_set and len(mapped_faces) == len(face_set)),
    'permutation_exactly_matches_w80_rdf_mean_map': bool(np.array_equal(perm, old_perm)),
    'different_indices': np.flatnonzero(perm != old_perm).astype(int).tolist(),
    'canonical_mirror_residual_rms': float(np.sqrt(np.mean(matched**2))),
    'canonical_mirror_residual_max': float(matched.max()),
    'permutation': perm.tolist(),
}
result['pass'] = all(result[k] for k in ('bijective', 'involution', 'triangle_topology_preserved', 'permutation_exactly_matches_w80_rdf_mean_map'))
path = OUT / 'agent2_w80_canonical_mirror_audit_result.json'
path.write_text(json.dumps(result, indent=2))
print(json.dumps({k: val for k, val in result.items() if k != 'permutation'}, indent=2), flush=True)

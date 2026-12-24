"""Create 468-point scan targets by fixed-anchor registration to held-out FLAME surfaces."""
from __future__ import annotations

import json
from pathlib import Path

import igl
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'
INPUT = DATA / 'realdenseface-shape-correction-inputs.json'
REGISTRATIONS = DATA / 'RealDenseFace-Ava256' / 'registrations'
FLAME_ASSETS = DATA / 'dense-weights' / 'realdenseface-flame-assets.npz'
ANCHOR_IDS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def similarity_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    x, y = source - source_mean, target - target_mean
    u, singular, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    scale = float(np.sum(singular * np.diag(correction)) / np.sum(x * x))
    translation = target_mean - scale * source_mean @ rotation
    return rotation, scale, translation


def target_shape(row: dict, faces: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    path = REGISTRATIONS / f"{row['sourceSubject']}.npz"
    registration = np.load(path, allow_pickle=False)
    ids = np.flatnonzero(registration['frame_ids'].astype(str) == str(row['sourceFrame']))
    if len(ids) != 1:
        raise ValueError(f"Expected one source frame {row['sourceFrame']} in {path.name}")
    scan = registration['vertices_world'][int(ids[0])].astype(np.float64)
    observed = np.asarray(row['positionsCm'], dtype=np.float64).reshape(-1, 3) * 10.0
    anchors = np.asarray(row['referencePointsWorld'], dtype=np.float64)
    rotation, scale, translation = similarity_transform(observed[ANCHOR_IDS], anchors)
    registered = scale * observed @ rotation + translation
    nearest_vertex_distance = cKDTree(scan).query(registered, k=1, workers=-1)[0]
    surface_distance_sq, _, target_world = igl.point_mesh_squared_distance(registered, scan, faces)
    surface_distance = np.sqrt(np.maximum(surface_distance_sq, 0))
    target_observed_frame = ((target_world - translation) @ rotation.T) / scale
    diagnostics = {
        'meanNearestVertexDistanceMm': float(nearest_vertex_distance.mean()),
        'meanTriangleSurfaceDistanceMm': float(surface_distance.mean()),
        'maxTriangleSurfaceDistanceMm': float(surface_distance.max()),
    }
    return target_observed_frame / 10.0, diagnostics


def main() -> None:
    data = json.loads(INPUT.read_text(encoding='utf-8'))
    output = {
        'protocol': 'For each subject, map the five-view Face Studio mesh into the registered FLAME frame using the four scan-derived anchors (alar R/L, inner eye R/L); use nearest registered scan vertex for each of 468 Face Studio points; inverse-transform those targets back to the observed mesh frame. Scan labels are training targets only; validation surfaces are kept for independent surface scoring.',
        'anchorIds': ANCHOR_IDS.tolist(), 'datasets': {},
    }
    output['protocol'] = output['protocol'].replace(
        'use nearest registered scan vertex for each of 468 Face Studio points',
        'project each Face Studio point to the exact closest point on the registered FLAME triangle surface with libigl')
    faces = np.load(FLAME_ASSETS, allow_pickle=False)['faces'].astype(np.int64)
    for split, split_data in data['datasets'].items():
        rows = []
        projection_diagnostics = []
        for row in split_data['rows']:
            target, diagnostics = target_shape(row, faces)
            rows.append({**row, 'targetPositionsCm': target.reshape(-1).tolist()})
            projection_diagnostics.append(diagnostics)
        output['datasets'][split] = {
            'subjects': len(rows),
            'targetProjectionDiagnostics': {
                key: float(np.mean([item[key] for item in projection_diagnostics]))
                for key in projection_diagnostics[0]
            },
            'rows': rows,
        }
    destination = DATA / 'realdenseface-shape-correction-targets.json'
    destination.write_text(json.dumps(output, separators=(',', ':')) + '\n', encoding='utf-8')
    print(json.dumps({split: summary['subjects'] for split, summary in output['datasets'].items()}, indent=2))
    print(destination)


if __name__ == '__main__':
    main()

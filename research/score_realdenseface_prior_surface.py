"""Fixed-anchor surface comparison for five-photo prior depths on held-out RealDenseFace scans."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from dense_ply_io import read_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'
PREDICTIONS = DATA / 'realdenseface-prior-surface-predictions.json'
REGISTRATIONS = DATA / 'RealDenseFace-Ava256' / 'registrations'
FLAME_ASSETS = DATA / 'dense-weights' / 'realdenseface-flame-assets.npz'
SAMPLE_COUNT = 20_000
ANCHOR_IDS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def similarity_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    x, y = source - source_mean, target - target_mean
    u, singular, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    scale = float(np.sum(singular * np.diag(correction)) / np.sum(x * x))
    translation = target_mean - scale * source_mean @ rotation
    return rotation, scale, translation, correction


def sample_surface(vertices: np.ndarray, faces: np.ndarray, seed: int) -> np.ndarray:
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(faces), SAMPLE_COUNT, p=areas / areas.sum())
    uv = rng.random((SAMPLE_COUNT, 2))
    flip = uv.sum(axis=1) > 1
    uv[flip] = 1 - uv[flip]
    tri = triangles[selected]
    return tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])


def surface_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    forward = cKDTree(target).query(prediction, workers=-1)[0]
    backward = cKDTree(prediction).query(target, workers=-1)[0]
    distances = np.r_[forward, backward]
    return {'mean_mm': float(distances.mean()), 'median_mm': float(np.median(distances)),
            'p90_mm': float(np.quantile(distances, .9))}


def paired_ci(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(50_000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(samples, [.025, .975])]


def main() -> None:
    predictions = json.loads(PREDICTIONS.read_text(encoding='utf-8'))
    flame_assets = np.load(FLAME_ASSETS, allow_pickle=False)
    truth_faces = flame_assets['faces'].astype(np.int64)
    pred_faces = np.asarray(predictions['triangles'], dtype=np.int64).reshape(-1, 3)
    rows = []
    for item in predictions['rows']:
        registration_path = REGISTRATIONS / f"{item['sourceSubject']}.npz"
        if not registration_path.is_file():
            raise FileNotFoundError(registration_path)
        registration = np.load(registration_path, allow_pickle=False)
        matches = np.flatnonzero(registration['frame_ids'].astype(str) == str(item['sourceFrame']))
        if len(matches) != 1:
            raise ValueError(f"Expected one frame {item['sourceFrame']} in {registration_path.name}")
        target_vertices = registration['vertices_world'][int(matches[0])].astype(np.float64)
        target_points = np.asarray(item['referencePointsWorld'], dtype=np.float64)
        target_anchors = target_points[[0, 1, 2, 3]]
        target_surface = sample_surface(target_vertices, truth_faces, 20261230 + int(item['subject']))
        method_values = {}
        for depth in (1, 4):
            positions = np.asarray(item[f'depth{depth}Positions'], dtype=np.float64).reshape(-1, 3) * 10.0
            rotation, scale, translation, _ = similarity_transform(positions[ANCHOR_IDS], target_anchors)
            aligned = scale * positions @ rotation + translation
            predicted_surface = sample_surface(aligned, pred_faces, 20261240 + int(item['subject']))
            method_values[f'depth{depth}'] = surface_metrics(predicted_surface, target_surface)
        rows.append({'subject': item['subject'], **method_values,
                     'depth4_minus_depth1_mm': method_values['depth4']['mean_mm'] - method_values['depth1']['mean_mm']})

    delta = np.asarray([row['depth4_minus_depth1_mm'] for row in rows])
    result = {
        'dataset': predictions['dataset'],
        'protocol': '20k area-weighted surface samples from each Face Studio mesh and registered FLAME validation mesh; one similarity fit using scan-derived alar and inner-eye anchors; symmetric nearest-surface Chamfer; no free ICP; reference surfaces are registered model fits to real capture data, not raw scanner point clouds.',
        'subjects': len(rows), 'rows': rows,
        'depth1_mean_surface_error_mm': float(np.mean([row['depth1']['mean_mm'] for row in rows])),
        'depth4_mean_surface_error_mm': float(np.mean([row['depth4']['mean_mm'] for row in rows])),
        'depth4_minus_depth1_mean_mm': float(delta.mean()),
        'paired_subject_bootstrap_95_ci_mm': paired_ci(delta, 20261231),
    }
    output = DATA / 'realdenseface-prior-surface-score.json'
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: result[key] for key in ('subjects', 'depth1_mean_surface_error_mm',
          'depth4_mean_surface_error_mm', 'depth4_minus_depth1_mean_mm', 'paired_subject_bootstrap_95_ci_mm')}, indent=2))


if __name__ == '__main__':
    main()

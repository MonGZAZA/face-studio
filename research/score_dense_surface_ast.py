"""Exploratory surface diagnostic for official dense outputs on AST-Face OBJ meshes.

AST-Face's formal benchmark in this branch uses registered 468-point meshes.
This script additionally compares the released dense OBJ surface to each model
output after similarity normalization and point-to-point ICP. It is explicitly
labelled a diagnostic: ICP removes pose and scale ambiguity and can hide
systematic errors, so these numbers are not claimed as a scan-to-mesh metric.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'


def read_obj(path: Path) -> np.ndarray:
    points = []
    with path.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if line.startswith('v '):
                fields = line.split()
                points.append([float(fields[1]), float(fields[2]), float(fields[3])])
    if not points:
        raise ValueError(f'No vertices in {path}')
    return np.asarray(points, dtype=np.float64)


def read_ply(path: Path) -> np.ndarray:
    data = path.read_bytes()
    end = data.find(b'end_header\n')
    if end < 0:
        raise ValueError(f'No PLY header in {path}')
    header_end = end + len(b'end_header\n')
    header = data[:header_end].decode('ascii', errors='replace').splitlines()
    vertices = next(int(line.split()[2]) for line in header if line.startswith('element vertex '))
    properties = [line.split()[-1] for line in header if line.startswith('property ') and not line.startswith('property list')]
    if properties[:3] != ['x', 'y', 'z']:
        raise ValueError(f'Unexpected PLY vertex properties in {path}: {properties[:3]}')
    if 'binary_little_endian' in header[1]:
        return np.frombuffer(data, dtype='<f8', offset=header_end, count=vertices * 3).reshape(vertices, 3).copy()
    lines = data[header_end:].decode('ascii', errors='replace').splitlines()
    return np.asarray([[float(x) for x in lines[i].split()[:3]] for i in range(vertices)], dtype=np.float64)


def sample(points: np.ndarray, count: int, seed: int) -> np.ndarray:
    if len(points) <= count:
        return points
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), count, replace=False)]


def normalize(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Center and isotropically scale source to target before rigid ICP."""
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_centered = source - source_center
    target_centered = target - target_center
    scale = np.sqrt(np.mean(np.sum(target_centered * target_centered, axis=1))) / max(
        np.sqrt(np.mean(np.sum(source_centered * source_centered, axis=1))), 1e-12)
    return source_centered * scale + target_center, scale


def best_rigid_icp(source: np.ndarray, target: np.ndarray, iterations: int = 30) -> tuple[np.ndarray, float]:
    """Small NumPy ICP implementation; source and target already share scale."""
    transformed = source.copy()
    tree = cKDTree(target)
    previous = None
    for _ in range(iterations):
        distances, indices = tree.query(transformed, k=1)
        # Trim the farthest 10% to avoid hair/neck/topology mismatch dominating.
        keep = distances <= np.quantile(distances, .9)
        a, b = transformed[keep], target[indices[keep]]
        a_mean, b_mean = a.mean(axis=0), b.mean(axis=0)
        u, _, vt = np.linalg.svd((a - a_mean).T @ (b - b_mean))
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:
            vt[-1] *= -1
            r = vt.T @ u.T
        t = b_mean - a_mean @ r.T
        transformed = transformed @ r.T + t
        current = float(np.mean(distances[keep]))
        if previous is not None and abs(previous - current) < 1e-8:
            break
        previous = current
    return transformed, float(previous or 0.0)


def chamfer(source: np.ndarray, target: np.ndarray, unit_to_mm: float = 10.0) -> dict[str, float]:
    forward = cKDTree(target).query(source, k=1)[0]
    backward = cKDTree(source).query(target, k=1)[0]
    distances = np.concatenate([forward, backward])
    return {
        'chamfer_l1_mm': float(np.mean(distances) * unit_to_mm),
        'chamfer_l2_mm': float(np.sqrt(np.mean(distances * distances)) * unit_to_mm),
        'p95_mm': float(np.quantile(distances, .95) * unit_to_mm),
    }


def main() -> None:
    models = {'uvfacefusion': 'uvfacefusion', 'vggtface': 'vggtface'}
    rows = []
    for subject_dir in sorted((DATA / 'dense-benchmark' / 'uvfacefusion' / 'all' / 'subjects').iterdir(), key=lambda p: int(p.name)):
        subject = int(subject_dir.name)
        output = {}
        truth_path = DATA / 'ast-face' / 'neutral' / 'ASTFace_Public' / f'ast{subject + 1:03d}' / 'Standardized Meshes' / f'ast{subject + 1:03d}_au0.obj'
        if not truth_path.exists():
            continue
        target = sample(read_obj(truth_path), 12000, 1000 + subject)
        for label, folder in models.items():
            source_path = DATA / 'dense-benchmark' / folder / 'all' / 'subjects' / str(subject) / 'result.ply'
            if not source_path.exists():
                continue
            source = sample(read_ply(source_path), 12000, 2000 + subject)
            source, scale = normalize(source, target)
            aligned, _ = best_rigid_icp(source, target)
            output[label] = {'scale': float(scale), **chamfer(aligned, target)}
        if output:
            rows.append({'subject': subject, **output})
    result = {'dataset': 'AST-Face original dense OBJ surfaces', 'protocol': '12k-point samples; isotropic scale normalization; trimmed rigid ICP; symmetric point Chamfer; diagnostic only', 'subjects': len(rows), 'rows': rows}
    for label in models:
        values = [row[label]['chamfer_l1_mm'] for row in rows if label in row]
        if values:
            result[label] = {'subjects': len(values), 'mean_chamfer_l1_mm': float(np.mean(values)), 'median_chamfer_l1_mm': float(np.median(values)), 'p90_chamfer_l1_mm': float(np.quantile(values, .9)), 'mean_chamfer_l2_mm': float(np.mean([row[label]['chamfer_l2_mm'] for row in rows if label in row]))}
    out = DATA / 'dense-benchmark' / 'ast-surface-diagnostic.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('dataset', 'subjects', 'uvfacefusion', 'vggtface') if key in result}, indent=2))


if __name__ == '__main__':
    main()

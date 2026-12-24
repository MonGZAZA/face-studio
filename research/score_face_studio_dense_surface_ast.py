"""Matched diagnostic of Face Studio meshes against AST dense surfaces.

Uses the same scale normalization, trimmed rigid ICP and symmetric sampled
Chamfer implementation as score_dense_surface_ast.py. This is exploratory,
not a metric fixed-frame scan benchmark.
"""
from __future__ import annotations

import json
import re
import argparse
from pathlib import Path

import numpy as np
import trimesh

from score_dense_surface_ast import best_rigid_icp, chamfer, normalize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'


def canonical_faces() -> np.ndarray:
    text = (ROOT / 'src/data/canonicalFace.ts').read_text(encoding='utf-8')
    match = re.search(r'CANONICAL_TRIANGLES\s*=\s*new Uint16Array\(\[([^\]]+)\]\)', text)
    if not match:
        raise ValueError('Cannot parse Face Studio canonical topology')
    return np.fromstring(match.group(1), sep=',', dtype=np.int32).reshape(-1, 3)


def sample_surface(vertices: np.ndarray, faces: np.ndarray, count: int, seed: int) -> np.ndarray:
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(cross, axis=1) * 0.5
    if not np.isfinite(area).all() or area.sum() <= 0:
        raise ValueError('Invalid mesh surface areas')
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(faces), count, p=area / area.sum())
    uv = rng.random((count, 2))
    flip = uv.sum(axis=1) > 1
    uv[flip] = 1 - uv[flip]
    tri = triangles[selected]
    return tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])


def paired_ci(a: np.ndarray, b: np.ndarray, seed: int = 20261222) -> list[float]:
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(a), size=(10_000, len(a)))
    delta = (a - b)[draw].mean(axis=1)
    return [float(np.quantile(delta, .025)), float(np.quantile(delta, .975))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--samples', type=int, default=12_000)
    args = parser.parse_args()
    if args.repeats < 1 or args.samples < 1000:
        raise ValueError('Need at least one repeat and 1000 surface samples')
    prediction = json.loads((DATA / 'five-view-mesh-predictions.json').read_text())
    faces = canonical_faces()
    if len(faces) != 898:
        raise ValueError(f'Unexpected Face Studio triangle count: {len(faces)}')
    uv_dir = DATA / 'dense-benchmark/uvfacefusion/all/subjects'
    results = []
    for row in prediction['rows']:
        subject = int(row['subject'])
        target_path = DATA / 'ast-face/neutral/ASTFace_Public' / f'ast{subject + 1:03d}' / 'Standardized Meshes' / f'ast{subject + 1:03d}_au0.obj'
        if not target_path.exists():
            continue
        target_mesh = trimesh.load_mesh(target_path, process=False)
        if not isinstance(target_mesh, trimesh.Trimesh):
            raise ValueError(f'Unexpected target geometry for subject {subject}')
        uv_path = uv_dir / str(subject) / 'result.ply'
        source_meshes = {}
        for name, points in row.items():
            if name != 'subject':
                source_meshes[name] = (np.asarray(points, dtype=np.float64).reshape(468, 3), faces)
        if uv_path.exists():
            uv_mesh = trimesh.load_mesh(uv_path, process=False)
            if not isinstance(uv_mesh, trimesh.Trimesh):
                raise ValueError(f'Unexpected UVFaceFusion geometry for subject {subject}')
            source_meshes['UVFaceFusion'] = (np.asarray(uv_mesh.vertices), np.asarray(uv_mesh.faces))
        repeats: dict[str, list[dict[str, float]]] = {name: [] for name in source_meshes}
        for repeat in range(args.repeats):
            target = sample_surface(np.asarray(target_mesh.vertices), np.asarray(target_mesh.faces), args.samples,
                                    1000 + subject + repeat * 100_000)
            for offset, (name, (vertices, source_faces)) in enumerate(source_meshes.items()):
                source = sample_surface(vertices, source_faces, args.samples,
                                        2000 + subject + repeat * 100_000 + offset * 10_000)
                source, scale = normalize(source, target)
                aligned, _ = best_rigid_icp(source, target)
                repeats[name].append({'scale': float(scale), **chamfer(aligned, target)})
        record: dict[str, object] = {'subject': subject}
        for name, values in repeats.items():
            record[name] = {metric: float(np.mean([value[metric] for value in values])) for metric in values[0]}
        results.append(record)
    labels = ['currentFiveViewFusion', 'heldOutShapeCorrection', 'ratioCalibratedMeshCorrection', 'stackedRatioMeshCorrection', 'UVFaceFusion']
    summary = {'dataset': 'AST-Face standardized dense surfaces',
               'protocol': f'{args.samples} uniform triangle-area samples per surface, {args.repeats} independent sampling repeats averaged per subject; isotropic scale normalization; trimmed rigid ICP; symmetric sampled Chamfer; diagnostic only',
               'subjects': len(results), 'rows': results, 'methods': {}}
    arrays = {}
    for label in labels:
        values = np.asarray([r[label]['chamfer_l1_mm'] for r in results if label in r], dtype=np.float64)
        arrays[label] = values
        summary['methods'][label] = {'subjects': len(values), 'meanChamferL1Mm': float(values.mean()),
                                     'medianChamferL1Mm': float(np.median(values)),
                                     'p90ChamferL1Mm': float(np.quantile(values, .9)),
                                     'meanChamferL2Mm': float(np.mean([r[label]['chamfer_l2_mm'] for r in results if label in r]))}
    matched = [r for r in results if all(label in r for label in labels)]
    for candidate in ('currentFiveViewFusion', 'heldOutShapeCorrection', 'ratioCalibratedMeshCorrection', 'stackedRatioMeshCorrection'):
        a = np.asarray([r[candidate]['chamfer_l1_mm'] for r in matched])
        b = np.asarray([r['UVFaceFusion']['chamfer_l1_mm'] for r in matched])
        summary.setdefault('pairedComparisons', {})[f'{candidate}MinusUVFaceFusion'] = {
            'subjects': len(matched), 'meanDeltaMm': float(np.mean(a - b)), 'bootstrapCI95Mm': paired_ci(a, b)}
    output = DATA / 'dense-benchmark/face-studio-matched-surface-diagnostic.json'
    output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(output), 'subjects': len(results), 'methods': summary['methods'],
                      'pairedComparisons': summary.get('pairedComparisons', {})}, indent=2))


if __name__ == '__main__':
    main()

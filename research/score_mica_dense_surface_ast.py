"""Compare five-view-averaged MICA meshes with matched AST dense surfaces.

The method averages five independent neutral MICA predictions from the frozen
UVFaceFusion input images. Surface distances use the existing AST dense-surface
diagnostic protocol (scale normalization plus trimmed rigid ICP); ratio scores
are reported separately from the registered AST 468-point references.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from dense_ply_io import read_ply
from score_dense_benchmark import measure, reference_anchors
from score_dense_surface_ast import best_rigid_icp, chamfer, normalize
from score_face_studio_dense_surface_ast import canonical_faces, paired_ci, sample_surface

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'
SAMPLES = 12_000
REPEATS = 1


def summarize(values: list[dict[str, float]]) -> dict[str, float]:
    # Accept raw scorer rows and already summarized cached baseline rows.
    l1 = np.asarray([row.get('chamfer_l1_mm', row.get('meanChamferL1Mm')) for row in values])
    l2 = np.asarray([row.get('chamfer_l2_mm', row.get('meanChamferL2Mm')) for row in values])
    return {'meanChamferL1Mm': float(l1.mean()), 'medianChamferL1Mm': float(np.median(l1)),
            'p90ChamferL1Mm': float(np.quantile(l1, .9)), 'meanChamferL2Mm': float(l2.mean())}


def main() -> None:
    predictions = json.loads((DATA / 'five-view-mesh-predictions.json').read_text())['rows']
    ratio_baseline = {int(row['subject']): row for row in
                      json.loads((DATA / 'ast-face-five-photo-ratio-baseline.json').read_text())['rows']}
    mica_manifest = json.loads((DATA / 'mica-ast' / 'input-manifest.json').read_text())
    manifest_rows = {int(row['subject']): row for row in mica_manifest['rows']}
    mica_dir = DATA / 'dense-benchmark' / 'mica-ast-meshes'
    uv_dir = DATA / 'dense-benchmark' / 'uvfacefusion' / 'all' / 'subjects'
    mica_predictions = DATA / 'mica-ast'
    uv_template, uv_faces = read_ply(DATA / 'UVFaceFusion' / 'assets' / 'canonical_mesh_flame.ply')
    uv_uvs = np.load(DATA / 'UVFaceFusion' / 'assets' / 'canonical_mesh_flame_uvs.npy', allow_pickle=False)
    anchors = reference_anchors(uv_template, uv_faces, uv_uvs)
    fs_faces = canonical_faces()
    if len(fs_faces) != 898:
        raise ValueError('Unexpected Face Studio topology')

    records = []
    for row in predictions:
        subject = int(row['subject'])
        mica_path = mica_dir / f'subject-{subject:03d}.ply'
        uv_path = uv_dir / str(subject) / 'result.ply'
        target_path = DATA / 'ast-face' / 'neutral' / 'ASTFace_Public' / f'ast{subject + 1:03d}' / 'Standardized Meshes' / f'ast{subject + 1:03d}_au0.obj'
        mica_json_path = mica_predictions / f'mica-predictions-{subject}.json'
        required = (mica_path, uv_path, target_path, mica_json_path)
        if not all(path.exists() for path in required):
            continue
        mj = json.loads(mica_json_path.read_text())
        expected = [item['sha256'] for item in manifest_rows[subject]['photos']]
        if mj['photo_sha256'] != expected:
            raise ValueError(f'AST subject {subject}: MICA photo hashes differ from the frozen manifest')

        target_mesh = trimesh.load_mesh(target_path, process=False)
        mica_vertices, mica_faces = read_ply(mica_path)
        uv_vertices, uv_triangles = read_ply(uv_path)
        if len(mica_vertices) != 5023 or len(mica_faces) != 9976:
            raise ValueError(f'AST subject {subject}: unexpected MICA mesh topology')
        sources = {
            'MICA_five_view_mean': (mica_vertices, mica_faces),
            'FaceStudio_five_view': (np.asarray(row['currentFiveViewFusion'], dtype=np.float64).reshape(468, 3), fs_faces),
            'UVFaceFusion': (uv_vertices, uv_triangles),
            'ratioCalibratedMeshCorrection': (np.asarray(row['ratioCalibratedMeshCorrection'], dtype=np.float64).reshape(468, 3), fs_faces),
        }
        per_method: dict[str, list[dict[str, float]]] = {name: [] for name in sources}
        for repeat in range(REPEATS):
            target = sample_surface(np.asarray(target_mesh.vertices), np.asarray(target_mesh.faces), SAMPLES,
                                    1000 + subject + repeat * 100_000)
            for offset, (name, (vertices, faces)) in enumerate(sources.items()):
                source = sample_surface(vertices, faces, SAMPLES,
                                        2000 + subject + repeat * 100_000 + offset * 10_000)
                source, scale = normalize(source, target)
                aligned, _ = best_rigid_icp(source, target)
                per_method[name].append({'scale': float(scale), **chamfer(aligned, target)})
        metrics = {name: summarize(values) for name, values in per_method.items()}

        reference_ratio = float(ratio_baseline[subject]['reference']['ratio'])
        mica_points = np.asarray(mj['landmarks_mm'], dtype=np.float64)
        mica_ratio = float(np.linalg.norm(mica_points[0] - mica_points[1]) /
                           np.linalg.norm(mica_points[2] - mica_points[3]))
        uv_ratio = float(measure(uv_vertices, anchors)[0])
        records.append({'subject': subject, 'photoSha256': mj['photo_sha256'], 'metrics': metrics,
                        'ratio': {'reference': reference_ratio, 'MICA': mica_ratio, 'UVFaceFusion': uv_ratio,
                                  'MICAAbsoluteRelativeErrorPercent': 100 * abs(mica_ratio / reference_ratio - 1),
                                  'UVFaceFusionAbsoluteRelativeErrorPercent': 100 * abs(uv_ratio / reference_ratio - 1)}})

    if len(records) < 90:
        raise ValueError(f'Expected at least 90 matched subjects, found {len(records)}')
    method_names = tuple(records[0]['metrics'])
    methods = {name: summarize([record['metrics'][name] for record in records]) for name in method_names}
    paired = {}
    comparison_names = ('UVFaceFusion', 'FaceStudio_five_view', 'ratioCalibratedMeshCorrection')
    for baseline in comparison_names:
        a = np.asarray([r['metrics']['MICA_five_view_mean']['meanChamferL1Mm'] for r in records])
        b = np.asarray([r['metrics'][baseline]['meanChamferL1Mm'] for r in records])
        paired[f'MICAminus{baseline}'] = {'meanDeltaMm': float(np.mean(a - b)), 'bootstrapCI95Mm': paired_ci(a, b)}
    mica_ape = np.asarray([r['ratio']['MICAAbsoluteRelativeErrorPercent'] for r in records])
    uv_ape = np.asarray([r['ratio']['UVFaceFusionAbsoluteRelativeErrorPercent'] for r in records])
    ratio_diff = mica_ape - uv_ape
    rng = np.random.default_rng(20261223)
    draws = rng.integers(len(records), size=(10_000, len(records)))
    result = {
        'dataset': 'AST-Face standardized dense surfaces and registered 468-point ratio references',
        'method': 'Released MICA neutral single-view predictions, vertex-averaged over the exact five UVFaceFusion input images',
        'subjects': len(records), 'inputHashesChecked': True,
        'surfaceProtocol': f'{SAMPLES} uniform triangle-area samples per mesh, {REPEATS} sample repeats averaged per subject; isotropic scale normalization; trimmed rigid ICP; symmetric sampled Chamfer. Diagnostic metric; scale and rigid pose are optimized per method.',
        'ratioProtocol': 'Four MICA anatomical anchors transferred through the released MICA/UV atlas; same registered AST 468-point reference ratios and subjects as UVFaceFusion.',
        'limitations': ['AST-Face images are controlled renders, not ordinary phone photos.',
                        'MICA is a monocular predictor whose five outputs are averaged; this is not native multiview inference.',
                        'Surface ICP normalizes away scale and allows per-mesh rigid fit; ratio results are reported separately.',
                        'The 468-point target is registered geometry, not an independent dense physical scan.',
                        'Surface scores use one 12,000-point repeat per subject and method; equal repeat count removes the prior sampling-budget mismatch, but additional repeats would further reduce sampling uncertainty.'],
        'surfaceSummary': methods, 'pairedSurface': paired,
        'ratioSummary': {'MICA_MAPEPercent': float(mica_ape.mean()), 'UVFaceFusion_MAPEPercent': float(uv_ape.mean()),
                         'pairedMICAminusUVFaceFusionMAPEPoints': float(ratio_diff.mean()),
                         'bootstrapCI95Points': [float(x) for x in np.quantile(ratio_diff[draws].mean(axis=1), [.025, .975])]},
        'rows': records,
    }
    output = DATA / 'dense-benchmark' / 'mica-dense-surface-ast.json'
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(output), 'subjects': len(records), 'surfaceSummary': methods,
                      'pairedSurface': paired, 'ratioSummary': result['ratioSummary']}, indent=2))


if __name__ == '__main__':
    main()

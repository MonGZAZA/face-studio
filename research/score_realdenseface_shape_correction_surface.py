"""Score a RealDenseFace-trained 468-point correction on fixed-anchor validation surfaces."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from dense_ply_io import read_ply
from score_dense_benchmark import reference_anchors, vgg_reference

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'
PREDICTIONS = DATA / 'realdenseface-shape-correction-predictions.json'
REGISTRATIONS = DATA / 'RealDenseFace-Ava256' / 'registrations'
FLAME_ASSETS = DATA / 'dense-weights' / 'realdenseface-flame-assets.npz'
SAMPLE_COUNT = 20_000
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


def sample_surface(vertices: np.ndarray, faces: np.ndarray, seed: int) -> np.ndarray:
    triangles = vertices[faces]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(faces), SAMPLE_COUNT, p=area / area.sum())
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
            'p90_mm': float(np.quantile(distances, .9)),
            'predictionToScanMeanMm': float(forward.mean()),
            'scanToPredictionMeanMm': float(backward.mean())}


def bootstrap(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, (50_000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(samples, [.025, .975])]


def ratio(points: np.ndarray) -> float:
    return float(np.linalg.norm(points[ANCHOR_IDS[0]] - points[ANCHOR_IDS[1]]) /
                 np.linalg.norm(points[ANCHOR_IDS[2]] - points[ANCHOR_IDS[3]]))


def ratio_from_anchors(points: np.ndarray) -> float:
    return float(np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3]))


def main() -> None:
    predictions_path = Path(sys.argv[1]) if len(sys.argv) > 1 else PREDICTIONS
    model = json.loads(predictions_path.read_text(encoding='utf-8'))
    flame_assets = np.load(FLAME_ASSETS, allow_pickle=False)
    faces = flame_assets['faces'].astype(np.int64)
    face_region_faces = flame_assets['key_region_faces'].astype(np.int64)
    pred_faces = np.asarray(model['rows'][0].get('triangles', []), dtype=np.int64)
    if pred_faces.size == 0:
        # Face Studio topology is saved once in the companion input artifact.
        source = json.loads((DATA / 'realdenseface-prior-surface-predictions.json').read_text(encoding='utf-8'))
        pred_faces = np.asarray(source['triangles'], dtype=np.int64).reshape(-1, 3)
    uv_template, uv_faces = read_ply(DATA / 'UVFaceFusion' / 'assets' / 'canonical_mesh_flame.ply')
    uv = np.load(DATA / 'UVFaceFusion' / 'assets' / 'canonical_mesh_flame_uvs.npy', allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv)
    _, _, vgg_anchors = vgg_reference(DATA, uv_anchors)
    references = json.loads((DATA / 'realdenseface-av256-validation' / 'reference-ratios.json').read_text(encoding='utf-8'))['subjects']
    rows = []
    for item in model['rows']:
        registration = np.load(REGISTRATIONS / f"{item['sourceSubject']}.npz", allow_pickle=False)
        frame = np.flatnonzero(registration['frame_ids'].astype(str) == str(item['sourceFrame']))
        if len(frame) != 1:
            raise ValueError(f"Missing/non-unique reference frame for subject {item['subject']}")
        target_vertices = registration['vertices_world'][int(frame[0])].astype(np.float64)
        target_anchors = np.asarray(item['referencePointsWorld'], dtype=np.float64)
        target_surface = sample_surface(target_vertices, faces, 20261250 + int(item['subject']))
        target_face_region_surface = sample_surface(target_vertices, face_region_faces,
                                                    20261251 + int(item['subject']))
        methods = {}
        prediction_fields = [('raw', 'positionsCm'), ('correction', 'blendedPositionsCm')]
        if 'coordinateCorrectedPositionsCm' in item:
            prediction_fields.append(('coordinateCorrection', 'coordinateCorrectedPositionsCm'))
        if 'geometrySelectedPositionsCm' in item:
            prediction_fields.append(('nasalWeightGeometrySelected', 'geometrySelectedPositionsCm'))
        if 'nasalWeightPositionsCm' in item:
            prediction_fields.append(('nasalWeightSelected', 'nasalWeightPositionsCm'))
        if 'noseSelectedPositionsCm' in item:
            prediction_fields.append(('smoothNoseSelected', 'noseSelectedPositionsCm'))
        if 'jointSelectedPositionsCm' in item:
            prediction_fields.append(('smoothJointSelected', 'jointSelectedPositionsCm'))
        if 'ratioSelectedPositionsCm' in item:
            prediction_fields.append(('nasalRatioSelected', 'ratioSelectedPositionsCm'))
        if 'anchorCorrectedPositionsCm' in item:
            prediction_fields.append(('anchorCorrected', 'anchorCorrectedPositionsCm'))
        if 'anchorFixedPositionsCm' in item:
            prediction_fields.append(('anchorFixed', 'anchorFixedPositionsCm'))
        if 'anchorGeometryPositionsCm' in item:
            prediction_fields.append(('anchorGeometry', 'anchorGeometryPositionsCm'))
        for label, key in prediction_fields:
            positions = np.asarray(item[key], dtype=np.float64).reshape(-1, 3) * 10
            rotation, scale, translation = similarity_transform(positions[ANCHOR_IDS], target_anchors)
            aligned = scale * positions @ rotation + translation
            predicted_surface = sample_surface(aligned, pred_faces, 20261260 + int(item['subject']))
            methods[label] = {'surface': surface_metrics(predicted_surface, target_surface),
                              'faceRegionSurface': surface_metrics(predicted_surface, target_face_region_surface),
                              'ratio': ratio(positions)}
        reference = references[str(item['subject'])]
        for label, folder, anchor_spec in [
            ('UVFaceFusion', 'uvfacefusion', uv_anchors),
            ('VGGTFace', 'vggtface', vgg_anchors),
        ]:
            mesh_path = DATA / 'dense-benchmark' / folder / 'realdenseface-av256-validation-all' / 'subjects' / str(item['subject']) / 'result.ply'
            vertices, method_faces = read_ply(mesh_path)
            method_anchors = np.stack([np.asarray(anchor['weights']) @ vertices[np.asarray(anchor['face'], dtype=np.int64)]
                                       for anchor in anchor_spec])
            rotation, scale, translation = similarity_transform(method_anchors, target_anchors)
            aligned = scale * vertices @ rotation + translation
            predicted_surface = sample_surface(aligned, method_faces.astype(np.int64), 20261260 + int(item['subject']))
            methods[label] = {'surface': surface_metrics(predicted_surface, target_surface),
                              'faceRegionSurface': surface_metrics(predicted_surface, target_face_region_surface),
                              'ratio': ratio_from_anchors(method_anchors)}
        mapped_ratio = float(item.get('meshMeasurements', {}).get('registeredTargetMappedToFaceStudioTopology', {}).get('noseWidthOverInnerCanthal', np.nan))
        rows.append({'subject': item['subject'], 'referenceRatio': item['referenceRatio'],
                     'mappedTargetRatio': mapped_ratio, **methods,
                     'surfaceDeltaMm': methods['correction']['surface']['mean_mm'] - methods['raw']['surface']['mean_mm'],
                     'ratioDeltaApePp': (abs(methods['correction']['ratio'] / item['referenceRatio'] - 1) -
                                         abs(methods['raw']['ratio'] / item['referenceRatio'] - 1)) * 100})
    surface_delta = np.asarray([row['surfaceDeltaMm'] for row in rows])
    ratio_delta = np.asarray([row['ratioDeltaApePp'] for row in rows])
    paired = {}
    baselines = ['raw', 'UVFaceFusion', 'VGGTFace']
    if any('coordinateCorrection' in row for row in rows):
        baselines.append('coordinateCorrection')
    for method in ('nasalWeightGeometrySelected', 'nasalWeightSelected'):
        if any(method in row for row in rows):
            baselines.append(method)
    for method in ('smoothNoseSelected', 'smoothJointSelected'):
        if any(method in row for row in rows):
            baselines.append(method)
    if any('nasalRatioSelected' in row for row in rows):
        baselines.append('nasalRatioSelected')
    if any('anchorCorrected' in row for row in rows):
        baselines.append('anchorCorrected')
    for method in ('anchorFixed', 'anchorGeometry'):
        if any(method in row for row in rows):
            baselines.append(method)
    for baseline in baselines:
        surface_change = np.asarray([row['correction']['surface']['mean_mm'] - row[baseline]['surface']['mean_mm'] for row in rows])
        ratio_change = np.asarray([
            (abs(row['correction']['ratio'] / row['referenceRatio'] - 1) -
             abs(row[baseline]['ratio'] / row['referenceRatio'] - 1)) * 100 for row in rows])
        paired[baseline] = {
            'correctionMinusBaselineSurfaceMeanMm': float(surface_change.mean()),
            'surfaceDeltaBootstrap95Mm': bootstrap(surface_change, 20261270 + len(paired)),
            'correctionMinusBaselineFaceRegionSurfaceMeanMm': float(np.mean([
                row['correction']['faceRegionSurface']['mean_mm'] -
                row[baseline]['faceRegionSurface']['mean_mm'] for row in rows])),
            'faceRegionSurfaceDeltaBootstrap95Mm': bootstrap(np.asarray([
                row['correction']['faceRegionSurface']['mean_mm'] -
                row[baseline]['faceRegionSurface']['mean_mm'] for row in rows]),
                20261370 + len(paired)),
            'correctionMinusBaselineRatioMapePp': float(ratio_change.mean()),
            'ratioDeltaBootstrap95Pp': bootstrap(ratio_change, 20261280 + len(paired)),
        }
    out = {
        'dataset': model['dataset'], 'trainingSubjects': model['trainingSubjects'],
        'selection': model.get('selected', model.get('ratioSelected')),
        'protocol': 'The model is trained on 232 official train subjects only. Validation comparison uses per-subject similarity alignment from four scan-derived alar/inner-eye points and symmetric Chamfer between 20k area-weighted samples of predicted Face Studio mesh and registered FLAME validation surface. No free ICP. The reference is a registered model fit to real capture data, not a raw scanner point cloud.',
        'validationSubjects': len(rows), 'rows': rows,
        'referenceMappingAudit': {
            'mappedTargetVsScanReferenceRatioMapePercent': float(np.nanmean([
                abs(r['mappedTargetRatio'] / r['referenceRatio'] - 1) * 100 for r in rows])),
            'meanMappedTargetRatio': float(np.nanmean([r['mappedTargetRatio'] for r in rows])),
            'meanScanReferenceRatio': float(np.mean([r['referenceRatio'] for r in rows])),
            'methodMapeVsMappedTarget': {method: float(np.nanmean([
                abs(r[method]['ratio'] / r['mappedTargetRatio'] - 1) * 100 for r in rows]))
                for method in methods.keys() if all(np.isfinite(r['mappedTargetRatio']) for r in rows)}
        },
        'methods': {method: {'meanSurfaceErrorMm': float(np.mean([r[method]['surface']['mean_mm'] for r in rows])),
                             'medianSurfaceErrorMm': float(np.median([r[method]['surface']['mean_mm'] for r in rows])),
                             'ratioMapePercent': float(np.mean([abs(r[method]['ratio'] / r['referenceRatio'] - 1) * 100 for r in rows]))}
                    for method in ('raw', 'correction', 'UVFaceFusion', 'VGGTFace',
                                   *(('coordinateCorrection',) if 'coordinateCorrection' in rows[0] else ()),
                                   *(('nasalWeightGeometrySelected', 'nasalWeightSelected') if 'nasalWeightSelected' in rows[0] else ()),
                                   *(('smoothNoseSelected', 'smoothJointSelected') if 'smoothJointSelected' in rows[0] else ()),
                                   *(('nasalRatioSelected',) if 'nasalRatioSelected' in rows[0] else ()),
                                   *(('anchorCorrected', 'anchorFixed', 'anchorGeometry') if 'anchorCorrected' in rows[0] and 'anchorFixed' in rows[0] else ()))},
        'pairedCorrectionComparisons': paired,
        'nasalMeasurementsMappedTopology': {
            method: {metric: {'maeMm': float(np.mean([abs(r['meshMeasurements'][method][metric] -
                                                                  r['meshMeasurements']['registeredTargetMappedToFaceStudioTopology'][metric]) * 10
                                                          for r in model['rows']]))}
                     for metric in ('alarWidthCm', 'noseLengthCm', 'nasalHeightCm', 'noseDepthCm')}
            for method in ('raw', 'visibilitySmoothBaseline',
                           *(('geometrySelected', 'nasalWeight') if 'geometrySelected' in model['rows'][0]['meshMeasurements'] else ()),
                           *(('ratioSelected',) if 'ratioSelected' in model['rows'][0]['meshMeasurements'] else ()),
                           *(('jointSelected',) if 'jointSelected' in model['rows'][0]['meshMeasurements'] else ()))
        } if 'meshMeasurements' in model['rows'][0] and 'registeredTargetMappedToFaceStudioTopology' in model['rows'][0]['meshMeasurements'] else {},
        'nasalMeasurementsDirectScanAnchors': {
            method: {metric: {'maeMm': float(np.mean([abs(r['meshMeasurements'][method][metric] -
                                                                  r['meshMeasurements']['registeredTargetWithDirectScanAnchors'][metric]) * 10
                                                          for r in model['rows']]))}
                     for metric in ('alarWidthCm', 'noseLengthCm', 'nasalHeightCm', 'noseDepthCm')}
            for method in ('raw', 'visibilitySmoothBaseline', 'anchorCorrected',
                           *(('anchorFixed', 'anchorGeometry') if 'anchorFixed' in model['rows'][0]['meshMeasurements'] else ()))
        } if 'registeredTargetWithDirectScanAnchors' in model['rows'][0].get('meshMeasurements', {}) else {},
        'rawMeanSurfaceErrorMm': float(np.mean([r['raw']['surface']['mean_mm'] for r in rows])),
        'correctedMeanSurfaceErrorMm': float(np.mean([r['correction']['surface']['mean_mm'] for r in rows])),
        'rawMeanFaceRegionSurfaceErrorMm': float(np.mean([r['raw']['faceRegionSurface']['mean_mm'] for r in rows])),
        'correctedMeanFaceRegionSurfaceErrorMm': float(np.mean([r['correction']['faceRegionSurface']['mean_mm'] for r in rows])),
        'correctionMinusRawSurfaceDeltaMm': float(surface_delta.mean()),
        'surfaceDeltaBootstrap95Mm': bootstrap(surface_delta, 20261261),
        'rawRatioMapePercent': float(np.mean([abs(r['raw']['ratio'] / r['referenceRatio'] - 1) * 100 for r in rows])),
        'correctedRatioMapePercent': float(np.mean([abs(r['correction']['ratio'] / r['referenceRatio'] - 1) * 100 for r in rows])),
        'ratioDeltaBootstrap95Pp': bootstrap(ratio_delta, 20261262),
    }
    output = (Path(sys.argv[2]) if len(sys.argv) > 2 else
              DATA / 'realdenseface-shape-correction-surface-score.json')
    output.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: out[key] for key in ('validationSubjects','rawMeanSurfaceErrorMm','correctedMeanSurfaceErrorMm',
          'correctionMinusRawSurfaceDeltaMm','surfaceDeltaBootstrap95Mm','rawRatioMapePercent',
          'correctedRatioMapePercent','ratioDeltaBootstrap95Pp','methods','pairedCorrectionComparisons')}, indent=2))


if __name__ == '__main__':
    main()

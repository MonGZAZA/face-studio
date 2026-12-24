"""Matched pilot geometry check on 3DWF's synchronized RGB and 2K RGB-D clouds.

This is a low-resolution sensor-cloud pilot, not a physical-scan benchmark or a
nose-ratio result. Each model is similarity-aligned by the same three points
(both eye centers and one mouth corner); the other mouth corner and labeled
nose tip remain held out for their point errors.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research'))
from dense_ply_io import read_ply  # noqa: E402
from score_3dmdlab_face_studio_surface import apply_landmarks, template_point_correspondences  # noqa: E402
from score_dense_benchmark import reference_anchors, vgg_reference  # noqa: E402

DATA = ROOT / 'research-data'
PILOT = [1, 2, 3, 4, 5]
FS_FILE = DATA / '3dwf-dense-pilot-meshes.json'
UV_RUN = DATA / 'dense-benchmark/uvfacefusion/3dwf-dense-capture-pilot-1-2-3-4-5/subjects'
VGG_RUN = DATA / 'dense-benchmark/vggtface/3dwf-dense-capture-pilot-1-2-3-4-5/subjects'
ARCHIVE = DATA / '3dwf-2k.zip'


def parse_cloud(archive: zipfile.ZipFile, subject: int) -> np.ndarray:
    name = f'3DWFMarkersDataset-2K/Marker1/{subject}.pcd'
    body = archive.read(name).decode('ascii').split('DATA ascii', 1)[1]
    points = np.asarray([[float(value) for value in line.split()[:3]]
                         for line in body.splitlines() if len(line.split()) >= 3], dtype=np.float64)
    if len(points) < 500 or not np.isfinite(points).all():
        raise ValueError(f'Invalid 3DWF cloud {subject}: {len(points)} points')
    return points


def parse_landmarks(archive: zipfile.ZipFile, subject: int) -> np.ndarray:
    name = f'3DWFMarkersDataset-2K/Marker1/{subject}-3DLandmarks.txt'
    return np.asarray([float(value) for value in archive.read(name).decode('ascii').replace(',', ' ').split()],
                      dtype=np.float64).reshape(5, 3)


def similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    a, b = source.mean(axis=0), target.mean(axis=0)
    x, y = source - a, target - b
    u, s, vh = np.linalg.svd(x.T @ y)
    fix = np.eye(3)
    fix[-1, -1] = np.sign(np.linalg.det(u @ vh))
    rotation = u @ fix @ vh
    scale = float(np.sum(s * np.diag(fix)) / np.sum(x * x))
    translation = b - scale * a @ rotation
    return scale, rotation, translation


def transform(points: np.ndarray, sim: tuple[float, np.ndarray, np.ndarray]) -> np.ndarray:
    scale, rotation, translation = sim
    return scale * points @ rotation + translation


def error_stats(values: np.ndarray, eye_distance: float) -> dict[str, float]:
    normalized = values / eye_distance * 100
    return {'meanPercentIod': float(np.mean(normalized)), 'medianPercentIod': float(np.median(normalized)),
            'p90PercentIod': float(np.quantile(normalized, .9))}


def paired_bootstrap(rows: list[dict], metric: str, left: str, right: str,
                     replicates: int = 20000, seed: int = 20261222) -> dict[str, float]:
    """Descriptive paired-subject bootstrap; the subject is the sampling unit."""
    values = np.asarray([row['methods'][left][metric] - row['methods'][right][metric]
                         for row in rows], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, (0.025, 0.975))
    return {'meanDifferenceLeftMinusRight': float(values.mean()),
            'ci95Low': float(low), 'ci95High': float(high), 'subjectsLeftLower': int(np.sum(values < 0)),
            'subjectsEqual': int(np.sum(values == 0)), 'subjectsRightLower': int(np.sum(values > 0)),
            'subjects': len(values), 'bootstrapReplicates': replicates}


def main() -> None:
    fs_rows = json.loads(FS_FILE.read_text())['rows']
    fs_by_id = {row['subject']: row for row in fs_rows}
    fs_template = np.asarray(json.loads(FS_FILE.read_text())['canonicalTemplatePositionsCm']).reshape(-1, 3)
    stable_fs_ids = (33, 133, 362, 263, 61, 291, 1)
    # The same four ratio anchors are used only to transfer canonical semantic
    # points between the templates. Scoring alignment itself uses eye/mouth.
    fs_ratio_anchors = fs_template[np.asarray((129, 358, 133, 362))]
    uv_template, uv_faces = read_ply(DATA / 'UVFaceFusion/assets/canonical_mesh_flame.ply')
    uv_uv = np.load(DATA / 'UVFaceFusion/assets/canonical_mesh_flame_uvs.npy', allow_pickle=False)
    uv_ratio_anchors = reference_anchors(uv_template, uv_faces, uv_uv)
    _, uv_ratio_points = __import__('score_dense_benchmark').measure(uv_template, uv_ratio_anchors)
    vgg_template, vgg_faces, vgg_ratio_anchors = vgg_reference(DATA, uv_ratio_anchors)
    _, vgg_ratio_points = __import__('score_dense_benchmark').measure(vgg_template, vgg_ratio_anchors)
    uv_map = template_point_correspondences(fs_template, uv_template, uv_faces, fs_ratio_anchors,
                                            uv_ratio_points, stable_fs_ids)[0:2]
    vgg_map = template_point_correspondences(fs_template, vgg_template, vgg_faces, fs_ratio_anchors,
                                             vgg_ratio_points, stable_fs_ids)[0:2]

    results = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for subject in PILOT:
            cloud = parse_cloud(archive, subject)
            marks = parse_landmarks(archive, subject)
            iod = float(np.linalg.norm(marks[0] - marks[1]))
            fs_row = fs_by_id[subject]
            fs_pred = np.asarray(fs_row['positionsCm'], dtype=np.float64).reshape(-1, 3)
            fs_faces = np.asarray(fs_row['triangles'], dtype=np.int64).reshape(-1, 3)
            uv_pred, uv_faces_actual = read_ply(UV_RUN / str(subject) / 'result.ply')
            vgg_pred, vgg_faces_actual = read_ply(VGG_RUN / str(subject) / 'result.ply')
            if not np.array_equal(uv_faces, uv_faces_actual):
                raise ValueError(f'UVFaceFusion topology differs for {subject}')
            if not np.array_equal(vgg_faces, vgg_faces_actual):
                raise ValueError(f'VGGTFace topology differs for {subject}')
            uv_points = apply_landmarks(uv_pred, uv_faces, *uv_map)
            vgg_points = apply_landmarks(vgg_pred, vgg_faces, *vgg_map)
            fs_points = np.stack([fs_pred[i] for i in stable_fs_ids])
            def stable(points: np.ndarray) -> np.ndarray:
                return np.stack([points[0:2].mean(axis=0), points[2:4].mean(axis=0), points[4], points[5], points[6]])
            model_stable = {'Face Studio': stable(fs_points), 'UVFaceFusion': stable(uv_points), 'VGGTFace': stable(vgg_points)}
            anchor_ids = np.asarray((0, 1, 2))  # left/right eye centers and left mouth corner
            target_anchors = marks[np.asarray((0, 1, 3))]
            methods = {}
            for name, mesh_vertices, mesh_faces in (
                ('Face Studio', fs_pred, fs_faces), ('UVFaceFusion', uv_pred, uv_faces), ('VGGTFace', vgg_pred, vgg_faces)):
                anchors = model_stable[name][anchor_ids]
                sim = similarity(anchors, target_anchors)
                aligned = transform(mesh_vertices, sim)
                mesh = trimesh.Trimesh(vertices=aligned, faces=mesh_faces, process=False)
                sample, _ = trimesh.sample.sample_surface(mesh, 12000, seed=20261222 + subject)
                # True scan/cloud-to-triangle distances in one direction; reverse
                # distances compare uniform mesh samples to the measured cloud.
                scan_to_mesh = trimesh.proximity.closest_point_naive(mesh, cloud)[1]
                mesh_to_scan = cKDTree(cloud).query(sample, k=1)[0]
                stable_points = transform(model_stable[name], sim)
                methods[name] = {'scaleTo3dwfLandmarks': sim[0],
                    'scanToMesh': error_stats(scan_to_mesh, iod), 'meshToScan': error_stats(mesh_to_scan, iod),
                    'symmetricMeanPercentIod': float((scan_to_mesh.mean() + mesh_to_scan.mean()) / (2 * iod) * 100),
                    'heldOutMouthCornerErrorPercentIod': float(np.linalg.norm(stable_points[3] - marks[4]) / iod * 100),
                    'heldOutNoseTipErrorPercentIod': float(np.linalg.norm(stable_points[4] - marks[2]) / iod * 100)}
            results.append({'subject': subject, 'cloudPoints': len(cloud), 'alignment': 'similarity fit to two eye centers and first mouth corner; scan nose tip and opposite mouth corner held out', 'methods': methods})
    report = {'dataset': '3DWF Marker1 synchronized RGB with same-capture 2K RGB-D point cloud',
        'n': len(results), 'protocol': 'matched first five subjects; raw cameras 1-3; exact same input images for all models; similarity alignment to eye centers plus one mouth corner; 12k uniform mesh surface samples; no ICP; sensor cloud is low density and not Faro high-definition scan; distances normalized by 3DWF eye-center distance because PCD metric scale is not independently calibrated here; exploratory coarse geometry only',
        'results': results,
        'mean': {name: {'symmetricMeanPercentIod': float(np.mean([row['methods'][name]['symmetricMeanPercentIod'] for row in results])),
                        'heldOutMouthCornerErrorPercentIod': float(np.mean([row['methods'][name]['heldOutMouthCornerErrorPercentIod'] for row in results])),
                        'heldOutNoseTipErrorPercentIod': float(np.mean([row['methods'][name]['heldOutNoseTipErrorPercentIod'] for row in results]))}
                 for name in ('Face Studio', 'UVFaceFusion', 'VGGTFace')},
        'pairedSubjectBootstrapAgainstFaceStudio': {
            name: {metric: paired_bootstrap(results, metric, name, 'Face Studio')
                   for metric in ('symmetricMeanPercentIod', 'heldOutMouthCornerErrorPercentIod',
                                  'heldOutNoseTipErrorPercentIod')}
            for name in ('UVFaceFusion', 'VGGTFace')
        }}
    out = DATA / '3dwf-dense-pilot-results.json'
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'n': report['n'], 'mean': report['mean'], 'output': str(out)}, indent=2))


if __name__ == '__main__':
    main()

"""Single-subject Faro scan pilot for the 3DWF matched three-view benchmark.

Subject ID 1 is established by the official archive member name and bytewise
identity check against the locally staged scan. The face crop is manually
fixed for this scan and the RGB-D-to-Faro similarity registration is estimated
once from the paired 2K cloud. Results are a protocol pilot (n=1), not a model
ranking or a publishable generalization claim.
"""
from __future__ import annotations

import itertools
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pye57
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research'))
from dense_ply_io import read_ply  # noqa: E402
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks, similarity, transform  # noqa: E402
from score_3dmdlab_face_studio_surface import apply_landmarks, template_point_correspondences  # noqa: E402
from score_dense_benchmark import reference_anchors, vgg_reference  # noqa: E402

DATA = ROOT / 'research-data'


def closest_mesh_distances_chunked(mesh, points, chunk_size=32):
    """Exact point-to-triangle distances using certified center-tree candidates.

    Each triangle lies inside a sphere centered at its centroid. After testing
    the k nearest centers, the result is exact once the next center's distance
    minus the largest triangle radius exceeds the best point-to-triangle
    distance. This avoids trimesh's all-points-by-all-faces temporary arrays.
    """
    triangles = mesh.triangles.view(np.ndarray)
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centers[:, None, :], axis=2).max(axis=1)
    max_radius = float(radii.max())
    tree = cKDTree(centers)
    points = np.asarray(points, dtype=np.float64)
    distances = np.empty(len(points), dtype=np.float64)
    face_count = len(triangles)
    for start in range(0, len(points), chunk_size):
        batch = points[start:start + chunk_size]
        k = min(8, face_count)
        while True:
            center_dist, ids = tree.query(batch, k=min(k + 1, face_count))
            if center_dist.ndim == 1:
                center_dist = center_dist[:, None]
                ids = ids[:, None]
            tested = ids[:, :k]
            query_triangles = triangles[tested.reshape(-1)]
            query_points = np.repeat(batch, k, axis=0)
            closest = trimesh.triangles.closest_point(query_triangles, query_points)
            candidate_dist = np.linalg.norm(closest - query_points, axis=1).reshape(-1, k)
            best = candidate_dist.min(axis=1)
            if k == face_count or np.all(center_dist[:, k] - max_radius > best):
                distances[start:start + len(batch)] = best
                break
            k = min(k * 2, face_count)
    return distances
SUBJECT = 1
FS_FILE = DATA / '3dwf-dense-pilot-meshes.json'
UV_RUN = DATA / 'dense-benchmark/uvfacefusion/3dwf-dense-capture-pilot-1-2-3-4-5/subjects'
VGG_RUN = DATA / 'dense-benchmark/vggtface/3dwf-dense-capture-pilot-1-2-3-4-5/subjects'
E57_FILE = DATA / '3dwf-scan1.e57'
ARCHIVE = DATA / '3dwf-scans-hd.zip'
COARSE = DATA / '3dwf-2k.zip'
OUTPUT = DATA / '3dwf-faro-scan1-pilot.json'
CORRECTION = DATA / '3dwf-faro-scan1-mixed-correction.json'
PIXEL_UV = DATA / '3dwf-pixel3dmm-uv-consensus-predictions.json'
OOF_INPUT_MESH = DATA / '3dwf-subject1-oof-input-mesh-correction.json'


def fit_similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    a, b = source.mean(axis=0), target.mean(axis=0)
    x, y = source - a, target - b
    u, singular, vh = np.linalg.svd(x.T @ y)
    fix = np.eye(3)
    fix[-1, -1] = np.linalg.det(u @ vh)
    rotation = u @ fix @ vh
    scale = float(np.sum(singular * np.diag(fix)) / np.sum(x * x))
    return scale, rotation, b - scale * a @ rotation


def fit_rigid(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vh = np.linalg.svd((source - a).T @ (target - b))
    fix = np.eye(3)
    fix[-1, -1] = np.linalg.det(u @ vh)
    rotation = u @ fix @ vh
    return rotation, b - a @ rotation


def scan_crop(full: np.ndarray) -> np.ndarray:
    # Fixed bounds selected once from scan 1's colorized cloud, retained for
    # this protocol pilot only. A cohort scorer must freeze a reproducible mask.
    crop = full[(full[:, 0] > -.25) & (full[:, 0] < .05) &
                (full[:, 1] > .78) & (full[:, 1] < 1.02) &
                (full[:, 2] > -.05) & (full[:, 2] < .25)]
    if len(crop) < 5000:
        raise ValueError(f'Unexpectedly sparse fixed scan crop: {len(crop)}')
    return crop


def register_cloud_to_scan(cloud: np.ndarray, target: np.ndarray) -> tuple[tuple, dict]:
    rng = np.random.default_rng(5)
    target_fit = target[rng.choice(len(target), min(20000, len(target)), replace=False)]
    tree = cKDTree(target_fit)
    best = None
    for perm in itertools.permutations(range(3)):
        permutation = np.eye(3)[:, perm]
        for signs in itertools.product((-1, 1), repeat=3):
            initial_rotation = permutation @ np.diag(signs)
            if np.linalg.det(initial_rotation) < 0:
                continue
            moved0 = (cloud - cloud.mean(0)) @ initial_rotation
            initial_scale = float(np.median(np.ptp(target_fit, axis=0)) / np.median(np.ptp(moved0, axis=0)))
            initial_translation = target_fit.mean(0) - initial_scale * cloud.mean(0) @ initial_rotation
            moved = initial_scale * cloud @ initial_rotation + initial_translation
            total_rotation, total_translation = initial_rotation, initial_translation
            for iteration in range(80):
                distances, indices = tree.query(moved)
                keep = distances < np.quantile(distances, .8)
                rotation, translation = fit_rigid(moved[keep], target_fit[indices[keep]])
                moved = moved @ rotation + translation
                total_translation = total_translation @ rotation + translation
                total_rotation = total_rotation @ rotation
                if np.median(tree.query(moved)[0]) < .006 and iteration > 10:
                    break
            distances = tree.query(moved)[0]
            candidate = (float(np.median(distances)), float(np.quantile(distances, .9)),
                         initial_scale, total_rotation, total_translation, moved)
            if best is None or candidate[0] < best[0]:
                best = candidate
    if best is None:
        raise RuntimeError('No valid rigid orientation found for cloud-to-scan registration')
    return best[2:5], {'medianResidualM': best[0], 'p90ResidualM': best[1],
                       'sourceToScanScale': best[2], 'cropPoints': len(target),
                       'fitTargetSamples': len(target_fit)}


def main() -> None:
    # Ensure ID 1's local scan is exactly the published archive member.
    with zipfile.ZipFile(ARCHIVE) as scans_zip:
        archived = scans_zip.read('3DWFScansHD/1.e57')
    if archived != E57_FILE.read_bytes():
        raise ValueError('Local E57 is not byte-identical to published scan 1')

    with zipfile.ZipFile(COARSE) as archive:
        cloud = parse_cloud(archive, SUBJECT)
        marks = parse_landmarks(archive, SUBJECT)
    e57 = pye57.E57(str(E57_FILE))
    scan = e57.read_scan(0, ignore_missing_fields=True)
    full_scan = np.column_stack([scan['cartesianX'], scan['cartesianY'], scan['cartesianZ']]).astype(np.float64)
    full_scan = full_scan[np.isfinite(full_scan).all(axis=1)]
    target = scan_crop(full_scan)
    cloud_to_scan, registration = register_cloud_to_scan(cloud, target)
    scan_marks = transform(marks, cloud_to_scan)
    iod_m = float(np.linalg.norm(scan_marks[0] - scan_marks[1]))
    if not .04 <= iod_m <= .09:
        raise ValueError(f'Implausible 3DWF eye-center distance after registration: {iod_m:.4f} m')

    fs_data = json.loads(FS_FILE.read_text())
    fs_row = next(row for row in fs_data['rows'] if row['subject'] == SUBJECT)
    fs_template = np.asarray(fs_data['canonicalTemplatePositionsCm'], dtype=np.float64).reshape(-1, 3)
    stable_fs_ids = (33, 133, 362, 263, 61, 291, 1)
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

    fs_pred = np.asarray(fs_row['positionsCm'], dtype=np.float64).reshape(-1, 3)
    pixel_row = next(row for row in json.loads(PIXEL_UV.read_text())['rows'] if row['subject'] == SUBJECT)
    if pixel_row['sourceJpegSha256'] != fs_row['inputPhotoSha256']:
        raise ValueError('Pixel3DMM prediction photos do not match Faro pilot photos')
    pixel_faro = {key: np.asarray(value, dtype=np.float64).reshape(-1, 3)
                  for key, value in pixel_row['faroMeshes'].items()}
    corrected_data = json.loads(CORRECTION.read_text())
    corrected_row = next(row for row in corrected_data['rows'] if row['subject'] == SUBJECT)
    if corrected_row['inputPhotoSha256'] != fs_row['inputPhotoSha256']:
        raise ValueError('Correction input photos do not match Faro pilot photos')
    if not np.array_equal(np.asarray(corrected_row['rawPositionsCm'], dtype=np.float64).reshape(-1, 3),
                          np.asarray(fs_row['positionsCm'], dtype=np.float64).reshape(-1, 3)):
        raise ValueError('Correction input mesh does not match Faro pilot mesh')
    fs_corrected = np.asarray(corrected_row['correctedPositionsCm'], dtype=np.float64).reshape(-1, 3)
    fs_faces = np.asarray(fs_row['triangles'], dtype=np.int64).reshape(-1, 3)
    oof_data = json.loads(OOF_INPUT_MESH.read_text())
    if int(oof_data['subject']) != SUBJECT or not np.array_equal(
        np.asarray(oof_data['inputPositionsCm'], dtype=np.float64).reshape(-1, 3), fs_pred
    ):
        raise ValueError('OOF input-mesh correction was not produced from the exact subject-1 Face Studio mesh')
    oof_pred = np.asarray(oof_data['positionsCm'], dtype=np.float64).reshape(-1, 3)
    oof_faces = np.asarray(oof_data['triangles'], dtype=np.int64).reshape(-1, 3)
    if not np.array_equal(oof_faces, fs_faces):
        raise ValueError('OOF input-mesh correction topology differs from Face Studio')
    uv_pred, uv_faces_actual = read_ply(UV_RUN / str(SUBJECT) / 'result.ply')
    vgg_pred, vgg_faces_actual = read_ply(VGG_RUN / str(SUBJECT) / 'result.ply')
    if not np.array_equal(uv_faces, uv_faces_actual) or not np.array_equal(vgg_faces, vgg_faces_actual):
        raise ValueError('Baseline output topology mismatch')
    uv_mesh_vertices, vgg_mesh_vertices = uv_pred, vgg_pred
    uv_points = apply_landmarks(uv_mesh_vertices, uv_faces, *uv_map)
    vgg_points = apply_landmarks(vgg_mesh_vertices, vgg_faces, *vgg_map)

    def stable(points: np.ndarray) -> np.ndarray:
        return np.stack([points[0:2].mean(axis=0), points[2:4].mean(axis=0),
                         points[4], points[5], points[6]])

    model_stable = {'Face Studio': stable(np.stack([fs_pred[i] for i in stable_fs_ids])),
                    'Face Studio + 3DWF OOF input-mesh correction': stable(np.stack([oof_pred[i] for i in stable_fs_ids])),
                    'Face Studio + Pixel3DMM UV consensus': stable(np.stack([pixel_faro['32:0.5'][i] for i in stable_fs_ids])),
                    'Face Studio + mixed correction': stable(np.stack([fs_corrected[i] for i in stable_fs_ids])),
                    'UVFaceFusion': stable(uv_points),
                    'VGGTFace': stable(vgg_points)}
    anchor_ids = np.asarray((0, 1, 2))
    target_anchor_ids = np.asarray((0, 1, 3))
    methods = {}
    for name, vertices, faces, ratio_anchors in (
        ('Face Studio', fs_pred, fs_faces, fs_pred[np.asarray((129, 358, 133, 362))]),
        ('Face Studio + 3DWF OOF input-mesh correction', oof_pred, oof_faces,
         oof_pred[np.asarray((129, 358, 133, 362))]),
        ('Face Studio + Pixel3DMM UV consensus', pixel_faro['32:0.5'], fs_faces,
         pixel_faro['32:0.5'][np.asarray((129, 358, 133, 362))]),
        ('Face Studio + mixed correction', fs_corrected, fs_faces, fs_corrected[np.asarray((129, 358, 133, 362))]),
        ('UVFaceFusion', uv_mesh_vertices, uv_faces, uv_ratio_anchors),
        ('VGGTFace', vgg_mesh_vertices, vgg_faces, vgg_ratio_anchors),
    ):
        model_to_cloud = similarity(model_stable[name][anchor_ids], marks[target_anchor_ids])
        aligned_cloud = transform(vertices, model_to_cloud)
        aligned_scan = transform(aligned_cloud, cloud_to_scan)
        mesh = trimesh.Trimesh(vertices=aligned_scan, faces=faces, process=False)
        sample, _ = trimesh.sample.sample_surface(mesh, 12000, seed=20261222 + SUBJECT)
        scan_to_mesh = closest_mesh_distances_chunked(mesh, target)
        mesh_to_scan = cKDTree(target).query(sample, k=1)[0]
        stable_scan = transform(transform(model_stable[name], model_to_cloud), cloud_to_scan)
        if name.startswith('Face Studio'):
            ratio_points = ratio_anchors
        else:
            ratio_points = np.stack([np.asarray(anchor['weights']) @ vertices[anchor['face']]
                                     for anchor in ratio_anchors])
        ratio = float(np.linalg.norm(ratio_points[0] - ratio_points[1]) /
                      np.linalg.norm(ratio_points[2] - ratio_points[3]))
        methods[name] = {
            'meshDerivedNoseWidthOverInnerCanthalRatio': ratio,
            'scanToMesh': {'meanMm': float(scan_to_mesh.mean() * 1000),
                           'p50Mm': float(np.median(scan_to_mesh) * 1000),
                           'p90Mm': float(np.quantile(scan_to_mesh, .9) * 1000),
                           'meanPercentIod': float(scan_to_mesh.mean() / iod_m * 100)},
            'meshToScan': {'meanMm': float(mesh_to_scan.mean() * 1000),
                           'p50Mm': float(np.median(mesh_to_scan) * 1000),
                           'p90Mm': float(np.quantile(mesh_to_scan, .9) * 1000),
                           'meanPercentIod': float(mesh_to_scan.mean() / iod_m * 100)},
            'symmetricMeanMm': float((scan_to_mesh.mean() + mesh_to_scan.mean()) * 500),
            'symmetricMeanPercentIod': float((scan_to_mesh.mean() + mesh_to_scan.mean()) / (2 * iod_m) * 100),
            'heldOutMouthCornerErrorMm': float(np.linalg.norm(stable_scan[3] - scan_marks[4]) * 1000),
            'heldOutNoseTipErrorMm': float(np.linalg.norm(stable_scan[4] - scan_marks[2]) * 1000),
            'alignment': 'three-point similarity to subject 1 2K labels (both eye centers, one mouth corner), then common 2K-to-Faro ICP transform',
        }
    report = {
        'dataset': '3DWF subject 1, matched three-camera RGB, 2K cloud, and public Faro scan 1',
        'groundTruth': 'Published archive 3DWFScansHD/1.e57; local E57 is byte-identical; Faro device nominal 0.5 mm accuracy reported by dataset paper',
        'n': 1,
        'inputPhotoSha256': fs_row['inputPhotoSha256'],
        'registration': registration,
        'surfaceSampling': {'scanPointSamples': int(len(target)), 'meshAreaUniformSamples': 12000,
                            'scanToMeshDistance': 'exact point-to-triangle closest-point distance',
                            'meshToScanDistance': 'nearest measured Faro point via KD-tree'},
        'referenceIodMmFrom2kMarksAfterCommonScanRegistration': iod_m * 1000,
        'protocolLimitations': [
            'single-subject pilot; no statistical population inference',
            'manual scan crop is fixed for scan 1 and not yet scalable to other scans',
            'RGB-D cloud to Faro similarity uses trimmed ICP; cloud is noisy and paper reports 16-23 mm average minimum distances',
            'three-point model alignment uses sparse Kinect-derived labels; held-out nose and mouth labels are also noisy',
            'surface distances are scan point-cloud to mesh and mesh to scan point-cloud, not scan-to-scan registration accuracy',
        ],
        'methods': methods,
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'n': 1, 'registration': registration, 'methods': methods, 'output': str(OUTPUT)}, indent=2))


if __name__ == '__main__':
    main()

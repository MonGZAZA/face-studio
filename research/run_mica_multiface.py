"""Run the released neutral MICA model on a frozen photo set."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tarfile
import zipfile

import cv2
import numpy as np
import onnxruntime
import torch
import torch.nn.functional as functional

from dense_ply_io import read_ply, write_ply, TriangleMesh
from score_dense_benchmark import barycentric, reference_anchors


MICA_REVISION = 'af22e7a5810d474bc28a1433db533723d6bd2b07'
MICA_CHECKPOINT_SHA256 = '4542a467d9e8f7521474a1d00eac89552bebef0b331b72bf7fbd6f065ff64d7b'
INSIGHTFACE_SHA256 = 'f191f719612ebb37018f41936814500544cd0f86e6fcd676c023f354c668ddf7'
ANTELOPE_SCRFD_SHA256 = '5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91'


def file_hash(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def mica_readout(data, faces):
    """Transfer the benchmark's four canonical UV anchors to 5023-vertex FLAME."""
    lines = (data / 'pixel3dmm/assets/head_template.obj').read_text().splitlines()
    uv = np.array([line.split()[1:3] for line in lines if line.startswith('vt ')], dtype=float)
    corners = np.array([[pair.split('/')[:2] for pair in line.split()[1:]]
                        for line in lines if line.startswith('f ')], dtype=int) - 1
    indices = corners[:, :, 0]
    if not np.array_equal(np.sort(indices, axis=1), np.sort(faces, axis=1)):
        # Some exports permute face rows, but the indexed surface must be identical.
        if {tuple(row) for row in np.sort(indices, axis=1)} != {tuple(row) for row in np.sort(faces, axis=1)}:
            raise ValueError('Released MICA mesh and Pixel3DMM UV atlas do not share FLAME topology')
    uv[:, 1] = 1 - uv[:, 1]
    asset = data / 'UVFaceFusion/assets'
    template, template_faces = read_ply(asset / 'canonical_mesh_flame.ply')
    anchors = reference_anchors(template, template_faces, np.load(asset / 'canonical_mesh_flame_uvs.npy'))
    transferred = []
    for anchor in anchors:
        hit, weights = barycentric(anchor['uv'], uv[corners[:, :, 1]])
        if len(hit) != 1:
            raise ValueError(f'Ambiguous MICA UV location for {anchor["name"]}')
        transferred.append((indices[hit[0]], weights[0]))
    return transferred


def preparation(data, pilot):
    weights = data / 'dense-weights'
    source = weights / 'insightface-0.7.3.tar.gz'
    if file_hash(source) != INSIGHTFACE_SHA256:
        raise ValueError('Unexpected InsightFace source archive')
    detector_file = pilot / 'antelope-scrfd.onnx'
    with zipfile.ZipFile(weights / 'antelopev2.zip') as archive:
        name, = [path for path in archive.namelist() if path.endswith('scrfd_10g_bnkps.onnx')]
        if not detector_file.exists() or file_hash(detector_file) != ANTELOPE_SCRFD_SHA256:
            temporary = detector_file.with_suffix('.tmp')
            with archive.open(name) as src, temporary.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            if file_hash(temporary) != ANTELOPE_SCRFD_SHA256:
                raise ValueError('Unexpected antelopev2 detector weights')
            temporary.replace(detector_file)
    with tarfile.open(source) as archive:
        expected = ('model_zoo/scrfd.py', 'utils/face_align.py')
        modules = []
        for entry in expected:
            name = f'insightface-0.7.3/insightface/{entry}'
            destination = pilot / Path(entry).name
            destination.write_bytes(archive.extractfile(name).read())
            modules.append(runpy.run_path(str(destination)))
    scrfd, align = modules
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    session = onnxruntime.InferenceSession(str(detector_file), sess_options=options,
                                           providers=['CPUExecutionProvider'])
    detect = scrfd['SCRFD'](model_file=str(detector_file), session=session)
    detect.prepare(ctx_id=-1, input_size=(224, 224))
    return detect, align['norm_crop']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    parser.add_argument('--capture-set', type=Path)
    parser.add_argument('--subject', type=int, default=0)
    parser.add_argument('--all-subjects', action='store_true',
                        help='Run every subject in --capture-set in one model session.')
    parser.add_argument('--mesh-dir', type=Path,
                        help='Optional directory for averaged native-topology MICA PLY meshes.')
    parser.add_argument('--per-photo-dir', type=Path,
                        help='Optional directory for native-topology single-photo MICA PLY meshes.')
    parser.add_argument('--allow-variable-view-count', action='store_true',
                        help='Allow a capture manifest with a consistent non-five view count (for example, the paired 3dMDLab photos).')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    data = args.data.resolve()
    upstream = data / 'MICA'
    revision = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != MICA_REVISION:
        raise ValueError(f'Unexpected MICA revision {revision}')
    sys.path.insert(0, str(upstream))
    from models.arcface import Arcface
    from models.generator import MappingNetwork
    from models.lbs import lbs

    pilot = data / 'multiface-pilot'
    capture = args.capture_set or pilot
    subject_specs = []
    if args.capture_set:
        manifest = json.loads((capture / 'input-manifest.json').read_text())
        selected_rows = manifest['rows'] if args.all_subjects else [
            row for row in manifest['rows'] if row['subject'] == args.subject]
        if not selected_rows:
            raise ValueError('No selected subjects in capture manifest')
        for row in selected_rows:
            photo_entries = row['photos']
            photo_names = [photo if isinstance(photo, str) else
                           f"{photo['view']}.png" if 'view' in photo else Path(photo.get('source', '')).name
                           for photo in photo_entries]
            expected_hashes = [photo.get('sha256') if isinstance(photo, dict) else None
                               for photo in photo_entries]
            if len(photo_names) != 5 and not args.allow_variable_view_count:
                raise ValueError(f"Subject {row['subject']}: expected five photos, got {len(photo_names)}")
            if not photo_names:
                raise ValueError(f"Subject {row['subject']}: no photos in capture manifest")
            photos = [capture / 'captures' / str(row['subject']) / name for name in photo_names]
            hashes = [sha256(path.read_bytes()).hexdigest() for path in photos]
            if any(expected is not None and actual != expected
                   for actual, expected in zip(hashes, expected_hashes, strict=True)):
                raise ValueError(f"Subject {row['subject']}: MICA inputs do not match frozen photo hashes")
            subject_specs.append((int(row['subject']), photos, hashes))
    else:
        provenance = json.loads((pilot / 'capture-provenance.json').read_text())
        expected_hashes = [photo['sha256'] for photo in provenance['photos']]
        photo_names = [f'{view}.png' for view in range(5)]
        photos = [capture / 'captures' / str(args.subject) / name for name in photo_names]
        hashes = [sha256(path.read_bytes()).hexdigest() for path in photos]
        if any(actual != expected for actual, expected in zip(hashes, expected_hashes, strict=True)):
            raise ValueError('MICA inputs do not match the frozen photos')
        subject_specs.append((args.subject, photos, hashes))
    view_counts = {len(photos) for _, photos, _ in subject_specs}
    if len(view_counts) != 1:
        raise ValueError(f'All subjects must have the same view count, got {sorted(view_counts)}')
    view_count = view_counts.pop()
    detect, norm_crop = preparation(data, pilot)
    blobs = []
    for subject, photos, _ in subject_specs:
        for path in photos:
            frame = cv2.imread(str(path))
            boxes, keypoints = detect.detect(frame, max_num=0, metric='default')
            if not len(boxes) or keypoints is None:
                raise ValueError(f'Official MICA face detector failed for subject {subject}: {path}')
            centers = (boxes[:, :2] + boxes[:, 2:4]) / 2
            selected = np.linalg.norm(centers - (np.array(frame.shape[1::-1]) // 2), axis=1).argmin()
            crop = norm_crop(frame, landmark=keypoints[selected])
            blobs.append(cv2.dnn.blobFromImages([crop], 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)[0])

    checkpoint_path = data / 'dense-weights/mica.tar'
    if file_hash(checkpoint_path) != MICA_CHECKPOINT_SHA256:
        raise ValueError('Unexpected MICA checkpoint')
    # The official archive includes NumPy arrays in training metadata.
    numpy_globals = [(np.core.multiarray._reconstruct, 'numpy.core.multiarray._reconstruct'),
                     np.ndarray, np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType,
                     np.dtypes.Int64DType, np.dtypes.Int32DType]
    with torch.serialization.safe_globals(numpy_globals):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    device = args.device
    if device == 'cpu':
        torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    encoder = Arcface().to(device).eval()
    encoder.load_state_dict(checkpoint['arcface'])
    model = checkpoint['flameModel']
    regressor = MappingNetwork(512, 300, 300, hidden=3).to(device).eval()
    regressor.load_state_dict({key.removeprefix('regressor.'): value
                               for key, value in model.items() if key.startswith('regressor.')})
    buffers = {key.removeprefix('generator.'): value.to(device)
               for key, value in model.items() if key.startswith('generator.')}
    all_vertices = []
    with torch.inference_mode():
        for start in range(0, len(blobs), 32):
            image_batch = torch.tensor(np.stack(blobs[start:start + 32]), device=device)
            identity = regressor(functional.normalize(encoder(image_batch)))
            count = len(identity)
            eye = buffers['eye_pose'].expand(count, -1)
            neck = buffers['neck_pose'].expand(count, -1)
            pose = torch.cat((eye[:, :3], neck, eye[:, 3:], eye), dim=1)
            expression = torch.zeros((count, 100), dtype=identity.dtype, device=device)
            vertices, _ = lbs(torch.cat((identity, expression), dim=1), pose,
                              buffers['v_template'].unsqueeze(0).expand(count, -1, -1),
                              buffers['shapedirs'], buffers['posedirs'], buffers['J_regressor'],
                              buffers['parents'], buffers['lbs_weights'])
            all_vertices.append(vertices.cpu().numpy() * 1000)
    faces = buffers['faces_tensor'].cpu().numpy()
    readout = mica_readout(data, faces)
    vertices_mm = np.concatenate(all_vertices, axis=0)
    for index, (subject, photos, hashes) in enumerate(subject_specs):
        per_photo_vertices = vertices_mm[index * view_count:(index + 1) * view_count]
        points = np.stack([weights @ per_photo_vertices[:, triangle] for triangle, weights in readout], axis=1)
        result = {
            'method': f'Released MICA weights, official antelopev2 SCRFD crops, {view_count} neutral meshes averaged',
            'view_count': view_count,
            'mica_revision': revision,
            'mica_checkpoint_sha256': MICA_CHECKPOINT_SHA256,
            'antelope_detector_sha256': ANTELOPE_SCRFD_SHA256,
            'photo_sha256': hashes,
            'landmarks_mm': points.mean(axis=0).tolist(),
            'per_photo_landmarks_mm': points.tolist(),
            'landmark_triangles': [ids.tolist() for ids, _ in readout],
        }
        filename = f'mica-predictions-{subject}.json' if args.capture_set else 'mica-predictions.json'
        (capture / filename).write_text(json.dumps(result, indent=2) + '\n')
        if args.mesh_dir:
            args.mesh_dir.mkdir(parents=True, exist_ok=True)
            mesh_path = args.mesh_dir / f'subject-{subject:03d}.ply'
            write_ply(mesh_path, TriangleMesh(per_photo_vertices.mean(axis=0), faces))
        if args.per_photo_dir:
            args.per_photo_dir.mkdir(parents=True, exist_ok=True)
            for view, mesh in enumerate(per_photo_vertices):
                mesh_path = args.per_photo_dir / f'subject-{subject:03d}-view-{view}.ply'
                write_ply(mesh_path, TriangleMesh(mesh, faces))
    print(f'Ran released MICA for {len(subject_specs)} {view_count}-photo sets ({len(blobs)} images) with {device}.')


if __name__ == '__main__':
    main()

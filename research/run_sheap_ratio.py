"""Measure frozen five-photo sets with the released SHeaP paper checkpoint."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from run_mica_multiface import MICA_CHECKPOINT_SHA256, file_hash, mica_readout, preparation
from score_multiview_refinement import measurements


REVISION = '33f21125a1c353e1cb534cf9776fefd9e6cce719'
CHECKPOINT_SHA256 = 'e79addb1b56beb1cf5198020da27e790fa79681544ce1cece58460af9a923d25'


def neutral_landmark_decoder(data, device):
    """Evaluate the zero-pose, zero-expression FLAME2020 model at four UV anchors."""
    checkpoint = data / 'dense-weights/mica.tar'
    if file_hash(checkpoint) != MICA_CHECKPOINT_SHA256:
        raise ValueError('Unexpected MICA checkpoint')
    numpy_globals = [(np.core.multiarray._reconstruct, 'numpy.core.multiarray._reconstruct'),
                     np.ndarray, np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType,
                     np.dtypes.Int64DType, np.dtypes.Int32DType]
    with torch.serialization.safe_globals(numpy_globals):
        source = torch.load(checkpoint, map_location='cpu', weights_only=True)['flameModel']
    anchors = mica_readout(data, source['generator.faces_tensor'].numpy())
    template, directions = source['generator.v_template'], source['generator.shapedirs'][:, :, :300]
    vertices = torch.cat([template[:, :, None], directions], dim=2)
    landmarks = torch.stack([torch.einsum('v,vcs->cs', torch.as_tensor(weight, dtype=vertices.dtype), vertices[ids])
                             for ids, weight in anchors]).to(device)
    return landmarks[:, :, 0], landmarks[:, :, 1:]


def crop_view(path, detect, expand, resize):
    with Image.open(path) as photo:
        photo = photo.convert('RGB')
    image = cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR)
    boxes, _ = detect.detect(image, max_num=0, metric='default')
    if not len(boxes):
        raise ValueError(f'No face detected in {path.name}')
    centers = (boxes[:, :2] + boxes[:, 2:4]) / 2
    selected = np.linalg.norm(centers - np.asarray(photo.size) / 2, axis=1).argmin()
    left, top, right, bottom = boxes[selected, :4].astype(int)
    top, left, bottom, right = expand(top, left, bottom, right, photo, pct=.8)
    crop = resize(photo.crop((left, top, right, bottom)), max_size=512)
    pixels = np.asarray(crop.resize((224, 224)), dtype=np.float32) / 255
    return torch.from_numpy(pixels).permute(2, 0, 1)


def inputs(data, capture):
    if capture:
        index = capture / 'input-manifest.json'
        entries = json.loads(index.read_text())['rows']
        hashes = {}
        for row in entries:
            # Pan Shot manifests hash each staged photo individually; the
            # RealDenseFace staging manifest stores the same ordered list at
            # subject level because it also records camera/source provenance.
            photo_hashes = row.get('photo_sha256')
            if photo_hashes is None:
                photo_hashes = []
                for photo in row['photos']:
                    if isinstance(photo, dict) and 'sha256' in photo:
                        photo_hashes.append(photo['sha256'])
                    else:
                        # The RealDenseFace validation manifest names the
                        # staged files but omits hashes; freeze their current
                        # bytes here and verify them again before inference.
                        name = photo if isinstance(photo, str) else photo['path']
                        staged = capture / 'captures' / str(row['subject']) / name
                        photo_hashes.append(sha256(staged.read_bytes()).hexdigest())
            if len(photo_hashes) != 5:
                raise ValueError(f"Expected five frozen photo hashes for subject {row['subject']}")
            hashes[row['subject']] = photo_hashes
        return capture / 'captures', index, hashes
    index = data / 'dense-benchmark/uvfacefusion/all/inputs.json'
    record = json.loads(index.read_text())
    # The UVFaceFusion input manifest freezes each source image hash.  The
    # aggregate AST baseline can be regenerated when labels or metadata change,
    # so its hash is not a reliable test of whether these photos changed.
    # `load_predictions` below verifies every per-photo hash against this input
    # manifest, which is the stronger provenance check for SHeaP inference.
    grouped = defaultdict(list)
    for subject, view, digest in record['input_images']:
        grouped[subject].append((view, digest))
    hashes = {subject: [digest for _, digest in sorted(views)] for subject, views in grouped.items()}
    return data / 'ratio-original-frames', index, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--subjects', nargs='+', type=int)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    data, capture = args.data.resolve(), args.capture
    upstream = data / 'SHeaP'
    revision = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION:
        raise ValueError(f'Unexpected SHeaP source revision {revision}')
    weights = data / 'dense-weights/sheap-paper.pt'
    if file_hash(weights) != CHECKPOINT_SHA256:
        raise ValueError('Unexpected SHeaP checkpoint hash')
    frames, index, expected = inputs(data, capture)
    subjects = sorted(set(args.subjects) if args.subjects else expected)
    if not set(subjects).issubset(expected):
        raise ValueError('Requested subject was absent in the frozen capture manifest')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    crop_functions = runpy.run_path(str(upstream / 'sheap/eval_utils.py'))
    model = torch.jit.load(str(weights), map_location=device).eval()
    center, basis = neutral_landmark_decoder(data, device)
    detect, _ = preparation(data, data / 'multiface-pilot')
    rows = {}
    for subject in subjects:
        photos = [frames / str(subject) / f'{view}.png' for view in range(5)]
        hashes = [sha256(path.read_bytes()).hexdigest() for path in photos]
        if hashes != expected[subject]:
            raise ValueError(f'Photo hash mismatch for subject {subject}')
        row = {'photo_sha256': hashes}
        rows[subject] = row
        start = perf_counter()
        try:
            images = torch.stack([crop_view(path, detect, crop_functions['add_pct_to_bbox'],
                                            crop_functions['resize_to_max_size']) for path in photos])
        except ValueError as error:
            row['failure'] = str(error)
            continue
        with torch.inference_mode():
            shape = model(images.to(device))['shape_from_facenet']
            points = (center[None] + torch.einsum('ns,lcs->nlc', shape, basis)).cpu().numpy() * 1000
        means = measurements(points.mean(axis=0))
        if not np.isfinite(means).all() or min(means) <= 0:
            raise ValueError(f'Invalid neutral geometry for subject {subject}')
        row.update(landmarks_mm=points.mean(axis=0).tolist(), component_widths_mm=means[:2].tolist(),
                   ratio=float(means[2]), frontal_ratio=float(measurements(points[0])[2]),
                   per_photo_ratios=[float(measurements(value)[2]) for value in points],
                   inference_seconds=perf_counter() - start)
    result = {'model': 'SHeaP paper checkpoint with SCRFD crops and mean neutral landmarks',
              'model_revision': revision, 'checkpoint_sha256': CHECKPOINT_SHA256,
              'neutral_decoder': 'FLAME2020 template and shape directions distributed with MICA',
              'decoder_checkpoint_sha256': MICA_CHECKPOINT_SHA256, 'input_index_sha256': file_hash(index),
              'torch_version': torch.__version__, 'device': args.device, 'subjects': rows}
    suffix = '-pilot' if args.subjects else ''
    destination = (capture or data) / f'sheap-ratio-predictions{suffix}.json'
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(f'{destination}: {sum("ratio" in row for row in rows.values())}/{len(rows)} valid sets', flush=True)


if __name__ == '__main__':
    main()

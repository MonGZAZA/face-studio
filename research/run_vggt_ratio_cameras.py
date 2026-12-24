"""Save the released VGGT camera head outputs for frozen Face Studio captures."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

from run_dense_benchmark import MODELS


EXPECTED_SHA256 = 'd15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0'


def hash_file(path):
    digest = sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    parser.add_argument('--runs', nargs='+', required=True)
    args = parser.parse_args()
    data = args.data
    source = data / MODELS['uvfacefusion'][0]
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != MODELS['uvfacefusion'][2]:
        raise ValueError('Unexpected released VGGT source revision')
    sys.path.insert(0, str((source / 'third_party').resolve()))
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    checkpoint = data / 'dense-weights/vggt_weights.pt'
    if hash_file(checkpoint) != EXPECTED_SHA256:
        raise ValueError('VGGT checkpoint hash mismatch')
    device = torch.device('cuda')
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model = VGGT()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state)
    del state
    model.eval().to(device)
    runs = data / 'dense-benchmark/uvfacefusion'
    for tag in args.runs:
        run = runs / tag
        frozen = json.loads((run / 'inputs.json').read_text())
        for position, subject in enumerate(frozen['subjects'], start=1):
            root = run / 'subjects' / str(subject)
            if not (root / 'result.ply').exists():
                continue
            photos = sorted((view, digest) for i, view, digest in frozen['input_images'] if i == subject)
            paths = [root / 'mv_image' / f'{view}.png' for view, _ in photos]
            record = {'photo_sha256': [digest for _, digest in photos], 'preprocessed_sha256': [hash_file(p) for p in paths],
                      'checkpoint_sha256': EXPECTED_SHA256, 'source_revision': revision, 'image_size': 518}
            output = root / 'vggt-camera-head.json'
            if output.is_file() and all(json.loads(output.read_text()).get(k) == v for k, v in record.items()):
                continue
            images = [cv2.resize(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) / 255.0,
                                 (518, 518), interpolation=cv2.INTER_LINEAR) for p in paths]
            images = torch.from_numpy(np.asarray(images)).permute(0, 3, 1, 2)[None].to(device).float()
            with torch.no_grad():
                with torch.autocast('cuda', dtype=amp_dtype, cache_enabled=False):
                    tokens, _ = model.aggregator(images)
                pose = model.camera_head(tokens)[-1]
                extrinsics, intrinsics = pose_encoding_to_extri_intri(pose, (518, 518))
            record['extrinsics'] = extrinsics[0].cpu().numpy().tolist()
            record['intrinsics'] = intrinsics[0].cpu().numpy().tolist()
            output.write_text(json.dumps(record, indent=2) + '\n')
            if position % 12 == 0 or position == len(frozen['subjects']):
                print(f'{tag}: {position}/{len(frozen["subjects"])} camera sets', flush=True)


if __name__ == '__main__':
    main()

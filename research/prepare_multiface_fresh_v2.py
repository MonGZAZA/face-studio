"""Retrieve one frozen neutral frame for each unused Multiface v2 identity."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from prepare_multiface_holdout import PREFIX, camera_blocks, camera_choices, range_get


IDENTITIES = ('002421669', '5067077')
TAKE = 'EXP_eye_neutral'


def connected():
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=4, backoff_factor=.4,
                                                           status_forcelist=(429, 500, 502, 503, 504))))
    return session


def early_headers(session, url, limit):
    offset = 0
    for _ in range(limit):
        header = range_get(session, url, offset, 512)
        if not any(header):
            break
        member = tarfile.TarInfo.frombuf(header, 'utf8', 'surrogateescape')
        start = offset + 512
        yield member, start
        offset = start + ((member.size + 511) // 512) * 512


def stage(index, identity, root):
    prefix = PREFIX + identity + '/'
    metadata = root / 'sources' / identity
    metadata.mkdir(parents=True, exist_ok=True)
    with connected() as session:
        metafile = metadata / 'metadata.tar'
        if not metafile.exists():
            response = session.get(prefix + 'metadata.tar', timeout=35)
            response.raise_for_status()
            metafile.write_bytes(response.content)
        cameras = camera_blocks(metafile)
        tracked = prefix + f'tracked_mesh--{TAKE}.tar'
        pose_member, position = next((member, position) for member, position in early_headers(session, tracked, 80)
                                     if member.name.endswith('_transform.txt'))
        pose = np.loadtxt(BytesIO(range_get(session, tracked, position, pose_member.size)))
        inputs, held_out, directions = camera_choices(cameras, cameras, pose)
        front = prefix + f'images--{TAKE}_cam{inputs[0]}.tar'
        sample, _ = next((m, start) for m, start in early_headers(session, front, 16) if m.name.endswith('.png'))
        frame = Path(sample.name).stem
    print(f'{identity}: frozen frame {frame}, input {inputs}, reference {held_out}', flush=True)

    def capture(entry):
        group, j, camera = entry
        final = root / group / str(index) / f'{j}.png'
        record = final.with_suffix('.source.json')
        if final.is_file() and record.is_file():
            prior = json.loads(record.read_text())
            if prior['camera'] == camera and prior['frame'] == frame and prior['sha256'] == sha256(final.read_bytes()).hexdigest():
                return prior
        url = prefix + f'images--{TAKE}_cam{camera}.tar'
        with connected() as session:
            member, start = next((m, p) for m, p in early_headers(session, url, 48)
                                 if Path(m.name).name == f'{frame}.png')
            pixels = range_get(session, url, start, member.size)
        final.parent.mkdir(parents=True, exist_ok=True)
        final.write_bytes(pixels)
        k, distortion, extrinsics = cameras[camera]
        yaw, pitch = directions[camera]
        row = {'camera': camera, 'frame': frame, 'archive_member': member.name, 'archive_url': url,
               'sha256': sha256(pixels).hexdigest(), 'yaw': yaw, 'pitch': pitch, 'intrinsics': k.tolist(),
               'distortion': distortion.tolist(), 'extrinsics': extrinsics.tolist()}
        record.write_text(json.dumps(row, indent=2) + '\n')
        return row

    choices = [(name, i, camera) for name, cameras in (('captures', inputs), ('heldout-cameras', held_out))
               for i, camera in enumerate(cameras)]
    with ThreadPoolExecutor(6) as workers:
        views = list(workers.map(capture, choices))
    return {'subject': index, 'identity': identity, 'source': prefix, 'take': TAKE, 'pose_frame': pose_member.name,
            'photos': views[:5], 'annotation_photos': views[5:]}


def main():
    root = Path('research-data/multiface-fresh-v2')
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(lambda job: stage(*job, root), enumerate(IDENTITIES, 8)))
    manifest = {'dataset': 'Multiface v2 holdout, earliest archive-order neutral frame', 'view_count': 5, 'rows': rows}
    (root / 'input-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()

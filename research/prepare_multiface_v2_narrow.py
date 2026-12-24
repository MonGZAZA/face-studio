"""Stage five narrower-angle photos for the same Multiface v2 frames and references."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil

import numpy as np

from prepare_multiface_fresh_v2 import TAKE, connected, early_headers
from prepare_multiface_holdout import camera_blocks, camera_directions, range_get


def stage(row, parent, destination):
    subject, identity = row['subject'], row['identity']
    folder = destination / 'captures' / str(subject)
    folder.mkdir(parents=True, exist_ok=True)
    cameras = camera_blocks(parent / 'sources' / identity / 'metadata.tar')
    tracked = row['source'] + f'tracked_mesh--{TAKE}.tar'
    with connected() as stream:
        member, offset = next((m, p) for m, p in early_headers(stream, tracked, 80) if m.name == row['pose_frame'])
        pose = np.loadtxt(BytesIO(range_get(stream, tracked, offset, member.size)))
    excluded = {p['camera'] for p in row['annotation_photos']}
    direction = camera_directions(cameras, set(cameras) - excluded, pose)
    front, *oblique = row['photos']
    choices = [front['camera']]
    for yaw in (15, -15, 30, -30):
        remaining = direction.keys() - set(choices)
        choices.append(min(remaining, key=lambda name: (abs(direction[name][0] - yaw) + .6 * abs(direction[name][1]), name)))
    known = {photo['camera']: (i, photo) for i, photo in enumerate(row['photos'])}
    frame = front['frame']

    def get_image(index_camera):
        index, camera = index_camera
        path = folder / f'{index}.png'
        if camera in known:
            i, original = known[camera]
            shutil.copyfile(parent / 'captures' / str(subject) / f'{i}.png', path)
            if sha256(path.read_bytes()).hexdigest() != original['sha256']:
                raise ValueError(f'Original v2 photo changed for {subject}/{camera}')
            return original
        url = row['source'] + f'images--{TAKE}_cam{camera}.tar'
        with connected() as session:
            member, start = next((m, p) for m, p in early_headers(session, url, 48)
                                 if Path(m.name).name == f'{frame}.png')
            pixels = range_get(session, url, start, member.size)
        path.write_bytes(pixels)
        intrinsics, distortion, extrinsics = cameras[camera]
        yaw, pitch = direction[camera]
        return {'camera': camera, 'frame': frame, 'archive_member': member.name, 'archive_url': url,
                'sha256': sha256(pixels).hexdigest(), 'yaw': yaw, 'pitch': pitch, 'intrinsics': intrinsics.tolist(),
                'distortion': distortion.tolist(), 'extrinsics': extrinsics.tolist()}

    with ThreadPoolExecutor(4) as pool:
        input_photos = list(pool.map(get_image, enumerate(choices)))
    reference_folder = destination / 'heldout-cameras' / str(subject)
    reference_folder.mkdir(parents=True, exist_ok=True)
    for i, photo in enumerate(row['annotation_photos']):
        target = reference_folder / f'{i}.png'
        shutil.copyfile(parent / 'heldout-cameras' / str(subject) / f'{i}.png', target)
        if photo['sha256'] != sha256(target.read_bytes()).hexdigest():
            raise ValueError('Reference photo changed')
    print(subject, choices, [round(p['yaw'], 1) for p in input_photos], flush=True)
    return dict(row, photos=input_photos)


def main():
    parent = Path('research-data/multiface-fresh-v2')
    destination = parent.with_name('multiface-v2-narrow')
    source = (parent / 'input-manifest.json').read_bytes()
    manifest = json.loads(source)
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(lambda row: stage(row, parent, destination), manifest['rows']))
    shutil.copyfile(parent / 'reference-marks.json', destination / 'reference-marks.json')
    manifest.update(rows=rows, parent_capture=parent.name, parent_manifest_sha256=sha256(source).hexdigest(),
                    yaw_targets_degrees=[0, 15, -15, 30, -30])
    (destination / 'input-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()

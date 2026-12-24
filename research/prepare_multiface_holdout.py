"""Stage the Multiface neutral release with disjoint input and landmark cameras."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from fetch_dense_weights import fetch


PREFIX = ('https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/'
          'MugsyDataRelease/v0.0/identities/')
TAKE = 'E001_Neutral_Eyes_Open'


def download(url, path):
    response = requests.head(url, timeout=20)
    response.raise_for_status()
    size = int(response.headers['Content-Length'])
    if path.exists() and path.stat().st_size == size:
        return
    chunks = path.with_name(path.name + '.chunks')
    chunks.mkdir(exist_ok=True)
    length = 32 * 1024 * 1024
    tasks = [(url, start, min(start + length, size) - 1, size, chunks / f'{start:012d}.bin')
             for start in range(0, size, length)]
    with ThreadPoolExecutor(max_workers=12) as workers:
        for index, _ in enumerate(workers.map(fetch, tasks), 1):
            if index % 8 == 0 or index == len(tasks):
                print(f'{path.parent.name}/{path.name}: {index}/{len(tasks)} ranges', flush=True)
    temporary = path.with_suffix('.assembling')
    with temporary.open('wb') as result:
        for task in tasks:
            with task[-1].open('rb') as fragment:
                shutil.copyfileobj(fragment, result, 2 * 1024 * 1024)
    temporary.replace(path)


def camera_blocks(metadata):
    with tarfile.open(metadata) as archive:
        calibration, = [file for file in archive if Path(file.name).name == 'KRT']
        contents = archive.extractfile(calibration).read().decode()
    return {lines[0]: (np.loadtxt(lines[1:4]), np.loadtxt(lines[4:5]), np.loadtxt(lines[5:8]))
            for lines in (part.splitlines() for part in contents.strip().split('\n\n'))}


def camera_directions(cameras, candidates, pose):
    direction = {}
    for name in candidates:
        _, _, extrinsic = cameras[name]
        center = -extrinsic[:, :3].T @ extrinsic[:, 3]
        x, y, z = pose[:, :3].T @ (center - pose[:, 3])
        direction[name] = (float(np.rad2deg(np.arctan2(x, z))),
                           float(np.rad2deg(np.arctan2(y, np.hypot(x, z)))))
    return direction


def camera_choices(cameras, candidates, pose):
    if len(candidates) < 8:
        raise ValueError('A synchronized frame needs at least five input and three reference cameras')
    direction = camera_directions(cameras, candidates, pose)
    selected = []
    for yaw in (0, 32, -32, 55, -55, -18, 18, 0):
        name = min(set(direction) - set(selected),
                   key=lambda camera: (abs(direction[camera][0] - yaw) + .6 * abs(direction[camera][1]), camera))
        selected.append(name)
    return selected[:5], selected[5:], direction


def range_get(session, url, start, size):
    end = start + size - 1
    response = session.get(url, headers={'Range': f'bytes={start}-{end}'}, timeout=25)
    response.raise_for_status()
    if (response.status_code != 206 or len(response.content) != size
            or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-{end}/')):
        raise IOError(f'Unexpected tar bytes for {start}-{end}')
    return response.content


def scan_image_ranges(url, frame, desired):
    """Walk the uncompressed tar headers without downloading other PNGs."""
    found = {}
    with requests.Session() as session:
        session.mount('https://', HTTPAdapter(max_retries=Retry(
            total=4, backoff_factor=.35, status_forcelist=[429, 500, 502, 503, 504]
        )))
        offset = 0
        headers = 0
        while True:
            header = range_get(session, url, offset, tarfile.BLOCKSIZE)
            if not any(header):
                break
            member = tarfile.TarInfo.frombuf(header, 'utf-8', 'surrogateescape')
            path = Path(member.name)
            offset += tarfile.BLOCKSIZE
            headers += 1
            if headers % 180 == 0:
                print(f'{url.split("/")[-2]}: {headers} tar headers read, {len(found)} cameras at frame {frame}',
                      flush=True)
            if path.suffix.lower() == '.png' and path.stem == frame:
                found[path.parent.name] = (member.name, offset, member.size)
                if desired <= found.keys():
                    break
            offset += ((member.size + tarfile.BLOCKSIZE - 1) // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE
    return found


def stage_subject(index, identity, output, range_only):
    directory = output / 'sources' / identity
    directory.mkdir(parents=True, exist_ok=True)
    for filename in (f'images--{TAKE}.tar', f'tracked_mesh--{TAKE}.tar', 'metadata.tar'):
        url = PREFIX + identity + '/' + filename
        if filename.startswith('images') and not range_only:
            download(url, directory / filename)
        elif not filename.startswith('images') and not (directory / filename).exists():
            response = requests.get(url, timeout=45)
            response.raise_for_status()
            (directory / filename).write_bytes(response.content)
    cameras = camera_blocks(directory / 'metadata.tar')
    url = PREFIX + identity + '/' + f'images--{TAKE}.tar'
    if range_only:
        with tarfile.open(directory / f'tracked_mesh--{TAKE}.tar') as tracked:
            transforms = sorted((Path(member.name).name.split('_')[0], member) for member in tracked
                                if member.name.endswith('_transform.txt'))
            frame, member = transforms[len(transforms) // 2]
            pose = np.loadtxt(tracked.extractfile(member))
        initial_inputs, initial_held_out, _ = camera_choices(cameras, cameras, pose)
        archive_index = scan_image_ranges(url, frame, set(initial_inputs + initial_held_out))
        available = set(archive_index) & set(cameras)

        def read(camera):
            name, offset, size = archive_index[camera]
            with requests.Session() as session:
                return name, range_get(session, url, offset, size)
    else:
        frame, pose, archive_index = local_index(directory, cameras)
        available = set(archive_index)

        def read(camera):
            member = archive_index[camera]
            with tarfile.open(directory / f'images--{TAKE}.tar') as archive:
                return member.name, archive.extractfile(member).read()

    inputs, held_out, directions = camera_choices(cameras, available, pose)
    with ThreadPoolExecutor(4) as workers:
        photos = dict(zip(inputs + held_out, workers.map(read, inputs + held_out), strict=True))
    groups = []
    for kind, choices in (('captures', inputs), ('heldout-cameras', held_out)):
        destination = output / kind / str(index)
        destination.mkdir(parents=True, exist_ok=True)
        views = []
        for i, camera in enumerate(choices):
            name, body = photos[camera]
            (destination / f'{i}.png').write_bytes(body)
            intrinsics, distortion, extrinsics = cameras[camera]
            yaw, pitch = directions[camera]
            views.append({'camera': camera, 'frame': frame, 'archive_member': name,
                          'sha256': hashlib.sha256(body).hexdigest(), 'yaw': yaw, 'pitch': pitch,
                          'intrinsics': intrinsics.tolist(), 'distortion': distortion.tolist(),
                          'extrinsics': extrinsics.tolist()})
        groups.append(views)
    print(f'{identity} frame {frame} selected input and held-out cameras {inputs}, {held_out}', flush=True)
    return {'subject': index, 'identity': identity, 'source': PREFIX + identity + '/', 'take': TAKE,
            'photos': groups[0], 'annotation_photos': groups[1]}


def local_index(directory, cameras):
    with tarfile.open(directory / f'images--{TAKE}.tar') as archive, \
         tarfile.open(directory / f'tracked_mesh--{TAKE}.tar') as tracked:
        frames = {}
        for member in archive:
            path = Path(member.name)
            if path.suffix.lower() == '.png' and path.stem.isdigit() and path.parent.name in cameras:
                frames.setdefault(path.stem, {})[path.parent.name] = member
        transforms = {Path(member.name).name.split('_')[0]: member for member in tracked
                      if member.name.endswith('_transform.txt')}
        # Select the middle frame among those that share the maximum camera coverage.
        common = sorted(frame for frame in frames.keys() & transforms.keys() if len(frames[frame]) >= 8)
        best_count = max(len(frames[frame]) for frame in common)
        full = [frame for frame in common if len(frames[frame]) == best_count]
        frame = full[len(full) // 2]
        pose = np.loadtxt(tracked.extractfile(transforms[frame]))
    return frame, pose, frames[frame]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('research-data/multiface-holdout'))
    parser.add_argument('--identities', nargs='+', default=['7889059', '002643814', '5372021'])
    parser.add_argument('--range-only', action='store_true')
    parser.add_argument('--first-index', type=int, default=0)
    parser.add_argument('--parallel-subjects', type=int, default=1)
    args = parser.parse_args()
    workers_count = max(args.parallel_subjects, min(3, len(args.identities)) if args.range_only else 1)
    with ThreadPoolExecutor(workers_count) as workers:
        rows = list(workers.map(lambda pair: stage_subject(*pair, args.output, args.range_only),
                                enumerate(args.identities, args.first_index)))
    existing = args.output / 'input-manifest.json'
    earlier = json.loads(existing.read_text())['rows'] if existing.exists() else []
    merged = {row['subject']: row for row in earlier + rows}
    existing.write_text(json.dumps({'dataset': 'Multiface held-out-camera neutral captures',
                                    'rows': [merged[i] for i in sorted(merged)]}, indent=2) + '\n')


if __name__ == '__main__':
    main()

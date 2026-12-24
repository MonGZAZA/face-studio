"""Read the public Pan Shot 7-Zip archives with verified HTTP byte ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import RawIOBase
import json
from pathlib import Path
import re
import shutil
import subprocess

import py7zr
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from fetch_dense_weights import fetch


ROOT = 'https://usmile.at/datasets-authentication/face-db/2013-01/'
ARCHIVES = {
    'mobile': ('lg.7z', 638001340),
    'depth': ('kinect-depth-tif.7z', 336876497),
    'segmented': ('kinect-segmentedfaces-noinitialbackgroundremoved-nosnakes.7z', 129838396),
    'kinect_rgb': ('kinect-color.7z', 2207225400),
}


class HttpArchive(RawIOBase):
    """Seekable archive stream with a cache for sequential decompression."""

    def __init__(self, name, size):
        super().__init__()
        self.url = ROOT + name
        self.size = size
        self.position = 0
        self.cache_start = 0
        self.cache = b''
        self.downloaded = 0
        self.session = requests.Session()
        retries = Retry(total=4, backoff_factor=.4, status_forcelist=(429, 500, 502, 503, 504))
        self.session.mount('https://', HTTPAdapter(max_retries=retries))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        place = (0, self.position, self.size)[whence] + offset
        if place < 0:
            raise ValueError('Cannot seek before the archive')
        self.position = place
        return place

    def read(self, amount=-1):
        if amount < 0:
            amount = self.size - self.position
        amount = min(amount, self.size - self.position)
        if amount <= 0:
            return b''
        pieces = []
        while amount:
            start = self.position - self.cache_start
            if not 0 <= start < len(self.cache):
                end = min(self.size, self.position + max(2 << 20, min(amount, 8 << 20))) - 1
                header = f'bytes={self.position}-{end}'
                reply = self.session.get(self.url, headers={'Range': header, 'Accept-Encoding': 'identity'}, timeout=40)
                expected = f'bytes {self.position}-{end}/{self.size}'
                if reply.status_code != 206 or reply.headers.get('Content-Range') != expected:
                    raise ValueError(f'Unexpected response to archive range {header}: {reply.status_code}')
                self.cache = reply.content
                if len(self.cache) != end - self.position + 1:
                    raise ValueError('Archive range has the wrong byte count')
                self.cache_start = self.position
                self.downloaded += len(self.cache)
                start = 0
            count = min(len(self.cache) - start, amount)
            pieces.append(self.cache[start:start + count])
            self.position += count
            amount -= count
        return b''.join(pieces)

    def close(self):
        self.session.close()
        super().close()


def content(name, root):
    archive_name, size = ARCHIVES[name]
    with HttpArchive(archive_name, size) as remote, py7zr.SevenZipFile(remote) as archive:
        files = [entry for entry in archive.list() if entry.is_file]
        entries = [entry.filename for entry in files]
        blocks = sum(entry.compressed is not None for entry in files)
        print(name, 'packed stream starts', blocks, 'files', len(entries), 'range bytes', remote.downloaded)
        (root / f'{name}-archive-index.json').write_text(json.dumps(entries, indent=2) + '\n')
        print(*entries[:8], sep='\n')


def local_archive(name, root):
    archive_name, size = ARCHIVES[name]
    path = root / archive_name
    if path.is_file() and path.stat().st_size == size:
        return path
    folder = root / (archive_name + '.chunks')
    folder.mkdir(exist_ok=True)
    chunk = 16 << 20
    tasks = [(ROOT + archive_name, start, min(start + chunk, size) - 1, size, folder / f'{start:012d}.bin')
             for start in range(0, size, chunk)]
    with ThreadPoolExecutor(12) as pool:
        for i, result in enumerate(as_completed([pool.submit(fetch, task) for task in tasks]), 1):
            result.result()
            if i % 5 == 0 or i == len(tasks):
                print(f'{name} archive: {i}/{len(tasks)} ranges', flush=True)
    temporary = path.with_suffix('.assembling')
    with temporary.open('wb') as target:
        for *_, part in tasks:
            with part.open('rb') as source:
                shutil.copyfileobj(source, target, 2 << 20)
    temporary.replace(path)
    return path


def extract(name, root, subjects, capture, sevenzip, requested_angles=None):
    """Extract a fixed neutral sweep and its independent frontal RGB-D reference."""
    angles = {'0.0', '22.5', '-22.5', '45.0', '-45.0'} if name == 'mobile' else {'0.0'}
    if requested_angles is not None:
        angles = {f'{angle:.1f}' for angle in requested_angles}
    suffixes = {'mobile': {'left.jpg'}, 'depth': {'depth.tif'}, 'kinect_rgb': {'color.png'},
                'segmented': {'segmented_face_color.png', 'segmented_face_depth.tif'}}
    archive_name, size = ARCHIVES[name]
    members = json.loads((root / f'{name}-archive-index.json').read_text())
    selected = []
    for member in members:
        filename = Path(member).name
        match = re.fullmatch(r'(-?\d+\.\d)_(\d+)_(\d+)_(.+)', filename)
        if match is None:
            continue
        angle, subject, take, suffix = match.groups()
        if angle in angles and int(subject) in subjects and int(take) == capture and suffix in suffixes[name]:
            selected.append(member)
    expected = len(subjects) * len(angles) * len(suffixes[name])
    if len(selected) != expected:
        raise ValueError(f'{name} has {len(selected)} of {expected} required members')
    destination = root / 'source'
    if all((destination / entry).is_file() and (destination / entry).stat().st_size > 0 for entry in selected):
        print(f'{name} already has {len(selected)} capture files')
        return
    if sevenzip:
        path = local_archive(name, root)
        subprocess.run([str(sevenzip.resolve()), 'x', str(path.resolve()), '-y', '-aoa',
                        '-o' + str(destination.resolve()), *selected], check=True)
        print(f'{name}: extracted {len(selected)} files from the complete archive')
    else:
        with HttpArchive(archive_name, size) as remote, py7zr.SevenZipFile(remote) as archive:
            archive.extract(path=destination, targets=selected)
            print(f'{name}: extracted {len(selected)} files after reading {remote.downloaded} compressed bytes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', choices=ARCHIVES, required=True)
    parser.add_argument('--output', type=Path, default=Path('research-data/pan-shot'))
    parser.add_argument('--subjects', nargs='+', type=int)
    parser.add_argument('--capture', type=int, default=0)
    parser.add_argument('--angles', nargs='+', type=float, help='Override the default extraction angles')
    parser.add_argument('--sevenzip', type=Path, help='Use a local 7zr executable for BCJ2 archives')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.subjects:
        extract(args.archive, args.output, set(args.subjects), args.capture, args.sevenzip, args.angles)
    else:
        content(args.archive, args.output)


if __name__ == '__main__':
    main()

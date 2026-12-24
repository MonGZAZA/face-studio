"""Fetch and hash-check the larger Windows wheels when full transfers stall."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

from fetch_dense_weights import fetch


def get_wheel(item):
    name, version = item
    with urlopen(f'https://pypi.org/pypi/{name}/{version}/json', timeout=30) as response:
        release = json.load(response)
    matches = [file for file in release['urls'] if file['filename'].endswith('cp311-cp311-win_amd64.whl')]
    if len(matches) != 1:
        raise RuntimeError(f'Expected one CPython 3.11 x64 Windows wheel for {name}, found {len(matches)}')
    wheel = matches[0]
    folder = Path('research-data/dense-wheels')
    parts = folder / (wheel['filename'] + '.parts')
    parts.mkdir(parents=True, exist_ok=True)
    size = wheel['size']
    chunk = 2 * 1024 * 1024
    tasks = [(wheel['url'], offset, min(offset + chunk, size) - 1, size, parts / f'{offset:012d}.bin')
             for offset in range(0, size, chunk)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, tasks))
    target = folder / wheel['filename']
    with target.open('wb') as output:
        for _, _, _, _, source in tasks:
            with source.open('rb') as handle:
                copyfileobj(handle, output)
    with target.open('rb') as handle:
        if file_digest(handle, 'sha256').hexdigest() != wheel['digests']['sha256']:
            raise ValueError(f'Wheel digest mismatch: {wheel["filename"]}')
    print(f'Verified {target}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=('open3d', 'pycolmap'), nargs='+', default=['open3d', 'pycolmap'])
    versions = {'open3d': '0.19.0', 'pycolmap': '3.11.1'}
    options = parser.parse_args()
    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(get_wheel, [(name, versions[name]) for name in options.only]))

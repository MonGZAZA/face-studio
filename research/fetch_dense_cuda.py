"""Assemble a workspace-local NVIDIA CUDA toolkit for the Windows extension build."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from io import RawIOBase
import json
from pathlib import Path
from shutil import copyfileobj
import urllib.request
from zipfile import ZipFile

from fetch_dense_weights import fetch


class RemoteZip(RawIOBase):
    """Seek within an NVIDIA archive without fetching its bundled GPU DLLs."""
    def __init__(self, url, size, folder):
        self.url, self.size, self.folder = url, size, folder
        self.position = 0
        self.block = 256 * 1024
        folder.mkdir(exist_ok=True)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = (0, self.position, self.size)[whence] + offset
        if position < 0:
            raise ValueError('Negative archive offset')
        self.position = position
        return position

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.position + size, self.size)
        blocks = []
        while self.position < end:
            start = self.position // self.block * self.block
            stop = min(start + self.block, self.size)
            path = self.folder / f'{start:012d}.bin'
            fetch((self.url, start, stop - 1, self.size, path))
            take = min(end, stop)
            blocks.append(path.read_bytes()[self.position - start:take - start])
            self.position = take
        return b''.join(blocks)


def extract(zipped, target, headers_only=False):
    count = 0
    for member in zipped.infolist():
        parts = Path(member.filename).parts[1:]
        if not parts or member.is_dir() or (headers_only and parts[0] != 'include'):
            continue
        file = target.joinpath(*parts).resolve()
        if not file.is_relative_to(target):
            raise ValueError(f'Archive member outside toolkit: {member.filename}')
        file.parent.mkdir(parents=True, exist_ok=True)
        with zipped.open(member) as handle, file.open('wb') as output:
            copyfileobj(handle, output)
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headers-only', action='store_true')
    args = parser.parse_args()
    release = '12.8.1'
    origin = 'https://developer.download.nvidia.com/compute/cuda/redist/'
    with urllib.request.urlopen(origin + f'redistrib_{release}.json', timeout=30) as response:
        manifest = json.load(response)
    target = Path('research-data/dense-cuda').resolve()
    target.mkdir(parents=True, exist_ok=True)
    if args.headers_only:
        def install_headers(package):
            entry = manifest[package]['windows-x86_64']
            with RemoteZip(origin + entry['relative_path'], int(entry['size']), target / f'{package}-headers') as remote:
                with ZipFile(remote) as archive:
                    count = extract(archive, target, headers_only=True)
            if not count:
                raise RuntimeError(f'{package} has no include files')
            print(f'{package}: {count} headers extracted with ZIP CRC verification', flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(install_headers, ('libcusparse', 'libcublas', 'libcusolver', 'libcurand')))
        return
    packages = ('cuda_nvcc', 'cuda_cudart', 'cuda_cccl')
    chunk = 4 * 1024 * 1024
    for package in packages:
        entry = manifest[package]['windows-x86_64']
        url = origin + entry['relative_path']
        size = int(entry['size'])
        folder = target / f'{package}-ranges'
        folder.mkdir(exist_ok=True)
        tasks = [(url, offset, min(offset + chunk, size) - 1, size, folder / f'{offset:012d}.bin')
                 for offset in range(0, size, chunk)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, tasks))
        archive = target / f'{package}-verified.zip'
        with archive.open('wb') as output:
            for _, _, _, _, source in tasks:
                with source.open('rb') as handle:
                    copyfileobj(handle, output)
        with archive.open('rb') as handle:
            if file_digest(handle, 'sha256').hexdigest() != entry['sha256']:
                raise ValueError(f'NVIDIA archive hash mismatch for {package}')
        with ZipFile(archive) as zipped:
            extract(zipped, target)
        print(f'{package} verified and extracted', flush=True)
    (target / 'toolkit.json').write_text(json.dumps({p: manifest[p]['windows-x86_64'] for p in packages}, indent=2) + '\n')


if __name__ == '__main__':
    main()

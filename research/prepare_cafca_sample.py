"""Stage neutral five-view sets from the published Cafca sample ZIP."""
import argparse
from collections import OrderedDict
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import requests


URL = 'https://dataset.ait.ethz.ch/downloads/cafca_v2/mini_sample_dataset.zip'


class RemoteZip(io.RawIOBase):
    """Read only ZIP entries needed by the neutral five-view experiment."""
    def __init__(self, url):
        self.url = url
        self.position = 0
        self.blocks = OrderedDict()
        self.session = requests.Session()
        response = self.session.head(url, timeout=30)
        response.raise_for_status()
        self.length = int(response.headers['Content-Length'])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.length)[whence] + offset
        return self.position

    def read(self, count=-1):
        remaining = max(0, self.length - self.position)
        count = remaining if count < 0 else min(remaining, count)
        out = []
        while count > 0:
            block_size = 512 * 1024
            start = self.position // block_size * block_size
            end = min(self.length, start + block_size) - 1
            if start not in self.blocks:
                with self.session.get(self.url, headers={'Range': f'bytes={start}-{end}'}, timeout=35, stream=True) as response:
                    if (response.status_code != 206
                            or response.headers.get('Content-Range') != f'bytes {start}-{end}/{self.length}'):
                        raise IOError('The Cafca server did not return the requested ZIP byte range')
                    self.blocks[start] = response.content
                if len(self.blocks[start]) != end - start + 1:
                    raise IOError('Truncated Cafca byte range')
                if len(self.blocks) > 16:
                    self.blocks.popitem(last=False)
            block = self.blocks[start]
            self.blocks.move_to_end(start)
            offset = self.position - start
            result = block[offset:offset + count]
            out.append(result)
            self.position += len(result)
            count -= len(result)
        return b''.join(out)


def camera_yaw(record):
    camera = np.asarray(record['cam2world'])
    # Cafca's neutral faces look toward the positive-z side of the stage.
    return float(np.rad2deg(np.arctan2(camera[0, 3], camera[2, 3])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    args = parser.parse_args()
    output = args.data / 'cafca-sample'
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with RemoteZip(URL) as remote, remote.session, zipfile.ZipFile(remote) as archive:
        names = set(archive.namelist())
        pattern = re.compile(r'((?:.*/)?([0-9]{5}))/00000_000/cameras_json/(C[0-9]{2})[.]json$')
        subjects = {}
        for name in sorted(names):
            matched = pattern.fullmatch(name)
            if matched:
                prefix, identity, camera = matched.groups()
                subjects.setdefault((prefix, identity), {})[camera] = name
        for subject, ((prefix, identity), cameras) in enumerate(subjects.items()):
            records = {label: json.loads(archive.read(path)) for label, path in cameras.items()}
            angles = {label: camera_yaw(record) for label, record in records.items()}
            selected = []
            for target in (0, 35, -35, 60, -60):
                selected.append(min(set(cameras) - set(selected), key=lambda label: (abs(angles[label] - target), label)))
            case = output / 'captures' / str(subject)
            case.mkdir(parents=True, exist_ok=True)
            views = []
            for view, camera in enumerate(selected):
                name = f'{prefix}/00000_000/color_image/{camera}.png'
                source = archive.read(name)
                (case / f'{view}.png').write_bytes(source)
                views.append({'source': name, 'sha256': sha256(source).hexdigest(), 'yaw': angles[camera]})
            mesh_name = f'{prefix}/flame_2023_000/eval_100/mesh/frame_00000.obj'
            mesh = archive.read(mesh_name)
            (case / 'vhap-reference.obj').write_bytes(mesh)
            rows.append({'subject': subject, 'source_identity': identity, 'photos': views,
                         'vhap_reference_sha256': sha256(mesh).hexdigest()})
            print(f'Cafca neutral subject {identity}: {[round(view["yaw"], 1) for view in views]}', flush=True)
    if not rows:
        raise ValueError('No neutral five-view captures were found in the Cafca archive')
    (output / 'input-manifest.json').write_text(json.dumps({'dataset': 'Cafca synthetic sample', 'source': URL,
                                                           'rows': rows}, indent=2) + '\n')


if __name__ == '__main__':
    main()

"""Resume official model downloads in independently verifiable byte ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import subprocess


WEIGHTS = {
    'vggt_weights.pt': ('https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt?download=true', 5026874952),
    'uv.ckpt': ('https://huggingface.co/SimonGiebenhain/Pixel3dmm/resolve/main/uv.ckpt?download=true', 2246794577),
    'fusion_net.pth': ('https://cloud.tsinghua.edu.cn/f/a76f042852bb4191bf2f/?dl=1', 1430579542),
}
PUBLISHED_SHA256 = {
    'vggt_weights.pt': 'd15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0',
    'uv.ckpt': 'dff9d73feec47914b704759f57ebffb8c58d2aef550b426013fe31eae21707b8',
    'realdenseface-vits.pth': '9644fb9c7b7b8b5b6ca0d06fdebae418c154f1f4224a1ef5298777cc399ea15c',
    'realdenseface-facebox.pth': '3fde8561f059dd60d876021cbd2f67d955d5e02f24c25b297913a4115e433b4d',
    'realdenseface-flame-assets.npz': '922cb76f3afef0c2e9801a63991de269a98e6b67b1728232493f851589151dd3',
}
PARSER_WEIGHTS = {
    'face_parsing.farl.celebm.main_ema_181500_jit.pt': (
        'https://github.com/FacePerceiver/facer/releases/download/models-v1/face_parsing.farl.celebm.main_ema_181500_jit.pt',
        646629586,
    ),
}
REALDENSEFACE = 'https://huggingface.co/LinzhouLi/RealDenseFace/resolve/main/weights'
REALDENSEFACE_WEIGHTS = {
    'realdenseface-vits.pth': (f'{REALDENSEFACE}/realdenseface/vits.pth?download=true', 274435137),
    'realdenseface-facebox.pth': (f'{REALDENSEFACE}/facebox/face_box.pth?download=true', 4176879),
    'realdenseface-flame-assets.npz': (f'{REALDENSEFACE}/flame/flame_assets.npz?download=true', 379832),
}


def fetch(task):
    url, start, end, size, path = task
    if path.is_file() and path.stat().st_size == end - start + 1:
        return
    temporary = path.with_suffix('.partial')
    header = path.with_suffix('.headers')
    fragment = path.with_suffix('.fragment')
    # Keep verified partial data if an upstream transfer times out mid-chunk.
    desired = end - start + 1

    def save_fragment():
        present = temporary.stat().st_size if temporary.exists() else 0
        expected = f'content-range: bytes {start + present}-{end}/{size}'
        length = fragment.stat().st_size if fragment.exists() else 0
        if (header.exists() and expected in header.read_text(encoding='latin-1').lower().splitlines()
                and 0 < length <= desired - present):
            with temporary.open('ab') as output, fragment.open('rb') as source:
                shutil.copyfileobj(source, output, 1024 * 1024)
            fragment.unlink()

    save_fragment()
    for _ in range(10):
        present = temporary.stat().st_size if temporary.exists() else 0
        if present == desired:
            break
        if present > desired:
            raise ValueError(f'Oversized partial range {temporary}')
        offset = start + present
        fragment.unlink(missing_ok=True)
        header.unlink(missing_ok=True)
        subprocess.run(['curl.exe', '-fLsS', '--connect-timeout', '15', '--max-time', '70',
                        '-r', f'{offset}-{end}', '-D', str(header), '-o', str(fragment), url], check=False)
        save_fragment()
    if not temporary.exists() or temporary.stat().st_size != desired:
        raise RuntimeError(f'Incomplete range {start}-{end} for {path.name}')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('research-data/dense-weights'))
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--chunk-mib', type=int, default=32)
    sources = {**WEIGHTS, **PARSER_WEIGHTS, **REALDENSEFACE_WEIGHTS}
    parser.add_argument('--only', choices=tuple(sources), nargs='+', default=tuple(WEIGHTS))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    chunk = args.chunk_mib * 1024 * 1024
    plans = {}
    for name, (url, size) in sources.items():
        if name not in args.only:
            continue
        target = args.directory / name
        if target.is_file() and target.stat().st_size == size:
            continue
        folder = args.directory / f'{name}.chunks'
        folder.mkdir(exist_ok=True)
        plans[name] = [(url, start, min(start + chunk, size) - 1, size, folder / f'{start:012d}.bin')
                       for start in range(0, size, chunk)]
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {name: [pool.submit(fetch, task) for task in tasks] for name, tasks in plans.items()}
        for name, tasks in plans.items():
            try:
                for i, future in enumerate(jobs[name], 1):
                    future.result()
                    if i % 4 == 0 or i == len(tasks):
                        print(f'{name}: {i}/{len(tasks)} chunks verified', flush=True)
            except (RuntimeError, subprocess.CalledProcessError) as error:
                errors.append(f'{name}: {error}')
                continue
            pending = args.directory / f'{name}.assembling'
            with pending.open('wb') as target:
                for _, _, _, _, path in tasks:
                    with path.open('rb') as source:
                        shutil.copyfileobj(source, target, 1024 * 1024)
            pending.replace(args.directory / name)
    report = {}
    for name, (_, expected) in sources.items():
        path = args.directory / name
        if path.is_file() and path.stat().st_size == expected:
            with path.open('rb') as handle:
                report[name] = {'bytes': expected, 'sha256': file_digest(handle, 'sha256').hexdigest()}
            if name in PUBLISHED_SHA256 and report[name]['sha256'] != PUBLISHED_SHA256[name]:
                raise ValueError(f'Checkpoint does not match the publisher SHA-256: {name}')
            (args.directory / f'{name}.verified.json').write_text(json.dumps(report[name], indent=2) + '\n')
    if errors:
        raise RuntimeError('\n'.join(errors))


if __name__ == '__main__':
    main()

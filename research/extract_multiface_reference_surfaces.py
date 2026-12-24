"""Extract the synchronized neutral tracked mesh for each Multiface holdout row."""
from __future__ import annotations

import json
import tarfile
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TAKE = 'E001_Neutral_Eyes_Open'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='multiface-holdout')
    args = parser.parse_args()
    data = ROOT / 'research-data' / args.dataset
    if not data.is_dir():
        raise FileNotFoundError(data)
    manifest = json.loads((data / 'input-manifest.json').read_text())
    output = data / 'reference-surfaces'
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in manifest['rows']:
        identity = row['identity']
        frame = row['photos'][0]['frame']
        archive_path = data / 'sources' / identity / f'tracked_mesh--{TAKE}.tar'
        if not archive_path.exists():
            raise FileNotFoundError(archive_path)
        with tarfile.open(archive_path) as archive:
            matches = [member for member in archive.getmembers()
                       if Path(member.name).suffix.lower() == '.obj' and Path(member.name).stem == frame]
            if len(matches) != 1:
                raise ValueError(f'{identity}: expected one OBJ for frame {frame}, found {len(matches)}')
            target = output / f'{row["subject"]}.obj'
            with archive.extractfile(matches[0]) as source, target.open('wb') as destination:
                if source is None:
                    raise ValueError(f'Unable to extract {matches[0].name}')
                destination.write(source.read())
            rows.append({'subject': row['subject'], 'identity': identity, 'frame': frame,
                         'archive_member': matches[0].name, 'path': str(target.relative_to(ROOT))})
    (output / 'manifest.json').write_text(json.dumps({'dataset': 'Multiface holdout tracked neutral surfaces', 'rows': rows}, indent=2) + '\n')
    print(json.dumps({'dataset': args.dataset, 'subjects': len(rows), 'output': str(output)}, indent=2))


if __name__ == '__main__':
    main()

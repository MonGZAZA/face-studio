"""Exploratory UVFaceFusion/VGGTFace surface diagnostic on Multiface scans."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np

from score_dense_surface_ast import best_rigid_icp, chamfer, normalize, read_obj, read_ply, sample


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='multiface-holdout')
    args = parser.parse_args()
    dataset = DATA / args.dataset
    if not dataset.is_dir():
        raise FileNotFoundError(dataset)
    manifest = json.loads((dataset / 'input-manifest.json').read_text())
    requested_subjects = [int(row['subject']) for row in manifest['rows']]
    subjects = [subject for subject in requested_subjects if all(
        (DATA / 'dense-benchmark' / label / f'{args.dataset}-all' / 'subjects' / str(subject) / 'result.ply').exists()
        for label in ('uvfacefusion', 'vggtface'))]
    rows = []
    for subject in subjects:
        reference_path = dataset / 'reference-surfaces' / f'{subject}.obj'
        target = sample(read_obj(reference_path), 12000, 7000 + subject)
        record = {'subject': subject}
        for label in ('uvfacefusion', 'vggtface'):
            result = DATA / 'dense-benchmark' / label / f'{args.dataset}-all' / 'subjects' / str(subject) / 'result.ply'
            source = sample(read_ply(result), 12000, 8000 + subject)
            source, scale = normalize(source, target)
            aligned, _ = best_rigid_icp(source, target)
            # Multiface tracked meshes are already in millimetres; the model
            # output is only isotropically normalized to that metric frame.
            record[label] = {'scale': float(scale), **chamfer(aligned, target, unit_to_mm=1.0)}
        rows.append(record)
    output = {'dataset': f'{args.dataset} real-photo held-out-camera neutral tracked surfaces', 'protocol': '12k-point samples; isotropic scale normalization; trimmed rigid ICP; symmetric point Chamfer; diagnostic only', 'requested_subjects': requested_subjects, 'subjects': len(rows), 'missing_common_outputs': sorted(set(requested_subjects) - set(subjects)), 'rows': rows}
    for label in ('uvfacefusion', 'vggtface'):
        vals = [row[label] for row in rows]
        output[label] = {'subjects': len(vals), 'mean_chamfer_l1_mm': float(np.mean([x['chamfer_l1_mm'] for x in vals])), 'median_chamfer_l1_mm': float(np.median([x['chamfer_l1_mm'] for x in vals])), 'p90_chamfer_l1_mm': float(np.quantile([x['chamfer_l1_mm'] for x in vals], .9)), 'mean_chamfer_l2_mm': float(np.mean([x['chamfer_l2_mm'] for x in vals]))}
    destination = DATA / 'dense-benchmark' / f'{args.dataset}-surface-diagnostic.json'
    destination.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({key: output[key] for key in ('dataset', 'subjects', 'uvfacefusion', 'vggtface')}, indent=2))


if __name__ == '__main__':
    main()

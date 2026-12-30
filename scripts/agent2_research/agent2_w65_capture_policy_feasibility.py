"""Metadata-only audit of existing RDF-232 five-view trajectory artifacts."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'


def inspect_json(path: Path):
    if not path.is_file():
        return {'exists': False, 'path': str(path)}
    data = json.loads(path.read_text())
    return {'exists': True, 'path': str(path), 'bytes': path.stat().st_size, 'data': data}


def main():
    started = time.time()
    data_dir = ROOT / 'agent2_wave5_rdf232_data'
    result_path = OUT / 'agent2_wave5_rdf232_condition_sweep_result.json'
    replay_path = OUT / 'agent2_wave5_rdf232_condition_fuseshape_output.json'
    manifest_path = data_dir / 'manifest.json'
    paths_path = data_dir / 'trajectory_paths.json'
    checks = {name: inspect_json(path) for name, path in {
        'condition_result': result_path, 'fuseshape_replay': replay_path,
        'manifest': manifest_path, 'trajectory_paths': paths_path,
    }.items()}
    missing = [k for k, v in checks.items() if not v['exists']]
    report = {
        'campaign': 'agent2_face_studio_3d_accuracy',
        'experiment': 'agent2_w65_capture_policy_feasibility',
        'scope': 'metadata and selected-frame file existence only; no source image contents read; no downloads',
        'checks': {k: {x: y for x, y in v.items() if x != 'data'} for k, v in checks.items()},
        'gpuName': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'status': 'infeasible_missing_artifacts' if missing else 'artifacts_present_validate_rows',
        'missing': missing,
        'runtimeSec': round(time.time() - started, 3),
    }
    if not missing:
        result = checks['condition_result']['data']
        diagnostics = result.get('frameDiagnostics', [])
        subjects = [int(r['subject']) for r in diagnostics]
        policies = ('uniformT', 'detT', 'conditionT')
        invalid = []
        lengths = {p: [] for p in policies}
        for row in diagnostics:
            for policy in policies:
                frame_ids = row.get(policy)
                if not isinstance(frame_ids, list) or len(frame_ids) != 5 or any(int(x) < 0 or int(x) >= 30 for x in frame_ids):
                    invalid.append({'subject': row.get('subject'), 'policy': policy, 'frames': frame_ids})
                elif policy in lengths:
                    lengths[policy].append(len(frame_ids))
        trajectories = checks['trajectory_paths']['data']
        manifest = checks['manifest']['data']
        files_checked = 0
        missing_selected_files = []
        manifest_rows = {int(r['subject']): r for r in manifest.get('rows', [])}
        for row in diagnostics:
            sid = int(row['subject'])
            ids = trajectories.get(str(sid), [])
            source = manifest_rows.get(sid, {})
            photos = {int(p.get('view', -1)): p for p in source.get('photos', [])}
            for policy in policies:
                for t in row.get(policy, []):
                    view = int(ids[int(t)]) if int(t) < len(ids) else -1
                    files_checked += 1
                    image_path = data_dir / 'captures' / str(sid) / f'{view}.png'
                    if view not in photos or not image_path.is_file():
                        missing_selected_files.append({'subject': sid, 'frame': int(t), 'view': view})
        report.update({
            'subjects': len(subjects), 'uniqueSubjects': len(set(subjects)),
            'diagnosticSubjectCount': len(diagnostics), 'manifestSubjectCount': len(manifest_rows),
            'trajectoryCount': len(trajectories), 'selectedFramePolicies': list(policies),
            'selectedFrameListLengths': {p: sorted(set(v)) for p, v in lengths.items()},
            'invalidSelections': invalid[:20], 'invalidSelectionCount': len(invalid),
            'selectedFilesChecked': files_checked, 'missingSelectedFiles': missing_selected_files[:20],
            'missingSelectedFileCount': len(missing_selected_files),
            'status': 'feasible_for_bounded_selector_experiment'
                if len(subjects) == 232 and len(set(subjects)) == 232 and not invalid and not missing_selected_files
                else 'infeasible_or_integrity_mismatch',
        })
    target = OUT / 'agent2_w65_capture_policy_feasibility_result.json'
    target.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()

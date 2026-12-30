from pathlib import Path

src = Path(__file__).with_name('agent2_w81_cross_view_epipolar_landmark_denoising.py').read_text()
src = src.replace('W81', 'W82')
src = src.replace('agent2_w81_cross_view_epipolar_landmark_denoising', 'agent2_w82_distinct_source_epipolar_denoising')
src = src.replace('agent2_w82_cross_view_epipolar_landmark_denoising', 'agent2_w82_distinct_source_epipolar_denoising')

selector = '''
def source_diverse_indices(frames):
    groups = {}
    for idx, frame in enumerate(frames):
        t = int(frame['t'])
        scale = 0.90 + 0.20 * (0.5 + 0.5 * math.sin(2 * math.pi * (t / 29.0) + 0.4))
        penalty = 3.0 * int(t in (5, 6, 17, 18, 26)) + 2.0 * int(t in (10, 11, 24))
        score = abs(scale - 1.0) + penalty
        groups.setdefault(int(frame['sourceView']), []).append((score, idx))
    if len(groups) < 5:
        raise RuntimeError(f'W82 has only {len(groups)} detected distinct source photos; five are required.')
    representatives = []
    for source_id, candidates in groups.items():
        _, idx = min(candidates)
        representatives.append((float(frames[idx]['yaw']), int(source_id), idx))
    representatives.sort(key=lambda row: row[0])
    positions = np.rint(np.linspace(0, len(representatives) - 1, 5)).astype(int)
    chosen = [representatives[int(k)][2] for k in positions]
    source_ids = [int(frames[k]['sourceView']) for k in chosen]
    if len(set(source_ids)) != 5:
        raise RuntimeError(f'W82 selector failed to choose five distinct source photos: {source_ids}')
    return sorted(chosen)


'''
src = src.replace('def sampson_distance(F, p1, p2):\n', selector + 'def sampson_distance(F, p1, p2):\n')
src = src.replace('selected = uniform_indices(frames)', 'selected = source_diverse_indices(frames)')
src = src.replace("'selectedSourceViewIdsForAuditOnly': [frames[i]['sourceView'] for i in selected],", "'selectedSourceViewIdsForAuditOnly': [frames[i]['sourceView'] for i in selected],\n                         'selectedDistinctSourceCount': len(set(frames[i]['sourceView'] for i in selected)),")
src = src.replace("'selectedRgbViewCountPerFusion': 5,", "'selectedRgbViewCountPerFusion': 5,\n        'selectionRule': 'one cleanest detected trajectory instance per source photo, then five evenly spaced yaw quantiles; five distinct source IDs required',")
src = src.replace("'sourceFrameDuplicatesAudited': True", "'sourceFrameDuplicatesAudited': True, 'fiveDistinctSourcePhotosPerFusion': True")
out = Path(__file__).with_name('agent2_w82_distinct_source_epipolar_denoising.py')
out.write_text(src)

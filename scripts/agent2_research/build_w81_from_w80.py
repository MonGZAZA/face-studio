from pathlib import Path

src = Path(__file__).with_name('agent2_w80_flip_equivariant_landmark_tta.py').read_text()
src = src.replace('W80: test topology-verified horizontal-flip landmark TTA.',
                  'W81: test robust five-view epipolar landmark denoising.')
src = src.replace('agent2_w80_flip_equivariant_landmark_tta', 'agent2_w81_cross_view_epipolar_landmark_denoising')
src = src.replace('W80', 'W81')
src = src.replace('flipTta', 'epipolar').replace('flip_tta', 'epipolar')
src = src.replace("    mirror_path = OUT / 'agent2_w80_mirror_map_feasibility_result.json'\n    mirror_data = json.loads(mirror_path.read_text())\n    if not mirror_data.get('pass'):\n        raise RuntimeError('W81 exact mirror-map preflight did not pass.')\n    mirror_perm = np.asarray(mirror_data['permutation'], dtype=np.int64)\n    if mirror_perm.shape != (468,) or not np.array_equal(mirror_perm[mirror_perm], np.arange(468)):\n        raise RuntimeError('W81 mirror map is malformed or not involutive.')\n    mirror_rms_mm = float(mirror_data['mirror_residual_rms_mm'])\n", '')

helper = '''
def sampson_distance(F, p1, p2):
    a = np.column_stack([p1, np.ones(len(p1), dtype=np.float64)])
    b = np.column_stack([p2, np.ones(len(p2), dtype=np.float64)])
    Fa = (F @ a.T).T
    Ftb = (F.T @ b.T).T
    numer = np.sum(b * Fa, axis=1)
    denom = Fa[:, 0] ** 2 + Fa[:, 1] ** 2 + Ftb[:, 0] ** 2 + Ftb[:, 1] ** 2
    return np.sqrt(numer ** 2 / np.maximum(denom, 1e-12))


def robust_fundamental(p1, p2):
    method = getattr(cv2, 'USAC_MAGSAC', cv2.FM_RANSAC)
    try:
        F, mask = cv2.findFundamentalMat(p1.astype(np.float64), p2.astype(np.float64),
                                         method, 2.0, 0.999, 10000)
    except (TypeError, cv2.error):
        F, mask = cv2.findFundamentalMat(p1.astype(np.float32), p2.astype(np.float32),
                                         cv2.FM_RANSAC, 2.0, 0.999, 10000)
    if F is None or F.size < 9:
        return None, None
    F = np.asarray(F, dtype=np.float64).reshape(-1, 3, 3)[0]
    if not np.isfinite(F).all() or np.linalg.matrix_rank(F) < 2:
        return None, None
    return F, np.asarray(mask).reshape(-1).astype(bool) if mask is not None else None


'''
src = src.replace('def main():\n', helper + 'def main():\n')
src = src.replace('    started = time.time()\n    gpu = require_l4()\n', '    started = time.time()\n    cv2.setRNGSeed(SEED)\n    gpu = require_l4()\n')
src = src.replace('    payload, support = [], []\n', '    payload, support = [], []\n    epipolar_pair_records = []\n')

start = src.index('        epipolar_rows = []')
end = src.index('        views = lambda rows:', start)
block = '''        xyz = np.stack(raw_rows, axis=0).astype(np.float32)
        xy = xyz[:, :, :2].astype(np.float64)
        epipolar_rows = xyz.copy()
        pair_records = []
        correction_sum = np.zeros_like(xy)
        correction_weight = np.zeros(xy.shape[:2], dtype=np.float64)
        all_ids = np.arange(468)
        train_ids = all_ids[::2]
        test_ids = all_ids[1::2]
        pair_rng = np.random.default_rng(SEED + sid * 17)
        for a in range(5):
            for b in range(a + 1, 5):
                F_hold, mask = robust_fundamental(xy[a, train_ids], xy[b, train_ids])
                if F_hold is None:
                    pair_records.append({'a': a, 'b': b, 'fit': False})
                    continue
                actual = sampson_distance(F_hold, xy[a, test_ids], xy[b, test_ids])
                shuffle_idx = pair_rng.permutation(len(train_ids))
                F_null, _ = robust_fundamental(xy[a, train_ids], xy[b, train_ids[shuffle_idx]])
                if F_null is None:
                    null_med = float('inf')
                else:
                    null_idx = pair_rng.permutation(len(test_ids))
                    null = sampson_distance(F_null, xy[a, test_ids], xy[b, test_ids[null_idx]])
                    null_med = float(np.median(null))
                inlier_fraction = float(mask.mean()) if mask is not None and len(mask) == len(train_ids) else 0.0
                actual_med = float(np.median(actual))
                stable = bool(inlier_fraction >= 0.20 and actual_med < null_med)
                pair_records.append({'a': a, 'b': b, 'fit': True,
                                     'heldoutMedianSampsonPx': actual_med,
                                     'shuffledMedianSampsonPx': null_med,
                                     'inlierFraction': inlier_fraction,
                                     'heldoutBeatsShuffled': bool(actual_med < null_med),
                                     'usable': stable})
                if not stable:
                    continue
                F, full_mask = robust_fundamental(xy[a], xy[b])
                if F is None:
                    continue
                pa = np.column_stack([xy[a], np.ones(468)])
                pb = np.column_stack([xy[b], np.ones(468)])
                line_a = (F.T @ pb.T).T
                line_b = (F @ pa.T).T
                numer = np.sum(pb * (F @ pa.T).T, axis=1)
                da = (numer / np.maximum(np.sum(line_a[:, :2] ** 2, axis=1), 1e-8))[:, None] * line_a[:, :2]
                db = (numer / np.maximum(np.sum(line_b[:, :2] ** 2, axis=1), 1e-8))[:, None] * line_b[:, :2]
                for d in (da, db):
                    norm = np.linalg.norm(d, axis=1)
                    d *= np.minimum(1.0, 3.0 / np.maximum(norm, 1e-8))[:, None]
                correction_sum[a] -= 0.25 * da
                correction_sum[b] -= 0.25 * db
                correction_weight[a] += 1.0
                correction_weight[b] += 1.0
        good_pairs = sum(int(r.get('usable', False)) for r in pair_records)
        pair_total = len(pair_records)
        for view_ix in range(5):
            if correction_weight[view_ix].max() > 0:
                epipolar_rows[view_ix, :, :2] += (correction_sum[view_ix] /
                    np.maximum(correction_weight[view_ix, :, None], 1.0)).astype(np.float32)
        epipolar_pair_records.append({'subject': sid, 'pairs': pair_records,
                                      'usablePairs': good_pairs, 'totalPairs': pair_total})
        epipolar_rows = [x.astype(np.float32) for x in epipolar_rows]
'''
src = src[:start] + block + src[end:]

src = src.replace("'epipolar': views(epipolar_rows)})", "'epipolar': views(epipolar_rows)})")
src = src.replace("'flipTtaFullFrames': epipolar_full_frames, 'flipTtaSelectedFrames': 5", "'usableEpipolarPairs': good_pairs, 'totalEpipolarPairs': pair_total")
src = src.replace("'flipTtaFullFrames': epipolar_full_frames", "'usableEpipolarPairs': good_pairs")
src = src.replace("tta_full_frames = sum(x['epipolarFullFrames'] for x in support)\n    tta_total_frames = sum(x['epipolarSelectedFrames'] for x in support)", "epipolar_pairs_usable = sum(x['usableEpipolarPairs'] for x in support)\n    epipolar_pairs_total = sum(x['totalEpipolarPairs'] for x in support)")
src = src.replace("'epipolarDetectionCoverageAtLeast95Percent': tta_full_frames / tta_total_frames >= 0.95,", "'epipolarPairCoverageAtLeast95Percent': epipolar_pairs_usable / epipolar_pairs_total >= 0.95,")
src = src.replace("'epipolarFullDetectionCoverage': {'framesWithFlipDetection': tta_full_frames, 'selectedFrames': tta_total_frames, 'fraction': tta_full_frames / tta_total_frames},", "'epipolarPairFitCoverage': {'usablePairs': epipolar_pairs_usable, 'totalPairs': epipolar_pairs_total, 'fraction': epipolar_pairs_usable / epipolar_pairs_total},\n        'epipolarDiagnostics': epipolar_pair_records,")
src = src.replace("'mirrorMapRmsMm': mirror_rms_mm,", '')
src = src.replace("horizontal-flip TTA averaging original and x-unreflected, topology-remapped MediaPipe 468x3 predictions", "robust cross-view fundamental-matrix correction of corresponding MediaPipe 468x2 landmarks with lambda=0.25 and 3px per-pair displacement cap")
src = src.replace("'flipTtaDetectionCoverageAtLeast95Percent':", "'epipolarPairCoverageAtLeast95Percent':")
src = src.replace("flip TTA detections=", "usable epipolar pairs=")
src = src.replace("'epipolarFullFrames': epipolar_full_frames, 'epipolarSelectedFrames': 5", "'usableEpipolarPairs': good_pairs, 'totalEpipolarPairs': pair_total")
src = src.replace("'epipolarFullFrames':", "'usableEpipolarPairs':")
src = src.replace("'epipolarSelectedFrames':", "'totalEpipolarPairs':")
src = src.replace("sum(x[\"epipolarFullFrames\"] for x in support)", "sum(x[\"usableEpipolarPairs\"] for x in support)")
src = src.replace("sum(x['usableEpipolarPairs'] for x in support)", 'sum(x["usableEpipolarPairs"] for x in support)')
src = src.replace("'usableEpipolarPairs': tta_full_frames, 'totalEpipolarPairs': tta_total_frames", "'usableEpipolarPairs': epipolar_pairs_usable, 'totalEpipolarPairs': epipolar_pairs_total")
src = src.replace("'epipolarPairFitCoverage': {'usablePairs': epipolar_pairs_usable, 'totalPairs': epipolar_pairs_total, 'fraction': epipolar_pairs_usable / epipolar_pairs_total},\n        'shuffledResidualPermutationSeed'", "'epipolarPairFitCoverage': {'usablePairs': epipolar_pairs_usable, 'totalPairs': epipolar_pairs_total, 'fraction': epipolar_pairs_usable / epipolar_pairs_total},\n        'epipolarDiagnostics': epipolar_pair_records,\n        'shuffledResidualPermutationSeed'")
src = src.replace("for m in ('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'epipolar', 'shuffled')", "for m in ('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'epipolar', 'shuffled')")
src = src.replace("W81 exact scan scoring", "W81 exact scan scoring")
src = src.replace("flip TTA", "epipolar correction")
src = src.replace("'mirrorMap': {k: mirror_data[k] for k in ('bijective', 'involution', 'triangle_topology_preserved', 'mirror_residual_rms_mm', 'mirror_residual_max_mm')},", "'epipolarPairFitCoverage': {'usablePairs': epipolar_pairs_usable, 'totalPairs': epipolar_pairs_total, 'fraction': epipolar_pairs_usable / epipolar_pairs_total},")

out = Path(__file__).with_name('agent2_w81_cross_view_epipolar_landmark_denoising.py')
out.write_text(src)

from pathlib import Path

src = Path(__file__).with_name('agent2_w79_multiscale_landmark_tta.py').read_text()
src = src.replace('W79: test three-scale landmark TTA before exact five-view fusion.',
                  'W80: test topology-verified horizontal-flip landmark TTA.')
src = src.replace('agent2_w79_multiscale_landmark_tta', 'agent2_w80_flip_equivariant_landmark_tta')
src = src.replace('scaleTta', 'flipTta').replace('scale_tta', 'flip_tta')
src = src.replace('W79', 'W80')
src = src.replace("'flipTtaFullFrames': scale_full_frames", "'flipTtaFullFrames': scale_full_frames")
src = src.replace("'flipTtaFactors': [0.9, 1.0, 1.1],", "'mirrorMapRmsMm': mirror_rms_mm,")

old = '''        flip_tta_rows = []
        flip_full_frames = 0
        for frame_ix in selected:
            frame = frames[frame_ix]
            flipped = np.ascontiguousarray(frame['rgb'][:, ::-1, :])
            result_flip = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=flipped))
            if not result_flip.face_landmarks:
                flip_tta_rows.append(frame['landmarks'].copy())
                continue
            h0, w0 = frame['rgb'].shape[:2]
            flip_lm = np.asarray([[v.x * w0, v.y * h0, v.z * w0]
                                  for v in result_flip.face_landmarks[0]], dtype=np.float32)[:468]
            if flip_lm.shape != (468, 3) or not np.isfinite(flip_lm).all():
                raise RuntimeError(f'{sid}/{frame["t"]}: invalid flipped landmarks')
            flip_lm[:, 0] = w0 - flip_lm[:, 0]
            flip_lm[:, 2] = -flip_lm[:, 2]
            aligned = flip_lm[mirror_perm]
            flip_tta_rows.append((0.5 * (frame['landmarks'] + aligned)).astype(np.float32))
            flip_full_frames += 1
        flip_tta_full_frames = flip_full_frames'''

start = src.index('        flip_tta_rows = []')
end = src.index("        views = lambda rows:", start)
block = '''        flip_tta_rows = []
        flip_full_frames = 0
        for frame_ix in selected:
            frame = frames[frame_ix]
            flipped = np.ascontiguousarray(frame['rgb'][:, ::-1, :])
            result_flip = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=flipped))
            if not result_flip.face_landmarks:
                flip_tta_rows.append(frame['landmarks'].copy())
                continue
            h0, w0 = frame['rgb'].shape[:2]
            flip_lm = np.asarray([[v.x * w0, v.y * h0, v.z * w0]
                                  for v in result_flip.face_landmarks[0]], dtype=np.float32)[:468]
            if flip_lm.shape != (468, 3) or not np.isfinite(flip_lm).all():
                raise RuntimeError(f'{sid}/{frame["t"]}: invalid flipped landmarks')
            flip_lm[:, 0] = w0 - flip_lm[:, 0]
            aligned = flip_lm[mirror_perm]
            flip_tta_rows.append((0.5 * (frame['landmarks'] + aligned)).astype(np.float32))
            flip_full_frames += 1
        flip_tta_full_frames = flip_full_frames
'''
src = src[:start] + block + src[end:]

needle = "    payload, support = [], []\n"
init = '''    mirror_path = OUT / 'agent2_w80_mirror_map_feasibility_result.json'
    mirror_data = json.loads(mirror_path.read_text())
    if not mirror_data.get('pass'):
        raise RuntimeError('W80 exact mirror-map preflight did not pass.')
    mirror_perm = np.asarray(mirror_data['permutation'], dtype=np.int64)
    if mirror_perm.shape != (468,) or not np.array_equal(mirror_perm[mirror_perm], np.arange(468)):
        raise RuntimeError('W80 mirror map is malformed or not involutive.')
    mirror_rms_mm = float(mirror_data['mirror_residual_rms_mm'])
'''
src = src.replace(needle, init + needle)

src = src.replace('for factor in (0.9, 1.1):', 'for factor in ():')
src = src.replace("'flipTtaFullFrames': flip_full_frames, 'flipTtaSelectedFrames': 5", "'flipTtaFullFrames': flip_tta_full_frames, 'flipTtaSelectedFrames': 5")
src = src.replace("'flipTtaFullFrames': scale_full_frames, 'flipTtaSelectedFrames': 5", "'flipTtaFullFrames': flip_tta_full_frames, 'flipTtaSelectedFrames': 5")
src = src.replace("'flipTtaFullFrames': flip_full_frames", "'flipTtaFullFrames': flip_tta_full_frames")
src = src.replace("'flipTtaFullDetectionCoverageAtLeast95Percent':", "'flipTtaDetectionCoverageAtLeast95Percent':")
src = src.replace("'framesWithThreeDetections': tta_full_frames", "'framesWithFlipDetection': tta_full_frames")
src = src.replace("full-scale TTA frames=", "flip TTA detections=")
src = src.replace("synthetic scale, blur and eye-line stress", "synthetic pose, blur, and eye-line stress on fixed RDF source photos")
src = src.replace("'method': 'single-scale baseline, W77 local/nonlocal controls, and multi-scale TTA averaging three inverse-mapped MediaPipe 468x3 predictions from the same selected RGB frame; subject-deranged TTA-minus-raw residual null',",
                  "'method': 'single-scale baseline, W77 local/nonlocal controls, and horizontal-flip TTA averaging original and x-unreflected, topology-remapped MediaPipe 468x3 predictions; subject-deranged TTA-minus-raw residual null',")
src = src.replace("'scaleTtaFactors': [0.9, 1.0, 1.1],", "'mirrorMap': {k: mirror_data[k] for k in ('bijective', 'involution', 'triangle_topology_preserved', 'mirror_residual_rms_mm', 'mirror_residual_max_mm')},")
src = src.replace("'framesWithThreeDetections':", "'framesWithFlipDetection':")
src = src.replace("'all2320MeshesChecked': True", "'all2320MeshesChecked': True")
src = src.replace("for method in ('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'flipTta', 'shuffled')", "for method in ('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'nonlocal', 'flipTta', 'shuffled')")
Path(__file__).with_name('agent2_w80_flip_equivariant_landmark_tta.py').write_text(src)

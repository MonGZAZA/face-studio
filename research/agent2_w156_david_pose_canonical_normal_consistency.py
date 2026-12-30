"""W156 five-view DAViD normal-frame consistency pilot; all image/GPU work on Colab L4."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path('/content/workspace')
DATA = ROOT / 'agent2_wave5_rdf232_data'
PARTS = Path('/content/drive/MyDrive/face-studio-colab/data')
MODEL_URL = 'https://facesyntheticspubwedata.z6.web.core.windows.net/iccv-2025/models/normal-model-vitb16_384.onnx'
MODEL = ROOT / '.cache/agent2_w155/normal-model-vitb16_384.onnx'
OUT = ROOT / 'artifacts/agent2_colab_explorer'
RESULT = OUT / 'agent2_w156_david_pose_canonical_normal_consistency.json'
FUSE_INPUT = OUT / 'agent2_w156_david_pose_canonical_normal_consistency_fuse_input.json'
FUSE_OUTPUT = OUT / 'agent2_w156_david_pose_canonical_normal_consistency_fuse_output.json'
EXPECTED_FACE_LANDMARKER_SHA256 = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
SEED = 20261229


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require_l4():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W156 requires the Colab Pro NVIDIA L4.')
    return {'gpuName': torch.cuda.get_device_name(0),
            'vramGiB': round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)}


def ensure_model():
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    if MODEL.is_file() and sha256(MODEL) == '3d37ecc812b6b50a09c514f3c8c8ad95da5cd6ae9b68c425bc52f1c9cd78c344':
        return 'reused_verified_colab_ephemeral_model'
    tmp = MODEL.with_suffix('.onnx.part')
    tmp.unlink(missing_ok=True)
    request = urllib.request.Request(MODEL_URL, headers={'User-Agent': 'FaceStudioResearch/1.0'})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open('wb') as dst:
        expected = int(response.headers.get('Content-Length', '0'))
        if expected != 449_232_211:
            raise RuntimeError(f'Unexpected DAViD model size {expected}')
        while block := response.read(8 << 20):
            dst.write(block)
    if tmp.stat().st_size != expected or sha256(tmp) != '3d37ecc812b6b50a09c514f3c8c8ad95da5cd6ae9b68c425bc52f1c9cd78c344':
        tmp.unlink(missing_ok=True)
        raise RuntimeError('DAViD model checksum mismatch')
    tmp.replace(MODEL)
    return 'downloaded_checksum_verified_to_colab_ephemeral_disk'


def ensure_ort():
    try:
        ort = importlib.import_module('onnxruntime')
    except ModuleNotFoundError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                        '--no-input', '--retries', '1', '--timeout', '60',
                        'onnxruntime-gpu==1.30.0'], check=True, timeout=300)
        importlib.invalidate_caches()
        ort = importlib.import_module('onnxruntime')
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError(f'CUDAExecutionProvider missing: {ort.get_available_providers()}')
    return ort


def prepare(image: np.ndarray):
    h, w = image.shape[:2]
    side = max(h, w)
    left, top = (side - w) // 2, (side - h) // 2
    square = cv2.copyMakeBorder(image, top, side - h - top, left, side - w - left,
                                cv2.BORDER_REPLICATE)
    resized = cv2.resize(square, (512, 512), interpolation=cv2.INTER_LINEAR)
    tensor = np.transpose(resized.astype(np.float32) / 255., (2, 0, 1))[None]
    return tensor, (side, left, top)


def yaw_from_landmarks(lm):
    span = max(abs(float(lm[263, 0] - lm[33, 0])), 1e-5)
    return float(np.clip((float(lm[1, 0]) - (lm[33, 0] + lm[263, 0]) * .5) / span * 105., -75., 75.))


def choose_five(items):
    """Pick one distinct photo nearest five fixed yaw quantiles, with RGB hash ties."""
    order = sorted(range(len(items)), key=lambda i: (items[i]['yaw'], items[i]['rgbHash']))
    targets = np.quantile([items[i]['yaw'] for i in order], np.linspace(0, 1, 5))
    chosen = []
    for target in targets:
        candidates = [i for i in order if i not in chosen]
        chosen.append(min(candidates, key=lambda i: (abs(items[i]['yaw'] - target), items[i]['rgbHash'])))
    return chosen


def angle_mean(a, b, weights):
    dot = np.clip(np.sum(a * b, axis=1), -1., 1.)
    angle = np.degrees(np.arccos(dot))
    good = np.isfinite(angle) & np.isfinite(weights) & (weights > 0)
    if good.sum() < 200:
        return math.nan, int(good.sum())
    return float(np.average(angle[good], weights=weights[good])), int(good.sum())


def bootstrap(delta, seed):
    delta = np.asarray(delta, dtype=np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(delta), size=(10_000, len(delta)))
    ci = np.quantile(delta[ix].mean(axis=1), [.025, .975])
    return {'meanCandidateMinusControlDegrees': float(delta.mean()),
            'ci95': [float(ci[0]), float(ci[1])], 'subjects': int(len(delta)),
            'bootstrapResamples': 10_000}


def main():
    started = time.time()
    gpu = require_l4()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'RDF-232 source-photo manifest missing: {manifest_path}')
    mp = importlib.import_module('mediapipe')
    model_task = PARTS / 'agent2_face_landmarker.task'
    if not model_task.is_file() or sha256(model_task) != EXPECTED_FACE_LANDMARKER_SHA256:
        raise RuntimeError('Staged FaceLandmarker task is absent or checksum-invalid')
    detector = mp.tasks.vision.FaceLandmarker.create_from_options(
        mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_task)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
            output_face_blendshapes=False, output_facial_transformation_matrixes=False))
    manifest = json.loads(manifest_path.read_text())
    if len(manifest['rows']) != 232:
        raise RuntimeError(f'Expected 232 RDF development subjects; got {len(manifest["rows"])}')
    ort = ensure_ort()
    if hasattr(ort, 'preload_dlls'):
        ort.preload_dlls()
    session = ort.InferenceSession(str(MODEL), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    payload, normal_rows, selection_rows = [], [], []
    for si, row in enumerate(manifest['rows']):
        sid = int(row['subject'])
        by_view = {int(p['view']): p for p in row['photos']}
        items = []
        for view, photo in sorted(by_view.items()):
            path = DATA / 'captures' / str(sid) / f'{view}.png'
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            h, w = image.shape[:2]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            det = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not det.face_landmarks:
                continue
            pts = det.face_landmarks[0][:468]
            normalized = np.asarray([[p.x, p.y, p.z] for p in pts], dtype=np.float32)
            if normalized.shape != (468, 3) or not np.isfinite(normalized).all():
                continue
            pixel_lm = normalized.copy()
            pixel_lm[:, 0] *= w
            pixel_lm[:, 1] *= h
            pixel_lm[:, 2] *= w
            tensor, crop = prepare(image)
            output = session.run(None, {input_name: tensor})[0][0]
            if output.shape != (3, 512, 512) or not np.isfinite(output).all():
                raise RuntimeError(f'{sid}/{view}: invalid DAViD output {output.shape}')
            # DAViD vector channels are preserved as published. Axis convention is undocumented;
            # this analysis assumes image x-right/y-down/z-toward and converts to Face Studio x-right/y-up/z-away.
            normals = np.moveaxis(output, 0, -1).astype(np.float32)
            norms = np.linalg.norm(normals, axis=-1, keepdims=True)
            normals /= np.maximum(norms, 1e-8)
            side, left, top = crop
            px = np.clip(np.rint((pixel_lm[:, 0] + left) * 512. / side).astype(int), 0, 511)
            py = np.clip(np.rint((pixel_lm[:, 1] + top) * 512. / side).astype(int), 0, 511)
            sampled = normals[py, px]
            # Camera-frame conversion from conventional image axes into Face Studio observation axes.
            sampled *= np.asarray([1., -1., -1.], dtype=np.float32)
            items.append({'view': view, 'width': w, 'height': h, 'landmarks': normalized,
                          'yaw': yaw_from_landmarks(pixel_lm), 'rgbHash': hashlib.sha256(rgb.tobytes()).hexdigest(),
                          'normals': sampled})
        if len(items) < 5:
            raise RuntimeError(f'{sid}: only {len(items)} detected distinct original photos; expected at least 5')
        chosen_ix = choose_five(items)
        chosen = [items[i] for i in chosen_ix]
        payload.append({'subject': sid, 'views': [{'landmarks': x['landmarks'].tolist(),
                         'width': x['width'], 'height': x['height']} for x in chosen]})
        normal_rows.append([x['normals'] for x in chosen])
        selection_rows.append({'subject': sid, 'detectedDistinctPhotos': len(items),
                               'selectedViews': [x['view'] for x in chosen],
                               'selectedYawDeg': [x['yaw'] for x in chosen]})
        if (si + 1) % 20 == 0 or si + 1 == len(manifest['rows']):
            print(f'W156 detected and inferred {si + 1}/232 identities', flush=True)
    detector.close()

    FUSE_INPUT.write_text(json.dumps(payload, separators=(',', ':')))
    runner = OUT / 'agent2_w156_david_pose_canonical_normal_consistency_fuse.mjs'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');for(const r of rows){const f=fuseShape(r.views.map(x=>({...x,landmarks:Float32Array.from(x.landmarks.flat())})));r.rotations=f.alignments.map(x=>Array.from(x.sim.R));r.visibility=f.alignments.map(x=>Array.from(x.vertexWeights))}await writeFile(process.argv[3],JSON.stringify(rows))}finally{await s.close()}''')
    package_json = ROOT / 'package.json'
    if not (ROOT / 'node_modules/vite/package.json').exists():
        import shutil
        shutil.copy2(PARTS / 'agent2_wave5_package.json', package_json)
        shutil.copy2(PARTS / 'agent2_wave5_package-lock.json', ROOT / 'package-lock.json')
        subprocess.run(['npm', 'ci', '--no-audit', '--no-fund'], cwd=ROOT, check=True)
    if not (ROOT / 'src/reconstruct/fusion.ts').exists():
        import zipfile
        with zipfile.ZipFile(PARTS / 'agent2_wave5_fusion_sources.zip') as archive:
            archive.extractall(ROOT)
    if not (ROOT / 'src/reconstruct/fusion.ts').exists():
        raise FileNotFoundError('Staged Face Studio fusion source did not materialize on Colab')
    subprocess.run(['node', str(runner), str(FUSE_INPUT), str(FUSE_OUTPUT)], cwd=ROOT, check=True)
    fused = json.loads(FUSE_OUTPUT.read_text())
    raw_delta, shuffled_delta, angular_raw, angular_canonical, angular_shuffled = [], [], [], [], []
    subject_results = []
    for row, normals in zip(fused, normal_rows):
        rotations = np.asarray(row['rotations'], dtype=np.float64).reshape(5, 3, 3)
        visibility = np.asarray(row['visibility'], dtype=np.float64)
        n = np.asarray(normals, dtype=np.float64)
        canonical = np.einsum('vji,vlj->vli', rotations, n)
        perm = np.roll(np.arange(5), 1)
        shuffled = np.einsum('vji,vlj->vli', rotations[perm], n)
        methods = {'raw': n, 'canonical': canonical, 'shuffledRotation': shuffled}
        scores, supports = {}, {}
        for name, arr in methods.items():
            vals, counts = [], []
            for i in range(5):
                for j in range(i + 1, 5):
                    weight = np.minimum(visibility[i], visibility[j])
                    score, count = angle_mean(arr[i], arr[j], weight)
                    if math.isfinite(score):
                        vals.append(score); counts.append(count)
            if len(vals) != 10:
                raise RuntimeError(f'{row["subject"]}: missing valid pair support for {name}')
            scores[name] = float(np.mean(vals)); supports[name] = int(min(counts))
        d_null = scores['canonical'] - scores['shuffledRotation']
        d_raw = scores['canonical'] - scores['raw']
        shuffled_delta.append(d_null); raw_delta.append(d_raw)
        angular_raw.append(scores['raw']); angular_canonical.append(scores['canonical']); angular_shuffled.append(scores['shuffledRotation'])
        subject_results.append({'subject': int(row['subject']), 'meanPairwiseDegrees': scores,
                                'canonicalMinusShuffledDegrees': d_null,
                                'canonicalMinusRawDegrees': d_raw,
                                'minimumLandmarksPerPair': supports})
    result = {
        'experiment': 'agent2_w156_david_pose_canonical_normal_consistency',
        'status': 'completed_consistency_only_axis_convention_assumed',
        'gpu': gpu, 'onnxruntime': ort.__version__, 'sessionProviders': session.get_providers(),
        'model': {'sha256': sha256(MODEL), 'bytes': MODEL.stat().st_size,
                  'storage': 'Colab ephemeral workspace only; not collected'},
        'subjects': len(subject_results), 'selectedDistinctRgbViewsPerSubject': 5,
        'selection': 'five unique source photos nearest five fixed yaw quantiles; SHA-256 ties; image-only',
        'landmarkContract': 'normalized MediaPipe x,y,z passed to fuseShape with original width and height',
        'normalConvention': {'publishedDocumentation': 'channel axis convention not specified in DAViD model card/demo',
            'assumptionForThisExploratoryRun': 'DAViD x-right/y-down/z-toward; converted by diag(1,-1,-1) to Face Studio observation x-right/y-up/z-away before R^T',
            'implication': 'consistency result is conditional and is not normal accuracy or validated frame correctness'},
        'support': {'minDetectedDistinctPhotos': min(x['detectedDistinctPhotos'] for x in selection_rows),
                    'subjectsWithFive': sum(x['detectedDistinctPhotos'] >= 5 for x in selection_rows)},
        'meanPairwiseAngularDisagreementDegrees': {
            'raw': float(np.mean(angular_raw)), 'canonicalized': float(np.mean(angular_canonical)),
            'shuffledRotation': float(np.mean(angular_shuffled))},
        'canonicalMinusShuffledRotation': bootstrap(shuffled_delta, SEED),
        'canonicalMinusRaw': bootstrap(raw_delta, SEED + 1),
        'selectedPhotoAudit': selection_rows, 'subjectResults': subject_results,
        'elapsedSeconds': round(time.time() - started, 3),
        'claimBoundary': 'RDF-232 development consistency diagnostic only; no scan target, RDF-11, external cohorts, mesh accuracy, or production claim. Axis convention remains an explicit unverified assumption.'}
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()

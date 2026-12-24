"""Run the official preprocessors and models on the frozen AST-Face replay."""
import argparse
import ast
from hashlib import sha256
from importlib import reload
from importlib.util import find_spec
from functools import partial
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch


MODELS = {
    'uvfacefusion': ('UVFaceFusion', 'infer.py', 'f2b55d6f85393fe9a562fba89418c93b4dce9f5b'),
    'vggtface': ('vggtface', 'vggtface_infer.py', 'ef3c7119bbf22acfed7ea9407107d09ea94668fa'),
}
PIXEL3DMM_REVISION = 'fcd1fa973c7715b02a8948dfc679dff53cf85924'


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not os.path.samefile(source, target) and source.read_bytes() != target.read_bytes():
            raise ValueError(f'Existing file does not match {source}: {target}')
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def prepare(frames, selected, destination, view_count=5):
    ordered = []
    for subject in selected:
        for view in range(view_count):
            source = frames / str(subject) / f'{view}.png'
            name = f'{subject:03d}_{view}'
            link(source, destination / (name + '.png'))
            ordered.append((subject, view, sha256(source.read_bytes()).hexdigest()))
    return ordered


def run_logged(arguments, workdir, environment, log):
    print(f'Running {log.name} · {log.parent}', flush=True)
    start = perf_counter()
    with log.open('w', encoding='utf-8') as stream:
        result = subprocess.run(arguments, cwd=workdir, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        stream.write(f'\nBENCHMARK wall_seconds={perf_counter() - start:.3f} exit_code={result.returncode}\n')
    if result.returncode:
        raise RuntimeError(f'{arguments[1]} exited with code {result.returncode}. See {log}')


def load_pixel_checkpoint(checkpoint):
    import timm
    from pixel3dmm.lightning.p3dmm_system import system

    create_model = timm.create_model
    load_state = system.load_state_dict

    def create_from_checkpoint(model_name, *, pretrained=False, **kwargs):
        if model_name != 'vit_base_patch16_224.dino':
            raise ValueError(f'Unexpected Pixel3DMM backbone: {model_name}')
        return create_model(model_name, pretrained=False, **kwargs)

    def check_backbone(model, state, *args, **kwargs):
        result = load_state(model, state, *args, **kwargs)
        encoder = 'net.img_encoder.'
        if (not any(key.startswith(encoder) for key in state)
                or any(key.startswith(encoder) for key in result.missing_keys + result.unexpected_keys)):
            raise ValueError(f'Pixel3DMM checkpoint does not fully restore DINO: {result}')
        print('Pixel3DMM restored DINO from the official UV checkpoint.', flush=True)
        return result

    # Lightning serializes its configuration with the published model. The
    # caller verifies the official checkpoint hash before invoking this loader.
    with patch.object(timm, 'create_model', create_from_checkpoint), patch.object(system, 'load_state_dict', check_backbone):
        return system.load_from_checkpoint(checkpoint, map_location='cpu', strict=False, weights_only=False)


def enable_vggtface_parser():
    import facer.face_parsing as parsing
    import facer.face_parsing.farl as farl
    import facer.transform as transform
    from pixel3dmm import env_paths

    replacement = Path(env_paths.CODE_BASE) / 'src/pixel3dmm/preprocessing/replacement_code'
    # Pixel3DMM ships this installation overlay for the bbox-scale API used
    # by VGGTFace. Apply it only to that process and leave UVFaceFusion's
    # released preprocessing on stock Facer.
    transform_file = replacement / 'facer_transform.py'
    exec(compile(transform_file.read_text(encoding='utf-8'), str(transform_file), 'exec'), transform.__dict__)
    reload(farl)
    parser_file = replacement / 'farl.py'
    exec(compile(parser_file.read_text(encoding='utf-8'), str(parser_file), 'exec'), farl.__dict__)
    parsing.FaRLFaceParser = farl.FaRLFaceParser


def detect_faces(detector, image, name):
    faces = detector(image)
    if len(faces['image_ids']):
        return faces
    default = detector.threshold
    try:
        detector.threshold = 0.65
        recovered = detector(image)
    finally:
        detector.threshold = default
    # Avoid replacing an empty detection with an ambiguous selection.
    if len(recovered['image_ids']) == 1:
        print(f'BENCHMARK detector_fallback image={name} score={float(recovered["scores"][0]):.6f}', flush=True)
        return recovered
    return faces


def enable_uvfacefusion_fusion_autocast(model, torch_module, dtype):
    """Run only UVFaceFusion's final CNN under inference autocast to cut VRAM."""
    original_forward = model.forward

    def forward_autocast(*args, **kwargs):
        with torch_module.autocast(device_type='cuda', dtype=dtype):
            output = original_forward(*args, **kwargs)
        return output.float()

    model.forward = forward_autocast
    print(f'BENCHMARK UVFaceFusion fusion autocast enabled: {dtype}', flush=True)


def enable_colmap_registration(script):
    import pycolmap
    if pycolmap.__version__ != '3.11.1':
        raise ValueError('VGGTFace Windows adapter requires PyCOLMAP 3.11.1')
    sys.path.insert(0, str(script.parent / 'third_party'))
    from vggt.dependency import np_to_pycolmap

    source = Path(np_to_pycolmap.__file__)
    module = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
    functions = {'batch_np_matrix_to_pycolmap_adaptive_thre', 'batch_np_matrix_to_pycolmap', 'batch_np_matrix_to_pycolmap_wo_track'}
    for fn in (node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in functions):
        registration = [node for node in ast.walk(fn) if isinstance(node, ast.Assign) and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Attribute) and node.targets[0].attr == 'registered']
        add_image = [node for node in ast.walk(fn) if isinstance(node, ast.For)
                     and any(isinstance(item, ast.Expr) and isinstance(item.value, ast.Call)
                             and isinstance(item.value.func, ast.Attribute) and item.value.func.attr == 'add_image' for item in node.body)]
        if len(registration) != 2 or len(add_image) != 1:
            raise ValueError(f'Unexpected image registration in pinned PyCOLMAP wrapper: {fn.name}')
        for assignment in registration:
            assignment.targets[0] = ast.copy_location(ast.Name(id='register_image', ctx=ast.Store()), assignment.targets[0])
        add_image[0].body.append(ast.parse('if register_image: reconstruction.register_image(image.image_id)').body[0])
    exec(compile(ast.fix_missing_locations(module), str(source), 'exec'), np_to_pycolmap.__dict__)


def run_upstream(script, arguments):
    """Use the published program and remove one import that has no call sites."""
    import random
    import numpy as np
    import torch

    random.seed(2718)
    np.random.seed(2718)
    torch.manual_seed(2718)
    sys.argv = [str(script), *arguments]
    sys.path.insert(0, str(script.parent))
    if find_spec('open3d') is None:
        from dense_ply_io import open3d_io_fallback
        sys.modules['open3d'] = open3d_io_fallback()
        print('Using the XYZ-only PLY compatibility adapter. Model and reconstruction operators are unchanged.')
    if script.name == 'preprocess.py':
        # Keep official preprocessing on successful views. A failed face-parser
        # view has no mask and cannot contribute a five-view subject prediction.
        module = ast.parse(script.read_text(encoding='utf-8'), filename=str(script))
        loaders = [node for node in ast.walk(module) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Attribute) and node.func.attr == 'load_from_checkpoint']
        if len(loaders) != 1:
            raise ValueError('Expected exactly one Pixel3DMM checkpoint loader')
        loaders[0].func = ast.copy_location(ast.Name(id='load_pixel_checkpoint', ctx=ast.Load()), loaders[0].func)
        loaders[0].keywords = []
        detectors = [node for node in ast.walk(module) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Name) and node.func.id == 'face_detector']
        if len(detectors) != 1:
            raise ValueError('Expected one preprocessing detector call')
        detector = detectors[0]
        detector.args = [detector.func, *detector.args, ast.copy_location(ast.Name(id='name', ctx=ast.Load()), detector)]
        detector.func = ast.copy_location(ast.Name(id='detect_faces', ctx=ast.Load()), detector)
        if script.parent.name == 'UVFaceFusion':
            handlers = [node for node in ast.walk(module) if isinstance(node, ast.ExceptHandler)
                        and any(isinstance(item, ast.Raise) and isinstance(item.exc, ast.Name) and item.exc.id == node.name for item in node.body)]
            if len(handlers) != 1:
                raise ValueError('Expected exactly one fail-fast face parser handler in the pinned preprocessor')
            handlers[0].body = [ast.copy_location(ast.Continue(), item) if isinstance(item, ast.Raise) else item for item in handlers[0].body]
        else:
            enable_vggtface_parser()
        exec(compile(module, str(script), 'exec'), {'__name__': '__main__', '__file__': str(script),
                                                    'load_pixel_checkpoint': load_pixel_checkpoint, 'detect_faces': detect_faces})
        return
    if script.name == 'infer.py' and script.parent.name == 'UVFaceFusion' and os.environ.get('UVFF_FUSION_AUTOCAST') == '1':
        module = ast.parse(script.read_text(encoding='utf-8'), filename=str(script))
        eval_positions = [index for index, node in enumerate(module.body)
                          if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                          and isinstance(node.value.func, ast.Attribute)
                          and isinstance(node.value.func.value, ast.Name)
                          and node.value.func.value.id == 'fusion_net'
                          and node.value.func.attr == 'eval']
        if len(eval_positions) != 1:
            raise ValueError('Expected one UVFaceFusion fusion_net.eval() assignment')
        hook = ast.Expr(value=ast.Call(func=ast.Name(id='enable_uvfacefusion_fusion_autocast', ctx=ast.Load()),
                                       args=[ast.Name(id='fusion_net', ctx=ast.Load()),
                                             ast.Name(id='torch', ctx=ast.Load()),
                                             ast.Name(id='dtype', ctx=ast.Load())], keywords=[]))
        module.body.insert(eval_positions[0] + 1, ast.copy_location(hook, module.body[eval_positions[0]]))
        exec(compile(ast.fix_missing_locations(module), str(script), 'exec'),
             {'__name__': '__main__', '__file__': str(script),
              'enable_uvfacefusion_fusion_autocast': enable_uvfacefusion_fusion_autocast})
        return
    if script.name == 'infer.py' and script.parent.name == 'UVFaceFusion' and os.environ.get('UVFF_VGGT_SIZE'):
        module = ast.parse(script.read_text(encoding='utf-8'), filename=str(script))
        replacements = [node for node in ast.walk(module) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name) and node.func.id == 'resize_something'
                        and any(keyword.arg == 'target_size' and isinstance(keyword.value, ast.Constant)
                                and keyword.value.value == 518 for keyword in node.keywords)]
        if len(replacements) != 1:
            raise ValueError('Expected one 518px VGGT resize call in pinned UVFaceFusion')
        replacements[0].keywords = [ast.copy_location(ast.keyword(arg=kw.arg, value=ast.Constant(int(os.environ['UVFF_VGGT_SIZE']))), kw)
                                    if kw.arg == 'target_size' else kw for kw in replacements[0].keywords]
        print(f"BENCHMARK UVFaceFusion VGGT input size={os.environ['UVFF_VGGT_SIZE']} (ablation)", flush=True)
        exec(compile(ast.fix_missing_locations(module), str(script), 'exec'), {'__name__': '__main__', '__file__': str(script)})
        return
    if script.name == 'vggtface_infer.py':
        enable_colmap_registration(script)
        reconstruction = script.parent / 'reconstruct_mesh_utils.py'
        module = ast.parse(reconstruction.read_text(encoding='utf-8'), filename=str(reconstruction))
        if any(isinstance(node, ast.Name) and node.id == 'knn_points' for node in ast.walk(module)):
            raise ValueError('Pinned VGGTFace version now uses knn_points. The compatibility shim needs review.')
        module.body = [node for node in module.body if not (
            isinstance(node, ast.ImportFrom) and node.module == 'pytorch3d.ops'
            and [alias.name for alias in node.names] == ['knn_points']
        )]
        import types
        compatible = types.ModuleType('reconstruct_mesh_utils')
        compatible.__file__ = str(reconstruction)
        sys.modules[compatible.__name__] = compatible
        exec(compile(module, str(reconstruction), 'exec'), compatible.__dict__)
    # Preserve the upstream BF16 autocast operators while letting temporary
    # cast weights release between blocks on 8 GiB GPUs.
    autocast = partial(torch.cuda.amp.autocast, cache_enabled=False)
    with patch.object(torch.cuda.amp, 'autocast', autocast):
        runpy.run_path(str(script), run_name='__main__')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    parser.add_argument('--subjects', nargs='+', type=int)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--preprocess-only', action='store_true')
    parser.add_argument('--uvfacefusion-fusion-autocast', action='store_true',
                        help='Enable autocast only for UVFaceFusion final CNN; validate against full-precision pilot before full use')
    parser.add_argument('--uvfacefusion-vggt-size', type=int, default=518,
                        help='Override UVFaceFusion VGGT input size; use patch-size multiples and treat non-518 results as an ablation')
    parser.add_argument('--capture-set', type=Path, help='Directory with input-manifest.json and captures/<subject>/<view>.png')
    args = parser.parse_args()
    data = args.data.resolve()
    source_folder, inference, revision = MODELS[args.model]
    upstream = data / source_folder
    revision_actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=upstream, text=True).strip()
    if revision_actual != revision:
        raise ValueError(f'Expected {revision}, found {revision_actual}')
    captures = args.capture_set.resolve() if args.capture_set else None
    manifest_file = captures / 'input-manifest.json' if captures else data / 'ast-face-five-photo-ratio-baseline.json'
    baseline = json.loads(manifest_file.read_text())
    view_count = baseline.get('view_count', 5) if captures else 5
    if type(view_count) is not int or view_count < 2:
        raise ValueError('A multi-view capture must declare at least two views')
    if captures and any(len(row['photos']) != view_count for row in baseline['rows']):
        raise ValueError('Every capture row must match the declared view count')
    selected = sorted(set(args.subjects) if args.subjects else {row['subject'] for row in baseline['rows']})
    if not set(selected) <= {row['subject'] for row in baseline['rows']}:
        raise ValueError('All selected subjects must be in the frozen baseline')
    run_name = 'all' if not args.subjects else 'pilot-' + '-'.join(map(str, selected))
    if captures:
        run_name = f'{captures.name}-{run_name}'
    work = data / 'dense-benchmark' / args.model / run_name
    work.mkdir(parents=True, exist_ok=True)
    flat = work / 'input'
    image_rows = prepare(captures / 'captures' if captures else data / 'ratio-original-frames', selected, flat,
                         view_count)
    frozen = {'model': args.model, 'upstream_revision': revision, 'baseline_sha256': sha256(manifest_file.read_bytes()).hexdigest(),
              'subjects': selected, 'input_images': image_rows, 'view_count': view_count}
    (work / 'inputs.json').write_text(json.dumps(frozen, indent=2) + '\n')
    if args.prepare_only:
        print(f'Frozen {len(image_rows)} images for {args.model}: {work}')
        return
    if args.batch_size < 1:
        raise ValueError('Batch size must be positive')
    weights = data / 'dense-weights'
    expected = ['uv.ckpt']
    if not args.preprocess_only:
        expected += ['vggt_weights.pt'] + (['fusion_net.pth'] if args.model == 'uvfacefusion' else [])
    weight_report = {name: json.loads((weights / f'{name}.verified.json').read_text()) for name in expected}
    pixel = data / 'pixel3dmm'
    pixel_revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=pixel, text=True).strip()
    if pixel_revision != PIXEL3DMM_REVISION:
        raise ValueError(f'Expected Pixel3DMM revision {PIXEL3DMM_REVISION}, found {pixel_revision}')
    if 'vggt_weights.pt' in expected:
        link(weights / 'vggt_weights.pt', upstream / 'pretrained_weights/vggt_weights.pt')
    link(weights / 'uv.ckpt', pixel / 'pretrained_weights/uv.ckpt')
    if 'fusion_net.pth' in expected:
        link(weights / 'fusion_net.pth', upstream / 'pretrained_weights/fusion_net.pth')
    frozen['weights'] = {key: weight_report[key] for key in expected}
    frozen['pixel3dmm_revision'] = pixel_revision
    (work / 'inputs.json').write_text(json.dumps(frozen, indent=2) + '\n')

    environment = os.environ.copy()
    environment.update(PIXEL3DMM_CODE_BASE=str(pixel), PIXEL3DMM_PREPROCESSED_DATA=str(work), PIXEL3DMM_TRACKING_OUTPUT=str(work),
                       TORCH_HOME=str(data / 'dense-torch-cache'), HF_HOME=str(data / 'dense-hf-cache'),
                       PYTHONPATH=os.pathsep.join(filter(None, (str(pixel / 'src'), environment.get('PYTHONPATH')))))
    if args.uvfacefusion_fusion_autocast:
        if args.model != 'uvfacefusion':
            raise ValueError('--uvfacefusion-fusion-autocast is valid only for UVFaceFusion')
        environment['UVFF_FUSION_AUTOCAST'] = '1'
    if args.uvfacefusion_vggt_size != 518:
        if args.model != 'uvfacefusion' or args.uvfacefusion_vggt_size < 196 or args.uvfacefusion_vggt_size % 14:
            raise ValueError('UVFaceFusion VGGT size must be a multiple of 14 and at least 196')
        environment['UVFF_VGGT_SIZE'] = str(args.uvfacefusion_vggt_size)
    stages = (('mv_image', '.png'), ('uv', '_uv.npy'), ('mask', '.npy'))
    packed = work / 'preprocessed'
    stamp_file = work / 'preprocess-complete.json'
    preprocess_id = {'images': [list(row) for row in image_rows], 'uv_weights': weight_report['uv.ckpt']['sha256'],
                     'revision': revision, 'harness': sha256(Path(__file__).read_bytes()).hexdigest()}
    if not stamp_file.is_file() or json.loads(stamp_file.read_text()) != preprocess_id:
        run_logged([sys.executable, '-u', str(Path(__file__).resolve()), '--upstream', str(upstream / 'preprocess.py'),
                    '--image_folder', str(flat), '--output_folder', str(packed)],
                   upstream, environment, work / 'preprocess.log')
        stamp_file.write_text(json.dumps(preprocess_id) + '\n')
    import numpy as np
    ready, failed_preprocessing = [], []
    for subject in selected:
        folder = work / 'subjects' / str(subject)
        for view in range(view_count):
            stem = f'{subject:03d}_{view}'
            paths = [packed / stage / (stem + suffix) for stage, suffix in stages]
            if not all(source.is_file() for source in paths) or not np.any(np.load(paths[-1], allow_pickle=False) > 0.5):
                failed_preprocessing.append({'subject': subject, 'view': view, 'reason': 'Missing output or empty face mask'})
                break
            for source, (stage, suffix) in zip(paths, stages, strict=True):
                link(source, folder / stage / (str(view) + suffix))
        else:
            if not (folder / 'result.ply').is_file():
                ready.append(folder)
    if args.preprocess_only:
        (work / 'preprocess-coverage.json').write_text(json.dumps({'ready': [int(path.name) for path in ready],
                                                                   'failed': failed_preprocessing}, indent=2) + '\n')
        if failed_preprocessing:
            raise SystemExit('Some views have no usable official masks. See preprocess-coverage.json.')
        return
    batches_failed = []
    for index in range(0, len(ready), args.batch_size):
        batch = ready[index:index + args.batch_size]
        try:
            run_logged([sys.executable, '-u', str(Path(__file__).resolve()), '--upstream', str(upstream / inference),
                        '--BASE_PATHS', ','.join(map(str, batch))], upstream, environment, work / f'infer-{index:03d}.log')
        except RuntimeError as error:
            batches_failed.append(str(error))
            # Preserve successful meshes and isolate a failing case instead of discarding its whole batch.
            for folder in batch if len(batch) > 1 else []:
                if not (folder / 'result.ply').is_file():
                    try:
                        run_logged([sys.executable, '-u', str(Path(__file__).resolve()), '--upstream', str(upstream / inference),
                                    '--BASE_PATHS', str(folder)], upstream, environment, work / f'infer-retry-{folder.name}.log')
                    except RuntimeError as retry_error:
                        batches_failed.append(str(retry_error))
    done = [subject for subject in selected if (work / 'subjects' / str(subject) / 'result.ply').is_file()]
    (work / 'coverage.json').write_text(json.dumps({'completed': done, 'missing': sorted(set(selected) - set(done)),
                                                    'failed_preprocessing': failed_preprocessing, 'inference_errors': batches_failed}, indent=2) + '\n')
    print(f'{args.model}: {len(done)}/{len(selected)} meshes. See {work}', flush=True)
    if len(done) != len(selected):
        raise SystemExit(1)


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--upstream':
        run_upstream(Path(sys.argv[2]), sys.argv[3:])
    else:
        main()

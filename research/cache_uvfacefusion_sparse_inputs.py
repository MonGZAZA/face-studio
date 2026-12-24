"""Cache canonical per-view UV geometry from the official UVFaceFusion path.

This patches the pinned inference entry point only in memory. It writes a
sidecar with the inputs already produced by the official canonicalization
path, so no third-party checkout files or baseline outputs are changed.
"""
from __future__ import annotations

import argparse
import ast
from types import ModuleType
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
UVFF = DATA / "UVFaceFusion"
SUBJECT_ROOTS = {
    "train": DATA / "dense-benchmark" / "vggtface" / "realdenseface-av256-train-all" / "subjects",
    "validation": DATA / "dense-benchmark" / "vggtface" / "realdenseface-av256-validation-all" / "subjects",
    "external": DATA / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all" / "subjects",
    "3dwf": DATA / "dense-benchmark" / "uvfacefusion" / "3dwf-dense-capture-all" / "subjects",
    # The staged Pixel-Face public sample already follows UVFaceFusion's
    # standard subject layout (mv_image, uv and mask subdirectories).
    "pixelface": DATA / "dense-benchmark" / "uvfacefusion" / "pixelface-public-all" / "subjects",
}
DEFAULT_VIEWS = (0, 2, 4)


def patch_inference(source: str, filename: str) -> object:
    module = ast.parse(source, filename=filename)
    matches = [
        node for node in ast.walk(module)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "result" for target in node.targets)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "infer_uv_point_map_with_model"
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one official fusion inference call, found {len(matches)}")
    parents = [node for node in ast.walk(module)
               if isinstance(node, (ast.For, ast.While, ast.If)) and matches[0] in node.body]
    if len(parents) != 1:
        raise ValueError(f"Expected one containing inference loop, found {len(parents)}")
    template_masks = [
        node for node in ast.walk(module)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "template_valid_mask" for target in node.targets)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "build_template_uv_valid_mask"
    ]
    if len(template_masks) != 1:
        raise ValueError(f"Expected one template rasterizer call, found {len(template_masks)}")
    template_masks[0].value = ast.Constant(value=None)
    raster_contexts = [
        node for node in ast.walk(module)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "ctx" for target in node.targets)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "RasterizeCudaContext"
    ]
    if len(raster_contexts) != 1:
        raise ValueError(f"Expected one template rasterizer context, found {len(raster_contexts)}")
    raster_contexts[0].value = ast.Constant(value=None)
    model_device_moves = [
        node for node in module.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "model" for target in node.targets)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and isinstance(node.value.func.value, ast.Name)
        and node.value.func.value.id == "model"
        and node.value.func.attr == "to"
    ]
    if len(model_device_moves) != 1:
        raise ValueError(f"Expected one VGGT device transfer, found {len(model_device_moves)}")
    device_assignments = [node for node in module.body
                          if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == "device" for target in node.targets)]
    if len(device_assignments) != 1:
        raise ValueError(f"Expected one VGGT device declaration, found {len(device_assignments)}")
    device_assignments[0].value = ast.Call(
        func=ast.Attribute(value=ast.Attribute(value=ast.Name(id="os", ctx=ast.Load()),
                                               attr="environ", ctx=ast.Load()), attr="get", ctx=ast.Load()),
        args=[ast.Constant(value="UVFF_DEVICE"), ast.Constant(value="cuda")], keywords=[])
    dtype_assignments = [node for node in module.body
                         if isinstance(node, ast.Assign)
                         and any(isinstance(target, ast.Name) and target.id == "dtype" for target in node.targets)]
    if len(dtype_assignments) != 1:
        raise ValueError(f"Expected one VGGT dtype declaration, found {len(dtype_assignments)}")
    dtype_assignments[0].value = ast.IfExp(
        test=ast.Compare(left=ast.Name(id="device", ctx=ast.Load()), ops=[ast.Eq()], comparators=[ast.Constant("cpu")]),
        body=ast.Attribute(value=ast.Name(id="torch", ctx=ast.Load()), attr="float32", ctx=ast.Load()),
        orelse=ast.Attribute(value=ast.Name(id="torch", ctx=ast.Load()), attr="bfloat16", ctx=ast.Load()))
    model_loads = [node for node in ast.walk(module)
                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and isinstance(node.func.value, ast.Name) and node.func.value.id == "model"
                   and node.func.attr == "load_state_dict" and node.args]
    if len(model_loads) != 1 or not isinstance(model_loads[0].args[0], ast.Call):
        raise ValueError("Expected one VGGT checkpoint load")
    model_loads[0].args[0].keywords.append(ast.keyword(arg="map_location", value=ast.Name(id="device", ctx=ast.Load())))
    fusion_calls = [node for node in ast.walk(module)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "infer_uv_point_map_with_model"]
    if len(fusion_calls) != 1:
        raise ValueError(f"Expected one UV fusion helper call, found {len(fusion_calls)}")
    device_keywords = [kw for kw in fusion_calls[0].keywords if kw.arg == "device"]
    if len(device_keywords) != 1:
        raise ValueError("Expected one inference device keyword")
    device_keywords[0].value = ast.Name(id="device", ctx=ast.Load())
    model_index = module.body.index(model_device_moves[0])
    cast = ast.parse(
        "if os.environ.get('UVFF_AGGREGATOR_PRECISION', 'bf16') == 'bf16':\n"
        "    model.aggregator.to(dtype=torch.bfloat16)"
    ).body[0]
    module.body.insert(model_index + 1, cast)
    infer_pointmaps = [node for node in module.body
                       if isinstance(node, ast.FunctionDef) and node.name == "infer_point_maps"]
    if len(infer_pointmaps) != 1:
        raise ValueError(f"Expected one VGGT point-map function, found {len(infer_pointmaps)}")
    load_data_functions = [node for node in module.body
                           if isinstance(node, ast.FunctionDef) and node.name == "load_data"]
    if len(load_data_functions) != 1:
        raise ValueError(f"Expected one data loader, found {len(load_data_functions)}")
    image_lists = [node for node in ast.walk(load_data_functions[0])
                   if isinstance(node, ast.Expr)
                   and isinstance(node.value, ast.Call)
                   and isinstance(node.value.func, ast.Attribute)
                   and isinstance(node.value.func.value, ast.Name)
                   and node.value.func.value.id == "image_names"
                   and node.value.func.attr == "sort"]
    if len(image_lists) != 1:
        raise ValueError(f"Expected one sorted view list, found {len(image_lists)}")
    load_data_functions[0].body.insert(
        load_data_functions[0].body.index(image_lists[0]) + 1,
        ast.parse("image_names = select_source_views(image_names)").body[0])
    mask_reads = [node for node in ast.walk(load_data_functions[0])
                  if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "mask" for target in node.targets)
                  and isinstance(node.value, ast.Call)
                  and isinstance(node.value.func, ast.Attribute)
                  and isinstance(node.value.func.value, ast.Name)
                  and node.value.func.value.id == "np" and node.value.func.attr == "load"]
    if len(mask_reads) != 1:
        raise ValueError(f"Expected one per-view mask load, found {len(mask_reads)}")
    mask_parents = [node for node in ast.walk(load_data_functions[0])
                    if isinstance(node, (ast.For, ast.With)) and mask_reads[0] in node.body]
    if len(mask_parents) != 1:
        raise ValueError(f"Expected one mask-load loop, found {len(mask_parents)}")
    mask_parents[0].body.insert(
        mask_parents[0].body.index(mask_reads[0]) + 1,
        ast.parse("mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)").body[0])
    module.body.insert(0, ast.Import(names=[ast.alias(name="json")]))
    module.body.insert(1, ast.Import(names=[ast.alias(name="gc")]))
    pose_assignments = [node for node in ast.walk(infer_pointmaps[0])
                        if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == "pose_enc" for target in node.targets)]
    if len(pose_assignments) != 1:
        raise ValueError(f"Expected one VGGT camera-head call, found {len(pose_assignments)}")
    pose_parent = [node for node in ast.walk(infer_pointmaps[0])
                   if isinstance(node, ast.With) and pose_assignments[0] in node.body]
    if len(pose_parent) != 1:
        raise ValueError(f"Expected one containing VGGT inference context, found {len(pose_parent)}")
    pointmap_index = pose_parent[0].body.index(pose_assignments[0])
    cast_tokens = ast.parse(
        "aggregated_tokens_list = [tokens.float() for tokens in aggregated_tokens_list]"
    ).body
    pose_parent[0].body[pointmap_index:pointmap_index] = cast_tokens
    fusion_definitions = [
        node for node in module.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "fusion_net" for target in node.targets)
        and isinstance(node.value, ast.Call)
        and ((isinstance(node.value.func, ast.Name)
              and node.value.func.id == "MultiViewFusionCompletionNet")
             or (isinstance(node.value.func, ast.Attribute)
                 and isinstance(node.value.func.value, ast.Call)
                 and isinstance(node.value.func.value.func, ast.Name)
                 and node.value.func.value.func.id == "MultiViewFusionCompletionNet"))
    ]
    if len(fusion_definitions) != 1:
        raise ValueError(f"Expected one official fusion model construction, found {len(fusion_definitions)}")
    fusion_index = module.body.index(fusion_definitions[0])
    module.body[fusion_index] = ast.Assign(
        targets=[ast.Name(id="fusion_net", ctx=ast.Store())], value=ast.Constant(value=None))
    def uses_fusion_net(node: ast.AST) -> bool:
        value = node.value if isinstance(node, (ast.Assign, ast.Expr)) else None
        return (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and isinstance(value.func.value, ast.Name) and value.func.value.id == "fusion_net")

    module.body = [node for index, node in enumerate(module.body)
                   if index == fusion_index or not (
                       index > fusion_index and (
                           isinstance(node, ast.Assign)
                           and any(isinstance(target, ast.Name) and target.id == "ckpt" for target in node.targets)
                           or uses_fusion_net(node)
                       ))]
    functions = [node for node in module.body
                 if isinstance(node, ast.FunctionDef) and node.name == "infer_uv_point_map_with_model"]
    if len(functions) != 1:
        raise ValueError(f"Expected one UV fusion helper, found {len(functions)}")
    functions[0].body = [node for node in functions[0].body if not (
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and isinstance(node.value.func.value, ast.Name)
        and node.value.func.value.id == "model" and node.value.func.attr == "eval")]
    valid_stack = [node for node in functions[0].body
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "valid_mask_tensor" for target in node.targets)]
    if len(valid_stack) != 1:
        raise ValueError(f"Expected one canonical valid-mask stack, found {len(valid_stack)}")
    stack_index = functions[0].body.index(valid_stack[0])
    early_return = ast.parse(
        """
return {
    'input_uv_point_maps': pred_uv_tensor.detach().cpu().numpy(),
    'input_valid_masks': valid_mask_tensor.detach().cpu().numpy(),
    'selected_view_indices': selected,
}
        """
    ).body
    functions[0].body[stack_index + 1:stack_index + 1] = early_return
    save = ast.parse(
        """
cache_dir = os.path.join(os.environ['UVFF_SPARSE_CACHE_ROOT'], os.path.basename(base_path))
os.makedirs(cache_dir, exist_ok=True)
cache_path = os.path.join(cache_dir, 'input-uv.npz')
if not os.path.exists(cache_path):
    np.savez_compressed(
        cache_path,
        point_maps=result['input_uv_point_maps'].astype(np.float16),
        valid_masks=result['input_valid_masks'].astype(np.uint8),
        selected_view_indices=np.asarray(result['selected_view_indices'], dtype=np.uint8),
        source_view_indices=np.asarray(json.loads(os.environ['UVFF_SOURCE_VIEW_INDICES']), dtype=np.uint8),
        aggregator_precision=np.asarray(os.environ['UVFF_AGGREGATOR_PRECISION']),
    )
        """
    ).body
    index = parents[0].body.index(matches[0])
    save.append(ast.Continue())
    cleanup = ast.parse("del imgs, uvs, masks, point_maps, result\ntorch.cuda.empty_cache()\ngc.collect()").body
    parents[0].body[index + 1:index + 1] = save[:-1] + cleanup + save[-1:]
    return compile(ast.fix_missing_locations(module), filename, "exec")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(SUBJECT_ROOTS), required=True)
    parser.add_argument("--subjects", type=int, nargs="*")
    parser.add_argument("--views", type=int, nargs="+", default=[0, 2, 4],
                        help="Original sorted source-view indices; defaults to the symmetric three-view subset.")
    parser.add_argument("--aggregator-precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    subject_root = SUBJECT_ROOTS[args.split]
    available = sorted(int(path.name) for path in subject_root.iterdir() if path.is_dir())
    selected = available if args.subjects is None else args.subjects
    missing = sorted(set(selected) - set(available))
    if missing:
        raise FileNotFoundError(f"Subjects not staged for {args.split}: {missing}")
    if len(args.views) < 2 or len(set(args.views)) != len(args.views) or min(args.views) < 0:
        raise ValueError("Use at least two distinct nonnegative view indices")
    cache_name = args.split
    if tuple(args.views) != DEFAULT_VIEWS:
        cache_name += "-views-" + "-".join(map(str, args.views))
    if args.aggregator_precision != "bf16":
        cache_name += f"-{args.aggregator_precision}"
    cache_root = DATA / "uvfacefusion-sparse-inputs" / cache_name
    cache_root.mkdir(parents=True, exist_ok=True)
    todo = [subject for subject in selected
            if not (cache_root / str(subject) / "input-uv.npz").is_file()]
    print(f"Caching {len(todo)}/{len(selected)} subjects for {args.split}; official UVFaceFusion inference only.", flush=True)
    if not todo:
        return

    source_path = UVFF / "infer.py"
    code = patch_inference(source_path.read_text(encoding="utf-8"), str(source_path))
    paths = [str(subject_root / str(subject)) for subject in todo]
    os.environ["UVFF_SPARSE_CACHE_ROOT"] = str(cache_root)
    import json
    os.environ["UVFF_SOURCE_VIEW_INDICES"] = json.dumps(args.views)
    os.environ["UVFF_AGGREGATOR_PRECISION"] = args.aggregator_precision
    os.environ["UVFF_DEVICE"] = args.device
    select_source_views = lambda names: [names[index] for index in args.views]
    os.environ.pop("UVFACEFUSION_DIAGNOSTIC_ROOT", None)
    sys.path.insert(0, str(UVFF))
    try:
        __import__("open3d")
    except ModuleNotFoundError:
        from dense_ply_io import open3d_io_fallback
        sys.modules["open3d"] = open3d_io_fallback()
    if "nvdiffrast.torch" not in sys.modules:
        nvdiffrast = ModuleType("nvdiffrast")
        nvdiffrast.__path__ = []
        nvdiffrast_torch = ModuleType("nvdiffrast.torch")
        sys.modules["nvdiffrast"] = nvdiffrast
        sys.modules["nvdiffrast.torch"] = nvdiffrast_torch
        nvdiffrast.torch = nvdiffrast_torch
    old_cwd = Path.cwd()
    try:
        os.chdir(UVFF)
        sys.argv = [str(source_path), "--BASE_PATHS", ",".join(paths)]
        exec(code, {"__name__": "__main__", "__file__": str(source_path),
                    "select_source_views": select_source_views})
    finally:
        os.chdir(old_cwd)
    incomplete = [subject for subject in todo
                  if not (cache_root / str(subject) / "input-uv.npz").is_file()]
    if incomplete:
        raise RuntimeError(f"Official inference did not write caches for subjects: {incomplete}")
    print(f"Cached {len(todo)} subjects under {cache_root}", flush=True)


if __name__ == "__main__":
    main()

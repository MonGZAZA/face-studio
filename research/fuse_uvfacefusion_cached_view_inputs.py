"""Run UVFaceFusion's official fusion and mesh-export stages on its cached view inputs.

The cache contains the official per-view canonical UV point maps produced by
the BF16-weight VGGT path. Reusing them avoids loading the multi-gigabyte VGGT
aggregator a second time, and gives the candidate and baseline the same
per-view geometry input. The learned UVFaceFusion completion network,
template raster mask, blur, and UV-to-mesh sampler are the pinned upstream
implementations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import nvdiffrast.torch as dr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
UVFF = DATA / "UVFaceFusion"
sys.path.insert(0, str(UVFF))
sys.path.insert(0, str(ROOT / "research"))

from dense_ply_io import read_ply, write_ply  # noqa: E402
from models import MultiViewFusionCompletionNet  # noqa: E402
from reconstruct_mesh_utils import sample_uv_pointmap_local_masked  # noqa: E402
from utils import bake_pointmap_to_uv_nvdiffrast, masked_gaussian_blur  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, nargs="+", required=True)
    parser.add_argument("--cache", type=Path,
                        default=DATA / "uvfacefusion-sparse-inputs" / "validation-views-0-1-2")
    parser.add_argument("--output", type=Path,
                        default=DATA / "dense-benchmark" / "uvfacefusion" /
                                "realdenseface-three-view-matched-fusion-only")
    args = parser.parse_args()
    cache_root = args.cache if args.cache.is_absolute() else ROOT / args.cache
    output_root = args.output if args.output.is_absolute() else ROOT / args.output
    output_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    checkpoint = DATA / "dense-weights" / "fusion_net.pth"
    checkpoint_record = DATA / "dense-weights" / "fusion_net.pth.verified.json"
    mesh_path = UVFF / "assets" / "canonical_mesh_flame.ply"
    uv_path = UVFF / "assets" / "canonical_mesh_flame_uvs.npy"
    vertices, faces = read_ply(mesh_path)
    vertices = np.asarray(vertices, dtype=np.float32).copy()
    faces = np.asarray(faces, dtype=np.int64).copy()
    uv = np.load(uv_path, allow_pickle=False).astype(np.float32)
    if uv.shape != vertices.shape[:1] + (2,):
        raise ValueError(f"Canonical UV shape mismatch: {uv.shape} vs {vertices.shape}")

    model = MultiViewFusionCompletionNet(
        in_channels=3, out_channels=3, base_channels=48, use_mask=False,
        norm_type="gn", num_groups=8, use_output_residual=True,
    ).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    ctx = dr.RasterizeCudaContext(device="cuda")
    _, template_mask_t, _ = bake_pointmap_to_uv_nvdiffrast(
        torch.from_numpy(vertices).float().to(device),
        torch.from_numpy(faces).long().to(device),
        torch.from_numpy(uv).float().to(device),
        S=512, device=device, ctx=ctx,
    )
    template_mask = template_mask_t.detach().cpu().numpy().astype(bool)
    mask_t = template_mask_t.float()[None, None]
    uv_t = torch.from_numpy(uv).to(device)
    checkpoint_hash = sha256(checkpoint)
    verified = json.loads(checkpoint_record.read_text(encoding="utf-8"))
    if verified.get("sha256") != checkpoint_hash:
        raise ValueError("Fusion checkpoint hash differs from the verified benchmark weight")

    rows = []
    cohort_views: list[int] | None = None
    for subject in args.subjects:
        input_path = cache_root / str(subject) / "input-uv.npz"
        with np.load(input_path, allow_pickle=False) as saved:
            point_maps = saved["point_maps"].astype(np.float32)
            valid_masks = saved["valid_masks"].astype(np.uint8)
            source_views = saved["source_view_indices"].astype(int).tolist()
            selected_views = saved["selected_view_indices"].astype(int).tolist()
            precision = str(saved["aggregator_precision"].item())
        if len(source_views) < 2 or len(selected_views) != len(source_views) or precision != "bf16":
            raise ValueError(f"Subject {subject}: unexpected cached view metadata")
        if cohort_views is None:
            cohort_views = source_views
        if source_views != cohort_views:
            raise ValueError("Cached cohort mixes different source view sets")
        if point_maps.shape != (len(source_views), 512, 512, 3) or valid_masks.shape != (len(source_views), 512, 512):
            raise ValueError(f"Subject {subject}: unexpected cache shapes")

        pred = torch.from_numpy(point_maps).permute(0, 3, 1, 2).unsqueeze(0).to(device)
        masks = torch.from_numpy(valid_masks).unsqueeze(1).unsqueeze(0).float().to(device)
        with torch.inference_mode():
            out = model(pred, masks)[0].permute(1, 2, 0).float().cpu().numpy()
        out = masked_gaussian_blur(out, template_mask, ksize=3, sigma=0)
        sampled, vertex_support, _ = sample_uv_pointmap_local_masked(
            torch.from_numpy(out).to(device), template_mask_t, uv_t,
            radius=1, sigma=0.8,
        )
        mesh_vertices = sampled.detach().cpu().numpy()
        if not np.isfinite(mesh_vertices).all() or not np.all(vertex_support.detach().cpu().numpy() > 0):
            raise ValueError(f"Subject {subject}: invalid or unsupported output vertices")
        mesh_out = output_root / "meshes" / f"subject-{subject:03d}.ply"
        mesh_out.parent.mkdir(parents=True, exist_ok=True)
        write_ply(mesh_out, type("Mesh", (), {"vertices": mesh_vertices, "triangles": faces})())
        rows.append({
            "subject": subject,
            "mesh": str(mesh_out.relative_to(ROOT)),
            "meshSha256": sha256(mesh_out),
            "cachedInput": str(input_path.relative_to(ROOT)),
            "cachedInputSha256": sha256(input_path),
            "sourceViews": source_views,
            "fusionOrder": selected_views,
            "aggregatorPrecision": precision,
        })
        print(f"UVFaceFusion cached-input fusion complete: subject {subject}", flush=True)

    report = {
        "dataset": "RealDenseFace-Ava256 reused validation cohort",
        "method": "Official UVFaceFusion fusion network and UV-to-mesh output stages applied to the official per-view canonical UV caches; VGGT aggregator is reused from the frozen BF16 cache to avoid a second GPU load.",
        "inputViewIndices": cohort_views,
        "precision": "BF16-weight VGGT aggregator cached per-view point maps, stored as float16 then promoted to float32; official fusion network runs float32.",
        "fusionCheckpointSha256": checkpoint_hash,
        "canonicalTemplateSha256": {"mesh": sha256(mesh_path), "uv": sha256(uv_path)},
        "templateMaskPixelCount": int(template_mask.sum()),
        "subjects": len(rows),
        "rows": rows,
        "limitations": [
            "This reuses the exact cached per-view UV inputs used by the learned candidate, so it is a matched-input comparison of the fusion stage rather than a fresh end-to-end official inference run.",
            "Cached inputs use the project's BF16-weight VGGT aggregator and float16 cache storage; end-to-end FP32 versus BF16 parity is not established.",
            "The 11-person registered-FLAME validation subset is reused development data, not an independent final test.",
        ],
    }
    report_path = output_root / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(report_path), "subjects": len(rows),
                      "checkpointSha256": checkpoint_hash}, indent=2), flush=True)


if __name__ == "__main__":
    main()

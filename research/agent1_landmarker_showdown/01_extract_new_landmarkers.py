"""Step 1 — Local Extraction of Next-Gen Landmarkers (GLR-v4 Large & Sapiens-0.3B).

100% LOCAL Windows CPU / RTX 5050 Laptop GPU (< 3.0 GB VRAM, sequential single-model loading).
ZERO ground-truth label reads during extraction!
Saves resumable per-cohort .npz caches under artifacts/agent1_landmarker_showdown/caches/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CACHE_DIR,
    GLR_LOCAL_ART,
    WEIGHTS_DIR,
    crop_roi_rgb,
    load_cohort_entries,
    load_gnm_non_tongue_indices,
    load_rgb_checked,
)

# Add isolated ai_edge_litert runtime (read-only reuse)
sys.path.insert(0, str(GLR_LOCAL_ART / "runtime"))

ALL_COHORTS = ["rdf232", "rdf11", "ast96", "3dmdlab", "multiface", "panshot", "3dwf"]
GLR_LARGE_TFLITE = WEIGHTS_DIR / "glr_large" / "v4_0" / "tflite" / "glr_head_large" / "model.tflite"
GLR_LARGE_META = WEIGHTS_DIR / "glr_large" / "v4_0" / "tflite" / "glr_head_large" / "metadata.json"
SAPIENS_PT2 = WEIGHTS_DIR / "sapiens_03b" / "sapiens_0.3b_goliath_best_goliath_AP_573_torchscript.pt2"

# Sapiens Goliath 308-pt: indices 34..307 are the 274 face keypoints (official Goliath spec).
# We verify total K=308 at runtime and store the full 308 or face slice [34:308] + confidence.
SAPIENS_FACE_START = 34
SAPIENS_FACE_END = 308


def extract_glr_large(cohorts: list[str], num_threads: int = 8, limit: int | None = None, overwrite: bool = False) -> None:
    from ai_edge_litert.interpreter import Interpreter

    if not GLR_LARGE_TFLITE.exists():
        raise FileNotFoundError(f"Missing {GLR_LARGE_TFLITE}")
    meta = json.loads(GLR_LARGE_META.read_text(encoding="utf-8"))
    roi_cfg = meta["roi_info"]
    size = int(roi_cfg["roi_size"]["width"])
    exp = float(roi_cfg["expansion_factor"])
    keep_mask, vids, _ = load_gnm_non_tongue_indices()

    print(f"[GLR-Large] Loading {GLR_LARGE_TFLITE} (threads={num_threads})...", flush=True)
    t_load = time.perf_counter()
    runner = Interpreter(model_path=str(GLR_LARGE_TFLITE), num_threads=num_threads)
    predict = runner.get_signature_runner(meta["default_signature"])
    print(f"[GLR-Large] Loaded in {time.perf_counter()-t_load:.2f}s", flush=True)

    for cohort in cohorts:
        out_npz = CACHE_DIR / f"glr_large_{cohort}.npz"
        if out_npz.exists() and not overwrite and limit is None:
            print(f"[GLR-Large] Skipping existing {out_npz.name}", flush=True)
            continue
        entries = load_cohort_entries(cohort)
        if limit is not None:
            entries = entries[:limit]
        t0 = time.perf_counter()
        subjs, views, xys, vars_, mp_xys, origs, steps, ms_list = [], [], [], [], [], [], [], []
        for idx, e in enumerate(entries):
            rgb = load_rgb_checked(e)
            crop, origin, step = crop_roi_rgb(rgb, e["mp_xy"], size=size, expansion=exp)
            ti = time.perf_counter()
            res = predict(image=crop[None])
            ms = (time.perf_counter() - ti) * 1000.0
            xy_roi = res["landmarks_pixel"][0, keep_mask].astype(np.float64)
            var_roi = res["landmarks_variances"][0, keep_mask, 0].astype(np.float64)
            xy = xy_roi * step + origin
            var = var_roi * (step ** 2)
            assert np.isfinite(xy).all() and np.isfinite(var).all() and (var > 0).all()
            subjs.append(e["subject"])
            views.append(e["view"])
            xys.append(xy)
            vars_.append(var)
            mp_xys.append(e["mp_xy"])
            origs.append(origin)
            steps.append(step)
            ms_list.append(ms)
            if (idx + 1) % 25 == 0 or (idx + 1) == len(entries):
                print(f"  [GLR-Large][{cohort}] {idx+1}/{len(entries)} mean={np.mean(ms_list):.1f} ms/img elapsed={time.perf_counter()-t0:.1f}s", flush=True)

        if limit is None:
            np.savez_compressed(
                out_npz,
                subject=np.asarray(subjs),
                view=np.asarray(views, dtype=np.int64),
                gnm_vertex=vids,
                xy=np.asarray(xys, dtype=np.float64),
                variance=np.asarray(vars_, dtype=np.float64),
                mp_xy=np.asarray(mp_xys, dtype=np.float64),
                origin=np.asarray(origs, dtype=np.float64),
                step=np.asarray(steps, dtype=np.float64),
                inference_ms=np.asarray(ms_list, dtype=np.float64),
            )
            ledger = {
                "model": "glr_large",
                "cohort": cohort,
                "count": len(entries),
                "num_threads": num_threads,
                "mean_ms": float(np.mean(ms_list)),
                "median_ms": float(np.median(ms_list)),
                "total_s": float(time.perf_counter() - t0),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            out_npz.with_suffix(".json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
            print(f"[GLR-Large] Saved {out_npz.name}: {json.dumps(ledger)}", flush=True)
        else:
            print(f"[GLR-Large][SMOKE] {cohort} N={len(entries)} mean={np.mean(ms_list):.1f} ms/img median={np.median(ms_list):.1f} ms/img", flush=True)


def _sapiens_crop(rgb: np.ndarray, mp_xy: np.ndarray, out_h: int = 1024, out_w: int = 768, expand: float = 0.6) -> tuple[np.ndarray, np.ndarray, float]:
    """Square-ish padded crop centered on face box resized to (out_w, out_h) keeping aspect ratio."""
    lo = mp_xy.min(axis=0)
    hi = mp_xy.max(axis=0)
    center = (lo + hi) / 2.0
    box_h = float(hi[1] - lo[1]) * (1.0 + expand)
    box_w = float(hi[0] - lo[0]) * (1.0 + expand)
    aspect = out_w / float(out_h)
    if box_w / max(box_h, 1.0) > aspect:
        crop_w = box_w
        crop_h = crop_w / aspect
    else:
        crop_h = box_h
        crop_w = crop_h * aspect
    step = crop_w / float(out_w)
    origin = center - np.array([crop_w / 2.0, crop_h / 2.0], dtype=np.float64)
    transform = np.array([[1.0 / step, 0.0, -origin[0] / step], [0.0, 1.0 / step, -origin[1] / step]], dtype=np.float64)
    crop = cv2.warpAffine(rgb, transform, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return crop, origin, step


def _decode_heatmaps_subpx(heatmaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """heatmaps: (K, H, W). Return (xy [K, 2] in heatmap coords, conf [K]) with sub-pixel offset."""
    K, H, W = heatmaps.shape
    flat = heatmaps.reshape(K, -1)
    idx = np.argmax(flat, axis=1)
    conf = flat[np.arange(K), idx]
    py = (idx // W).astype(np.float64)
    px = (idx % W).astype(np.float64)
    # 1-step Taylor/sign refinement matching MMPose
    for k in range(K):
        ix, iy = int(px[k]), int(py[k])
        if 1 <= ix < W - 1 and 1 <= iy < H - 1:
            dx = float(heatmaps[k, iy, ix + 1] - heatmaps[k, iy, ix - 1])
            dy = float(heatmaps[k, iy + 1, ix] - heatmaps[k, iy - 1, ix])
            px[k] += np.sign(dx) * 0.25
            py[k] += np.sign(dy) * 0.25
    return np.stack([px, py], axis=1), conf.astype(np.float64)


def extract_sapiens03b(cohorts: list[str], limit: int | None = None, overwrite: bool = False) -> None:
    import torch

    if not SAPIENS_PT2.exists():
        raise FileNotFoundError(f"Missing {SAPIENS_PT2}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    print(f"[Sapiens-0.3B] Loading {SAPIENS_PT2} on {device}...", flush=True)
    t_load = time.perf_counter()
    model = torch.jit.load(str(SAPIENS_PT2), map_location=device)
    model.eval()
    # Cast to fp16 on CUDA for < 3.0 GB VRAM & high RTX 5050 throughput
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        model = model.to(dtype=dtype)
    print(f"[Sapiens-0.3B] Loaded in {time.perf_counter()-t_load:.2f}s (dtype={dtype})", flush=True)

    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 3, 1, 1)
    out_h, out_w = 1024, 768

    with torch.inference_mode():
        for cohort in cohorts:
            out_npz = CACHE_DIR / f"sapiens03b_{cohort}.npz"
            if out_npz.exists() and not overwrite and limit is None:
                print(f"[Sapiens-0.3B] Skipping existing {out_npz.name}", flush=True)
                continue
            entries = load_cohort_entries(cohort)
            if limit is not None:
                entries = entries[:limit]
            t0 = time.perf_counter()
            subjs, views, xys, confs, mp_xys, origs, steps, ms_list = [], [], [], [], [], [], [], []
            for idx, e in enumerate(entries):
                rgb = load_rgb_checked(e)
                crop, origin, step = _sapiens_crop(rgb, e["mp_xy"], out_h=out_h, out_w=out_w)
                x_np = crop.transpose(2, 0, 1)[None].astype(np.float32)
                x_np = (x_np - mean) / std
                x = torch.from_numpy(x_np).to(device=device, dtype=dtype)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ti = time.perf_counter()
                hm = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ms = (time.perf_counter() - ti) * 1000.0
                hm_np = hm[0].float().cpu().numpy()  # (K, H_hm, W_hm)
                K, hh, hw = hm_np.shape
                kp_hm, conf = _decode_heatmaps_subpx(hm_np)
                scale_x = float(out_w) / float(hw)
                scale_y = float(out_h) / float(hh)
                kp_crop = np.stack([kp_hm[:, 0] * scale_x, kp_hm[:, 1] * scale_y], axis=1)
                kp_img = kp_crop * step + origin
                if K >= SAPIENS_FACE_END:
                    kp_img = kp_img[SAPIENS_FACE_START:SAPIENS_FACE_END]
                    conf = conf[SAPIENS_FACE_START:SAPIENS_FACE_END]
                subjs.append(e["subject"])
                views.append(e["view"])
                xys.append(kp_img)
                confs.append(conf)
                mp_xys.append(e["mp_xy"])
                origs.append(origin)
                steps.append(step)
                ms_list.append(ms)
                if (idx + 1) % 50 == 0 or (idx + 1) == len(entries):
                    vram_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
                    print(f"  [Sapiens-0.3B][{cohort}] {idx+1}/{len(entries)} mean={np.mean(ms_list):.1f} ms/img vram={vram_mb:.0f} MB elapsed={time.perf_counter()-t0:.1f}s", flush=True)

            peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
            if limit is None:
                np.savez_compressed(
                    out_npz,
                    subject=np.asarray(subjs),
                    view=np.asarray(views, dtype=np.int64),
                    xy=np.asarray(xys, dtype=np.float64),
                    confidence=np.asarray(confs, dtype=np.float64),
                    mp_xy=np.asarray(mp_xys, dtype=np.float64),
                    origin=np.asarray(origs, dtype=np.float64),
                    step=np.asarray(steps, dtype=np.float64),
                    inference_ms=np.asarray(ms_list, dtype=np.float64),
                )
                ledger = {
                    "model": "sapiens03b",
                    "cohort": cohort,
                    "count": len(entries),
                    "dtype": str(dtype),
                    "peak_vram_mb": float(peak_vram_mb),
                    "mean_ms": float(np.mean(ms_list)),
                    "median_ms": float(np.median(ms_list)),
                    "total_s": float(time.perf_counter() - t0),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                out_npz.with_suffix(".json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
                print(f"[Sapiens-0.3B] Saved {out_npz.name}: {json.dumps(ledger)}", flush=True)
            else:
                print(f"[Sapiens-0.3B][SMOKE] {cohort} N={len(entries)} K_saved={xys[0].shape[0]} mean={np.mean(ms_list):.1f} ms/img vram={peak_vram_mb:.0f} MB", flush=True)

    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["glr_large", "sapiens03b"])
    parser.add_argument("--cohorts", nargs="+", default=ALL_COHORTS)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.model == "glr_large":
        extract_glr_large(args.cohorts, num_threads=args.threads, limit=args.limit, overwrite=args.overwrite)
    elif args.model == "sapiens03b":
        extract_sapiens03b(args.cohorts, limit=args.limit, overwrite=args.overwrite)


if __name__ == "__main__":
    main()

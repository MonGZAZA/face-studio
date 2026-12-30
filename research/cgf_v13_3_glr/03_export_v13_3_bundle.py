"""Step 3 — Export Browser-Ready CGF-Net v13.3-GLR Float16 Bundle (<= 0.65 MB) & Golden Parity Fixture."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_2_glr"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
_s2_v132 = import_module("02_train_v13_2_cv")
_s2 = import_module("02_train_v13_3_cv")

V13_2_ART = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_3_glr"
READY_DIR = OUT_DIR / "READY_FOR_BROWSER"
READY_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    frozen_pt = OUT_DIR / "CGF-v13.3-GLR-Frozen.pt"
    ck = torch.load(frozen_pt, map_location="cpu", weights_only=False)
    frozen_sha = sha256_file(frozen_pt)
    b0 = ck["fold_bundles"][0]
    nasal_w = ck["nasal_w"].astype(np.float32)

    tensors: list[tuple[str, np.ndarray]] = [
        ("x_mu", b0["x_mu"].astype(np.float32)),
        ("x_sd", b0["x_sd"].astype(np.float32)),
        ("U_rrr", b0["U_rrr"].astype(np.float32)),
        ("V_rrr", b0["V_rrr"].astype(np.float32)),
        ("b_rrr", b0["b_rrr"].astype(np.float32)),
        ("g_bar_phys", b0["g_bar_phys"].astype(np.float32)),
        ("n_mu", b0["n_mu"].astype(np.float32)),
        ("n_sd", b0["n_sd"].astype(np.float32)),
        ("s_mu", b0["s_mu"].astype(np.float32)),
        ("s_sd", b0["s_sd"].astype(np.float32)),
        ("nasal_w", nasal_w),
    ]
    for k, v in b0["model_state"].items():
        tensors.append((f"net.{k}", v.numpy().astype(np.float32)))

    blobs, spec, offset = [], [], 0
    for name, arr in tensors:
        raw = arr.astype(np.float16).tobytes()
        spec.append({"name": name, "shape": list(arr.shape), "dtype": "float16", "byteOffset": offset, "byteLength": len(raw), "kb": round(len(raw) / 1024.0, 2)})
        blobs.append(raw)
        offset += len(raw)

    bin_path = READY_DIR / "cgf-net-v13.3-glr.bin"
    bin_bytes = b"".join(blobs)
    bin_path.write_bytes(bin_bytes)
    bin_mb = len(bin_bytes) / (1024.0 * 1024.0)
    bin_sha = sha256_file(bin_path)

    # Parity check FP16 vs FP32 + exact has_rgb=0 delta on 3 RDF-232 OOF subjects
    me_cache = dict(np.load(OUT_DIR / "v13_3_multienv_dev_cache.npz", allow_pickle=False))
    canon_663 = np.load(V13_2_ART / "W_geo_canonical_v13_2.npz", allow_pickle=False)["canon_663"].astype(np.float32)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    tmpl_np = cgf_cache["template"].astype(np.float32)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    sh9_npz = np.load(_s2.SH9_PATH, allow_pickle=False)
    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    sh9_map = {int(s): i for i, s in enumerate(sh9_npz["tr_subject"].astype(np.int64))}

    X_geom, X0, zcam, nobs = _s2_v132.build_pose_inv_features(me_cache, "env0_clean5", canon_663)
    idx3 = [0, 1, 2]
    sh9_3 = np.stack([sh9_npz["tr_features"][sh9_map[int(tr_sids[i])]] for i in idx3]).astype(np.float32)
    sh9_sum3 = np.concatenate([sh9_3.mean(axis=1), sh9_3.std(axis=1)], axis=1).astype(np.float32)
    use_sh9 = ck["selected_arm"].startswith("arm3")

    def _run(d: dict[str, np.ndarray], sh_in: np.ndarray | None, hr: float) -> np.ndarray:
        Xn = np.clip((X_geom[idx3] - d["x_mu"]) / d["x_sd"], -6.0, 6.0)
        z_t = torch.from_numpy((Xn @ d["U_rrr"]).astype(np.float32))
        no_t = torch.from_numpy(np.clip((nobs[idx3] - d["n_mu"]) / d["n_sd"], -5.0, 5.0).astype(np.float32))
        zc_t = torch.from_numpy(zcam[idx3].astype(np.float32))
        nw_t = torch.from_numpy(d["nasal_w"].astype(np.float32))
        V_t = torch.from_numpy(d["V_rrr"].astype(np.float32))
        b_t = torch.from_numpy(d["b_rrr"].astype(np.float32))
        sh_t = torch.from_numpy(np.clip((sh_in - d["s_mu"]) / d["s_sd"], -5.0, 5.0).astype(np.float32)) if sh_in is not None else None
        net = _s2.CGFv13_3Net(ck["rank_rrr"], ck["rank_gauge"], 16, sh9_dim=ck["sh9_dim"], use_gauge=True, use_nasal=True, use_sh9=use_sh9)
        net.load_state_dict({k[4:]: torch.from_numpy(v.astype(np.float32)) for k, v in d.items() if k.startswith("net.")})
        net.eval()
        with torch.no_grad():
            d_p, d_g, a_g, d_s = net(z_t, no_t, zc_t, nw_t, V_t, b_t, sh9=sh_t, has_rgb=hr, sh9_norm_q90=float(b0["sh9_q90"]))
            pred = X0[idx3] + d["g_bar_phys"] + d_p.numpy() + (a_g.view(-1, 1, 1).numpy() * d_g.numpy()) + d_s.numpy()
        return _s2_v132.apply_eiv_tip_slope_cal(pred, float(b0["tip_gt_mu"]), float(b0["tip_gain"]), d["nasal_w"].astype(np.float32))

    fp32_d = {name: arr for name, arr in tensors}
    fp16_d = {name: arr.astype(np.float16).astype(np.float32) for name, arr in tensors}
    out_32 = _run(fp32_d, sh9_sum3, 1.0 if use_sh9 else 0.0)
    out_16 = _run(fp16_d, sh9_sum3, 1.0 if use_sh9 else 0.0)
    out_16_norgb_a = _run(fp16_d, np.random.randn(*sh9_sum3.shape).astype(np.float32) * 10.0, 0.0)
    out_16_norgb_b = _run(fp16_d, None, 0.0)
    rgb0_diff_mm = float(np.max(np.abs(out_16_norgb_a - out_16_norgb_b)) * 10.0)
    assert rgb0_diff_mm == 0.0, f"has_rgb=0 mismatch: {rgb0_diff_mm}"
    max_diff_mm = float(np.max(np.abs(out_16 - out_32)) * 10.0)
    safe_16, ret_16, flips_16 = _s2_v132.localized_zero_flip_guard(out_16, tmpl_np, faces_np)

    meta = {
        "version": "cgf-net-v13.3-glr",
        "selectedArm": ck["selected_arm"],
        "rankRrr": int(ck["rank_rrr"]),
        "rankGauge": int(ck["rank_gauge"]),
        "sh9Dim": int(ck["sh9_dim"]),
        "useSh9": use_sh9,
        "sh9Q90": round(float(b0["sh9_q90"]), 4),
        "tipGain": float(b0["tip_gain"]),
        "tipGtMuMm": float(b0["tip_gt_mu"]),
        "f17Scale": float(b0["f17_scale"]),
        "binBytes": len(bin_bytes),
        "binMb": round(bin_mb, 4),
        "binSha256": bin_sha,
        "frozenSha256": frozen_sha,
        "conformalQ90Mm": round(float(ck["conformal_q90_mm"]), 4),
        "fp16VsFp32MaxVertexDiffMm": round(max_diff_mm, 5),
        "hasRgb0MaxDeltaMm": rgb0_diff_mm,
        "goldenGuardRetention": round(ret_16, 4),
        "goldenFlips": flips_16,
        "license": "Apache-2.0",
    }
    (READY_DIR / "cgf-net-v13.3-glr.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (READY_DIR / "tensor_spec.json").write_text(json.dumps({"totalBytes": len(bin_bytes), "tensors": spec}, indent=2) + "\n", encoding="utf-8")
    (READY_DIR / "golden_parity_fixture.json").write_text(json.dumps({
        "subjectIds": [int(tr_sids[i]) for i in idx3],
        "expectedFp16MaxDiffVsFp32Mm": round(max_diff_mm, 5),
        "expectedHasRgb0DeltaMm": rgb0_diff_mm,
        "expectedFlips": flips_16,
        "samples": [{"subjectId": int(tr_sids[i]), "zCam": np.round(zcam[i], 6).tolist(), "nasalObs": np.round(nobs[i], 6).tolist(), "expectedMeshCmFlat": np.round(safe_16[k].reshape(-1), 5).tolist()} for k, i in enumerate(idx3)],
    }) + "\n", encoding="utf-8")
    print(f"[Step 3 Export] DONE in {time.perf_counter()-t0:.2f}s | bin={bin_mb:.4f} MB ({len(bin_bytes)} B) | fp16MaxDiff={max_diff_mm:.5f} mm | rgb0={rgb0_diff_mm} | flips={flips_16}", flush=True)


if __name__ == "__main__":
    main()

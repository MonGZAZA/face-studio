"""Step 1: Side-by-side tensor trace on Subject 0 of RDF-11 and AST-Face.

Compares:
  (A) Cache tensors in research-data/cgf-geometric-cache.npz
  (B) Live TS fuseShape (perspective=false, perspective=true, irisPerspectiveTrial)
      and current cgfProduction.ts output
  (C) Physical scale ratios between CANONICAL_POSITIONS and RDF-11 FLAME scan ground truth
  (D) AST-Face (n=96) 2-view vs 5-view B0 vs CGF-v11.2
"""
from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research-data"
ART = ROOT / "artifacts"
OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "subject0_trace.json"

NODE_RUNNER = r'''
import { createServer } from 'vite';
import { readFile, writeFile } from 'node:fs/promises';

const inputPath = process.argv[2];
const outputPath = process.argv[3];
const payload = JSON.parse(await readFile(inputPath, 'utf8'));

const s = await createServer({
  configFile: false,
  root: process.cwd(),
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'error',
});

try {
  const { fuseShape } = await s.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { irisPerspectiveTrial } = await s.ssrLoadModule('/src/research/irisPerspectiveTrial.ts');
  const { maybeApplyCgfNetV10 } = await s.ssrLoadModule('/src/reconstruct/cgfProduction.ts');
  const { parseCgfBinaryModel } = await s.ssrLoadModule('/src/research/cgfNetProd.ts');
  const { CANONICAL_POSITIONS } = await s.ssrLoadModule('/src/data/canonicalFace.ts');

  const meta = JSON.parse(await readFile('public/models/cgf-net-v11.2.meta.json', 'utf8'));
  const bin = await readFile('public/models/cgf-net-v11.2.bin');
  const model = parseCgfBinaryModel(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
  if (!model) throw new Error('Failed to load cgf-net-v11.2.bin');

  function runCase(c) {
    const views = c.landmarks.map((lm, i) => ({
      landmarks: new Float32Array(lm),
      width: c.sizes[i][0],
      height: c.sizes[i][1],
      weight: 1,
    }));
    const fOrtho = fuseShape(views, { perspective: false });
    const fPersp = fuseShape(views, { perspective: true });
    const fIris = views.length === 5 ? irisPerspectiveTrial(views, fOrtho.positions, { perspective: true }) : null;
    return { views, fOrtho, fPersp, fIris };
  }

  const out = { canonical_positions: Array.from(CANONICAL_POSITIONS) };

  // RDF-11 Subject 0 (subject id 1)
  {
    const c = payload.rdf0;
    const { views, fOrtho, fPersp, fIris } = runCase(c);
    const predOrtho = await maybeApplyCgfNetV10(views, fOrtho, 0, false, model, undefined, 'cgf-net-v10');
    const predPersp = await maybeApplyCgfNetV10(views, fPersp, 0, true, model, undefined, 'cgf-net-v10');
    out.rdf0 = {
      subject: c.subject,
      sizes: c.sizes,
      lm_count_per_view: views.map(v => v.landmarks.length / 3),
      ortho: {
        positions: Array.from(fOrtho.positions),
        scaleSource: fOrtho.scaleSource,
        meanResidualCm: fOrtho.meanResidualCm,
        alignments: fOrtho.alignments.map(a => ({ yawDeg: a.yawDeg, pitchDeg: a.pitchDeg, rollDeg: a.rollDeg, s: a.sim.s, R: Array.from(a.sim.R), t: Array.from(a.sim.t) })),
        pred: { engine: predOrtho.engine, positions: Array.from(predOrtho.positions), stats: predOrtho.statsPatch },
      },
      persp: {
        positions: Array.from(fPersp.positions),
        scaleSource: fPersp.scaleSource,
        meanResidualCm: fPersp.meanResidualCm,
        pred: { engine: predPersp.engine, positions: Array.from(predPersp.positions), stats: predPersp.statsPatch },
      },
      iris: fIris ? { positions: Array.from(fIris) } : null,
    };
  }

  // AST-Face Subject 0
  {
    const c = payload.ast0;
    const { views, fOrtho, fPersp, fIris } = runCase(c);
    const predOrtho = await maybeApplyCgfNetV10(views, fOrtho, 0, false, model, undefined, 'cgf-net-v10');
    const predPersp = await maybeApplyCgfNetV10(views, fPersp, 0, true, model, undefined, 'cgf-net-v10');
    out.ast0 = {
      subject: c.subject,
      sizes: c.sizes,
      lm_count_per_view: views.map(v => v.landmarks.length / 3),
      ortho: {
        positions: Array.from(fOrtho.positions),
        scaleSource: fOrtho.scaleSource,
        meanResidualCm: fOrtho.meanResidualCm,
        alignments: fOrtho.alignments.map(a => ({ yawDeg: a.yawDeg, pitchDeg: a.pitchDeg, rollDeg: a.rollDeg, s: a.sim.s, R: Array.from(a.sim.R), t: Array.from(a.sim.t) })),
        pred: { engine: predOrtho.engine, positions: Array.from(predOrtho.positions), stats: predOrtho.statsPatch },
      },
      persp: {
        positions: Array.from(fPersp.positions),
        scaleSource: fPersp.scaleSource,
        meanResidualCm: fPersp.meanResidualCm,
        pred: { engine: predPersp.engine, positions: Array.from(predPersp.positions), stats: predPersp.statsPatch },
      },
      iris: fIris ? { positions: Array.from(fIris) } : null,
    };
  }

  await writeFile(outputPath, JSON.stringify(out));
} finally {
  await s.close();
}
'''


def umeyama(src: np.ndarray, dst: np.ndarray, allow_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    sc = src.mean(axis=0)
    dc = dst.mean(axis=0)
    S0 = src - sc
    D0 = dst - dc
    cov = D0.T @ S0 / len(src)
    u, sig, vt = np.linalg.svd(cov)
    d = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        d[2, 2] = -1.0
    R = u @ d @ vt
    if allow_scale:
        var_s = max(float(np.mean(np.sum(S0 * S0, axis=1))), 1e-12)
        s = float(np.sum(sig * np.diag(d)) / var_s)
    else:
        s = 1.0
    t = dc - s * (R @ sc)
    aligned = s * (src @ R.T) + t
    return s, R, t, aligned


def rmse_mm(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    # inputs in cm
    diff = (a - b) * 10.0
    raw = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
    _, _, _, a6 = umeyama(a, b, allow_scale=False)
    r6 = float(np.sqrt(np.mean(np.sum(((a6 - b) * 10.0) ** 2, axis=1))))
    s7, _, _, a7 = umeyama(a, b, allow_scale=True)
    r7 = float(np.sqrt(np.mean(np.sum(((a7 - b) * 10.0) ** 2, axis=1))))
    return {"raw_mm": raw, "rigid6_mm": r6, "sim7_mm": r7, "sim7_scale": s7}


def meas_mm(pts_cm: np.ndarray) -> dict[str, float]:
    icd = float(np.linalg.norm(pts_cm[133] - pts_cm[362]) * 10.0)
    alar = float(np.linalg.norm(pts_cm[129] - pts_cm[358]) * 10.0)
    eye_c_ipd = float(np.linalg.norm(0.5 * (pts_cm[33] + pts_cm[133]) - 0.5 * (pts_cm[263] + pts_cm[362])) * 10.0)
    face_w = float(np.linalg.norm(pts_cm[234] - pts_cm[454]) * 10.0)
    return {"icd_mm": icd, "alar_mm": alar, "alar_icd_ratio": alar / max(icd, 1e-8), "eye_c_ipd_mm": eye_c_ipd, "face_w_mm": face_w}


def main() -> None:
    t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()

    # Load RDF-11 Subject 0 (subject 1)
    rdf_doc = json.loads((DATA / "realdenseface-face-studio-landmarks.json").read_text(encoding="utf-8"))
    rdf_grouped: dict[int, list[dict]] = {}
    for row in rdf_doc["rows"]:
        rdf_grouped.setdefault(int(row["subject"]), []).append(row)
    rdf_s0_views = sorted(rdf_grouped[1], key=lambda x: x["view"])
    rdf_s0_payload = {
        "subject": 1,
        "landmarks": [np.asarray(r["landmarks"], dtype=np.float32).reshape(-1).tolist() for r in rdf_s0_views],
        "sizes": [[int(r.get("width", 512)), int(r.get("height", 512))] for r in rdf_s0_views],
    }
    # Try actual image sizes from RUN directory using PNG header (zero cv2 dependency)
    import struct
    def png_size(path: Path) -> tuple[int, int] | None:
        if not path.exists():
            return None
        with path.open("rb") as f:
            sig = f.read(24)
        if len(sig) < 24 or sig[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        w, h = struct.unpack(">II", sig[16:24])
        return int(w), int(h)

    rdf_img_dir = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/input"
    if rdf_img_dir.exists():
        sizes = []
        for r in rdf_s0_views:
            sz = png_size(rdf_img_dir / f"001_{int(r['view'])}.png")
            if sz is not None:
                sizes.append([sz[0], sz[1]])
        if len(sizes) == 5:
            rdf_s0_payload["sizes"] = sizes

    # Load AST-Face Subject 0
    ast_doc = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    ast_pred_subjects = [int(x) for x in np.load(ART / "cgf_v11_2_ast_predictions.npz")["subjects"]]
    ast_s0_id = ast_pred_subjects[0]
    ast_row = next(r for r in ast_doc["rows"] if int(r["subject"]) == ast_s0_id)
    ast_img_dir = DATA / "dense-benchmark/uvfacefusion/all/input"
    ast_sizes = []
    for v in range(5):
        sz = png_size(ast_img_dir / f"{ast_s0_id:03d}_{v}.png")
        if sz is not None:
            ast_sizes.append([sz[0], sz[1]])
    if len(ast_sizes) != 5:
        ast_sizes = [[512, 512]] * 5
    ast_s0_payload = {
        "subject": ast_s0_id,
        "landmarks": [np.asarray(lm, dtype=np.float32).reshape(-1).tolist() for lm in ast_row["landmarks"]],
        "sizes": ast_sizes,
    }

    in_path = OUT_DIR / "_tmp_trace_in.json"
    out_path = OUT_DIR / "_tmp_trace_out.json"
    runner_path = OUT_DIR / "_tmp_trace_runner.mjs"
    in_path.write_text(json.dumps({"rdf0": rdf_s0_payload, "ast0": ast_s0_payload}), encoding="utf-8")
    runner_path.write_text(NODE_RUNNER, encoding="utf-8")

    subprocess.run(["node", str(runner_path), str(in_path), str(out_path)], cwd=ROOT, check=True)
    live = json.loads(out_path.read_text(encoding="utf-8"))

    # Load cache
    cache = np.load(DATA / "cgf-geometric-cache.npz", allow_pickle=True)
    rdf_subjs = [int(x) for x in cache["va_b_subject"]]
    ci0 = rdf_subjs.index(1) if 1 in rdf_subjs else 0
    c_m_full = cache["va_b_m_full"][ci0].astype(np.float64)
    c_target = cache["va_b_target"][ci0].astype(np.float64)
    c_d_rays = cache["va_b_d_rays"][ci0].astype(np.float64)
    c_X_views = cache["va_b_X_views"][ci0].astype(np.float64)
    c_vis = cache["va_b_vis"][ci0].astype(np.float64)
    c_ref_ratio = float(cache["va_b_ref_ratio"][ci0])
    canon = np.asarray(live["canonical_positions"], dtype=np.float64).reshape(468, 3)

    # Compare RDF-11 Subject 0
    r_ortho = np.asarray(live["rdf0"]["ortho"]["positions"], dtype=np.float64).reshape(468, 3)
    r_persp = np.asarray(live["rdf0"]["persp"]["positions"], dtype=np.float64).reshape(468, 3)
    r_iris = np.asarray(live["rdf0"]["iris"]["positions"], dtype=np.float64).reshape(468, 3) if live["rdf0"]["iris"] else None
    r_pred_o = np.asarray(live["rdf0"]["ortho"]["pred"]["positions"], dtype=np.float64).reshape(468, 3)
    r_pred_p = np.asarray(live["rdf0"]["persp"]["pred"]["positions"], dtype=np.float64).reshape(468, 3)

    # Compare d_rays in current cgfProduction.ts vs cache
    live_d_rays = []
    for a in live["rdf0"]["ortho"]["alignments"]:
        yw = np.deg2rad(a["yawDeg"])
        pt = np.deg2rad(a["pitchDeg"])
        v = np.array([np.sin(yw) * np.cos(pt), np.sin(pt), np.cos(yw) * np.cos(pt)], dtype=np.float64)
        v /= max(np.linalg.norm(v), 1e-8)
        live_d_rays.append(v)
    live_d_rays = np.asarray(live_d_rays)
    d_ray_cos = [float(np.dot(live_d_rays[i], c_d_rays[i])) for i in range(5)]

    # RDF-11 frontier comparison JSON (scan ground truth)
    rdf_comp = json.loads((ART / "v11_2_realdenseface_frontier_comparison.json").read_text(encoding="utf-8"))
    scan_icds = np.asarray([r["scanIcdMm"] for r in rdf_comp["rows"]], dtype=np.float64)
    scan_alars = np.asarray([r["scanAlarWidthMm"] for r in rdf_comp["rows"]], dtype=np.float64)
    disp_icds = np.asarray([r["v11_2DisplayedIcdMm"] for r in rdf_comp["rows"]], dtype=np.float64)
    disp_alars = np.asarray([r["v11_2DisplayedAlarWidthMm"] for r in rdf_comp["rows"]], dtype=np.float64)
    tgt_icds = np.linalg.norm(cache["va_b_target"][:, 133] - cache["va_b_target"][:, 362], axis=1) * 10.0
    tgt_alars = np.linalg.norm(cache["va_b_target"][:, 129] - cache["va_b_target"][:, 358], axis=1) * 10.0
    canon_meas = meas_mm(canon)

    # AST-Face Subject 0
    a_ortho = np.asarray(live["ast0"]["ortho"]["positions"], dtype=np.float64).reshape(468, 3)
    a_persp = np.asarray(live["ast0"]["persp"]["positions"], dtype=np.float64).reshape(468, 3)
    a_iris = np.asarray(live["ast0"]["iris"]["positions"], dtype=np.float64).reshape(468, 3) if live["ast0"]["iris"] else None
    a_pred_o = np.asarray(live["ast0"]["ortho"]["pred"]["positions"], dtype=np.float64).reshape(468, 3)
    a_pred_p = np.asarray(live["ast0"]["persp"]["pred"]["positions"], dtype=np.float64).reshape(468, 3)

    # Check AST-Face cache predictions
    ast_npz = np.load(ART / "cgf_v11_2_ast_predictions.npz")
    ast_keys = list(ast_npz.keys())

    # Check existing browser AST pairs
    ast_pairs = np.fromfile(ART / "cgf_v11_2_browser_ast_pairs.f32", dtype="<f4").reshape(-1, 2, 468, 3)
    ast_pair_summary = {
        "n_subjects": int(ast_pairs.shape[0]),
        "b0_mean_icd_mm": float(np.mean(np.linalg.norm(ast_pairs[:, 0, 133] - ast_pairs[:, 0, 362], axis=1) * 10.0)),
        "v11_2_mean_icd_mm": float(np.mean(np.linalg.norm(ast_pairs[:, 1, 133] - ast_pairs[:, 1, 362], axis=1) * 10.0)),
        "b0_mean_alar_mm": float(np.mean(np.linalg.norm(ast_pairs[:, 0, 129] - ast_pairs[:, 0, 358], axis=1) * 10.0)),
        "v11_2_mean_alar_mm": float(np.mean(np.linalg.norm(ast_pairs[:, 1, 129] - ast_pairs[:, 1, 358], axis=1) * 10.0)),
    }

    report = {
        "started_at": started_at,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "canonical_template": canon_meas,
        "rdf11_population_scale": {
            "scan_icd_mm_mean": float(scan_icds.mean()),
            "scan_alar_mm_mean": float(scan_alars.mean()),
            "flame_tgt_icd_mm_mean": float(tgt_icds.mean()),
            "flame_tgt_alar_mm_mean": float(tgt_alars.mean()),
            "v11_2_disp_icd_mm_mean": float(disp_icds.mean()),
            "v11_2_disp_alar_mm_mean": float(disp_alars.mean()),
            "ratio_scan_icd_over_disp_icd": float(np.mean(scan_icds / disp_icds)),
            "ratio_scan_icd_over_flame_tgt_icd": float(np.mean(scan_icds / tgt_icds)),
            "ratio_scan_alar_over_flame_tgt_alar": float(np.mean(scan_alars / tgt_alars)),
            "ratio_scan_icd_over_canon_icd": float(scan_icds.mean() / canon_meas["icd_mm"]),
            "ratio_scan_alar_over_canon_alar": float(scan_alars.mean() / canon_meas["alar_mm"]),
        },
        "rdf0": {
            "subject": 1,
            "sizes": live["rdf0"]["sizes"],
            "lm_count_per_view": live["rdf0"]["lm_count_per_view"],
            "cache_ref_ratio": c_ref_ratio,
            "cache_m_full_meas": meas_mm(c_m_full),
            "cache_target_meas": meas_mm(c_target),
            "scan_s0_meas": {
                "icd_mm": float(scan_icds[0]),
                "alar_mm": float(scan_alars[0]),
                "ratio": float(rdf_comp["rows"][0]["scanRatio"]),
            },
            "ortho_vs_cache_m_full": rmse_mm(r_ortho, c_m_full),
            "ortho_vs_cache_target": rmse_mm(r_ortho, c_target),
            "persp_vs_cache_m_full": rmse_mm(r_persp, c_m_full),
            "persp_vs_cache_target": rmse_mm(r_persp, c_target),
            "iris_vs_cache_m_full": rmse_mm(r_iris, c_m_full) if r_iris is not None else None,
            "iris_vs_cache_target": rmse_mm(r_iris, c_target) if r_iris is not None else None,
            "pred_ortho_vs_cache_target": rmse_mm(r_pred_o, c_target),
            "pred_persp_vs_cache_target": rmse_mm(r_pred_p, c_target),
            "ortho_scale_source": live["rdf0"]["ortho"]["scaleSource"],
            "persp_scale_source": live["rdf0"]["persp"]["scaleSource"],
            "ortho_norm_ratio_vs_cache": float(np.linalg.norm(r_ortho) / np.linalg.norm(c_m_full)),
            "persp_norm_ratio_vs_cache": float(np.linalg.norm(r_persp) / np.linalg.norm(c_m_full)),
            "ortho_meas": meas_mm(r_ortho),
            "persp_meas": meas_mm(r_persp),
            "pred_ortho_stats": live["rdf0"]["ortho"]["pred"]["stats"],
            "pred_persp_stats": live["rdf0"]["persp"]["pred"]["stats"],
            "d_ray_cos_current_vs_cache": d_ray_cos,
            "cache_d_rays": c_d_rays.tolist(),
            "live_d_rays_current": live_d_rays.tolist(),
        },
        "ast0": {
            "subject": ast_s0_id,
            "sizes": live["ast0"]["sizes"],
            "lm_count_per_view": live["ast0"]["lm_count_per_view"],
            "ortho_scale_source": live["ast0"]["ortho"]["scaleSource"],
            "persp_scale_source": live["ast0"]["persp"]["scaleSource"],
            "ortho_meas": meas_mm(a_ortho),
            "persp_meas": meas_mm(a_persp),
            "pred_ortho_stats": live["ast0"]["ortho"]["pred"]["stats"],
            "pred_persp_stats": live["ast0"]["persp"]["pred"]["stats"],
            "ast_npz_keys": ast_keys,
            "ast_browser_pair_summary": ast_pair_summary,
        },
    }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    # Cleanup temp files
    in_path.unlink(missing_ok=True)
    out_path.unlink(missing_ok=True)
    runner_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

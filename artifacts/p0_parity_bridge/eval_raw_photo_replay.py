"""Step 3: End-to-end raw-photo replay benchmark (Before vs After) on RDF-11, AST-Face (n=96), and N in {2,3,4}."""
from __future__ import annotations

import json
import struct
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research-data"
ART = ROOT / "artifacts"
OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "eval_replay_results.json"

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
  const { buildCgfV10Input, maybeApplyCgfNetV10 } = await s.ssrLoadModule('/src/reconstruct/cgfProduction.ts');
  const { parseCgfBinaryModel } = await s.ssrLoadModule('/src/research/cgfNetProd.ts');

  const meta = JSON.parse(await readFile('public/models/cgf-net-v11.2.meta.json', 'utf8'));
  const bin = await readFile('public/models/cgf-net-v11.2.bin');
  const model = parseCgfBinaryModel(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
  if (!model) throw new Error('Failed to load cgf-net-v11.2.bin');

  // 1. RDF-11
  const rdfResults = [];
  for (const r of payload.rdf) {
    const views = r.landmarks.map((lm, i) => ({
      landmarks: new Float32Array(lm),
      width: r.sizes[i][0],
      height: r.sizes[i][1],
      weight: 1,
    }));
    const t0 = performance.now();
    const fused = fuseShape(views, { perspective: false });
    const mLoo5 = [];
    for (let k = 0; k < 5; k++) {
      const sub = views.filter((_, j) => j !== k);
      const rf = fuseShape(sub, { perspective: false });
      const pts = [];
      for (let i = 0; i < 468; i++) pts.push([rf.positions[i * 3], rf.positions[i * 3 + 1], rf.positions[i * 3 + 2]]);
      mLoo5.push(pts);
    }
    const cgfIn = buildCgfV10Input(views, fused, mLoo5, model);
    const pred = await maybeApplyCgfNetV10(views, fused, 0, false, model, undefined, 'cgf-net-v10');
    const ms = Math.round((performance.now() - t0) * 10) / 10;
    rdfResults.push({
      subject: r.subject,
      engine: pred.engine,
      latencyMs: ms,
      stats: pred.statsPatch,
      dRays: cgfIn.d_rays,
      b0: Array.from(fused.positions),
      pred: Array.from(pred.positions),
    });
  }

  // 2. AST-Face (n=96)
  const astResults = [];
  for (const r of payload.ast) {
    const views = r.landmarks.map((lm, i) => ({
      landmarks: new Float32Array(lm),
      width: r.sizes[i][0],
      height: r.sizes[i][1],
      weight: 1,
    }));
    const t0 = performance.now();
    const fused = fuseShape(views, { perspective: false });
    const pred = await maybeApplyCgfNetV10(views, fused, 0, false, model, undefined, 'cgf-net-v10');
    const ms = Math.round((performance.now() - t0) * 10) / 10;
    astResults.push({
      subject: r.subject,
      engine: pred.engine,
      latencyMs: ms,
      stats: pred.statsPatch,
      b0: Array.from(fused.positions),
      pred: Array.from(pred.positions),
    });
  }

  // 3. Graceful N in {2, 3, 4} coalition test on RDF-11 Subject 0
  const nViewResults = [];
  {
    const r0 = payload.rdf[0];
    const allViews = r0.landmarks.map((lm, i) => ({
      landmarks: new Float32Array(lm),
      width: r0.sizes[i][0],
      height: r0.sizes[i][1],
      weight: 1,
    }));
    const subsets = { 2: [1, 2], 3: [1, 2, 3], 4: [0, 1, 2, 3] };
    for (const [nStr, idxs] of Object.entries(subsets)) {
      const sub = idxs.map((i) => allViews[i]);
      const fused = fuseShape(sub, { perspective: false });
      const pred = await maybeApplyCgfNetV10(sub, fused, 0, false, model, undefined, 'cgf-net-v10');
      nViewResults.push({
        nViews: Number(nStr),
        engine: pred.engine,
        stats: pred.statsPatch,
        finite: Array.from(pred.positions).every(Number.isFinite),
      });
    }
  }

  await writeFile(outputPath, JSON.stringify({ rdfResults, astResults, nViewResults }));
} finally {
  await s.close();
}
'''


def png_size(path: Path) -> tuple[int, int] | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        sig = f.read(24)
    if len(sig) < 24 or sig[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h = struct.unpack(">II", sig[16:24])
    return int(w), int(h)


def umeyama(src: np.ndarray, dst: np.ndarray, allow_scale: bool = True) -> np.ndarray:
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
    return s * (src @ R.T) + t


def rmse_6_7(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    a6 = umeyama(pred, ref, allow_scale=False)
    a7 = umeyama(pred, ref, allow_scale=True)
    r6 = float(np.sqrt(np.mean(np.sum(((a6 - ref) * 10.0) ** 2, axis=1))))
    r7 = float(np.sqrt(np.mean(np.sum(((a7 - ref) * 10.0) ** 2, axis=1))))
    return r6, r7


def main() -> None:
    t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()

    # Load RDF-11
    rdf_doc = json.loads((DATA / "realdenseface-face-studio-landmarks.json").read_text(encoding="utf-8"))
    rdf_grouped: dict[int, list[dict]] = {}
    for row in rdf_doc["rows"]:
        rdf_grouped.setdefault(int(row["subject"]), []).append(row)
    rdf_img_dir = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/input"
    rdf_payload = []
    for sid in sorted(rdf_grouped):
        views = sorted(rdf_grouped[sid], key=lambda x: x["view"])
        if len(views) != 5 or not all(v["detected"] for v in views):
            continue
        sizes = []
        for v in views:
            sz = png_size(rdf_img_dir / f"{sid:03d}_{int(v['view'])}.png")
            sizes.append([sz[0], sz[1]] if sz else [667, 1024])
        rdf_payload.append({
            "subject": sid,
            "landmarks": [np.asarray(v["landmarks"], dtype=np.float32).reshape(-1).tolist() for v in views],
            "sizes": sizes,
        })

    # Load AST-Face (n=96)
    ast_doc = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    ast_npz = np.load(ART / "cgf_v11_2_ast_predictions.npz")
    ast_ids = [int(x) for x in ast_npz["subjects"]]
    ast_refs = ast_npz["reference"].astype(np.float64)
    ast_rows = {int(r["subject"]): r for r in ast_doc["rows"]}
    ast_img_dir = DATA / "dense-benchmark/uvfacefusion/all/input"
    ast_payload = []
    for sid in ast_ids:
        row = ast_rows[sid]
        sizes = []
        for v in range(5):
            sz = png_size(ast_img_dir / f"{sid:03d}_{v}.png")
            sizes.append([sz[0], sz[1]] if sz else [640, 640])
        ast_payload.append({
            "subject": sid,
            "landmarks": [np.asarray(lm, dtype=np.float32).reshape(-1).tolist() for lm in row["landmarks"]],
            "sizes": sizes,
        })

    in_path = OUT_DIR / "_tmp_eval_in.json"
    out_path = OUT_DIR / "_tmp_eval_out.json"
    runner_path = OUT_DIR / "_tmp_eval_runner.mjs"
    in_path.write_text(json.dumps({"rdf": rdf_payload, "ast": ast_payload}), encoding="utf-8")
    runner_path.write_text(NODE_RUNNER, encoding="utf-8")

    subprocess.run(["node", str(runner_path), str(in_path), str(out_path)], cwd=ROOT, check=True)
    live = json.loads(out_path.read_text(encoding="utf-8"))

    # Score RDF-11 Before vs After
    cache = np.load(DATA / "cgf-geometric-cache.npz", allow_pickle=True)
    c_subjs = [int(x) for x in cache["va_b_subject"]]
    c_targets = cache["va_b_target"].astype(np.float64)
    c_drays = cache["va_b_d_rays"].astype(np.float64)
    rdf_comp = json.loads((ART / "v11_2_realdenseface_frontier_comparison.json").read_text(encoding="utf-8"))
    rdf_comp_rows = {int(r["subject"]): r for r in rdf_comp["rows"]}
    old_rdf_pairs = np.fromfile(ART / "v11_2_realdenseface_pairs.f32", dtype="<f4").reshape(-1, 2, 468, 3).astype(np.float64)

    bef_r6, bef_r7, aft_r6, aft_r7 = [], [], [], []
    aft_icd_err, aft_alar_err, aft_ratio_mape, aft_bary_mape = [], [], [], []
    aft_alphas, aft_ms, dray_cos_all = [], [], []
    for i, r in enumerate(live["rdfResults"]):
        sid = r["subject"]
        ci = c_subjs.index(sid)
        tgt = c_targets[ci]
        br6, br7 = rmse_6_7(old_rdf_pairs[i, 1], tgt)
        ar6, ar7 = rmse_6_7(np.asarray(r["pred"], dtype=np.float64).reshape(468, 3), tgt)
        bef_r6.append(br6); bef_r7.append(br7)
        aft_r6.append(ar6); aft_r7.append(ar7)

        gt = rdf_comp_rows[sid]
        cm = r["stats"]["clinicalMetrics"]
        aft_icd_err.append(abs(cm["icdMm"] - gt["scanIcdMm"]))
        aft_alar_err.append(abs(cm["alarWidthMm"] - gt["scanAlarWidthMm"]))
        aft_ratio_mape.append(abs(cm["alarIcdRatio"] / gt["scanRatio"] - 1.0) * 100.0)
        aft_bary_mape.append(abs(cm["baryRatio"] / gt["scanRatio"] - 1.0) * 100.0)
        aft_alphas.append(cm["alphaNull"])
        aft_ms.append(r["latencyMs"])

        dr = np.asarray(r["dRays"], dtype=np.float64)
        for v in range(5):
            dray_cos_all.append(float(np.dot(dr[v], c_drays[ci, v])))

    # Score AST-Face (n=96) Before vs After
    old_ast_pairs = np.fromfile(ART / "cgf_v11_2_browser_ast_pairs.f32", dtype="<f4").reshape(-1, 2, 468, 3).astype(np.float64)
    ast_bef_r6, ast_bef_r7, ast_aft_r6, ast_aft_r7 = [], [], [], []
    ast_bef_mape, ast_aft_mape, ast_ms, ast_alphas = [], [], [], []
    for i, r in enumerate(live["astResults"]):
        ref = ast_refs[i]
        br6, br7 = rmse_6_7(old_ast_pairs[i, 1], ref)
        p = np.asarray(r["pred"], dtype=np.float64).reshape(468, 3)
        ar6, ar7 = rmse_6_7(p, ref)
        ast_bef_r6.append(br6); ast_bef_r7.append(br7)
        ast_aft_r6.append(ar6); ast_aft_r7.append(ar7)
        ref_ratio = float(np.linalg.norm(ref[129] - ref[358]) / max(np.linalg.norm(ref[133] - ref[362]), 1e-8))
        old_p = old_ast_pairs[i, 1]
        old_ratio = float(np.linalg.norm(old_p[129] - old_p[358]) / max(np.linalg.norm(old_p[133] - old_p[362]), 1e-8))
        new_ratio = float(np.linalg.norm(p[129] - p[358]) / max(np.linalg.norm(p[133] - p[362]), 1e-8))
        ast_bef_mape.append(abs(old_ratio / ref_ratio - 1.0) * 100.0)
        ast_aft_mape.append(abs(new_ratio / ref_ratio - 1.0) * 100.0)
        ast_ms.append(r["latencyMs"])
        ast_alphas.append(r["stats"]["clinicalMetrics"]["alphaNull"])

    report = {
        "started_at": started_at,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "rdf11": {
            "n_subjects": len(live["rdfResults"]),
            "engines": sorted({r["engine"] for r in live["rdfResults"]}),
            "before": {
                "rigid6_mm": float(np.mean(bef_r6)),
                "sim7_mm": float(np.mean(bef_r7)),
                "icd_mae_mm": float(rdf_comp["v11_2DisplayedMeasurements"]["icdMaeMm"]),
                "alar_mae_mm": float(rdf_comp["v11_2DisplayedMeasurements"]["alarWidthMaeMm"]),
                "ratio_mape_pct": float(rdf_comp["results"]["Shipped v11.2"]["ratioMapePercent"]),
                "latency_ms_mean": float(rdf_comp["v11_2DisplayedMeasurements"]["latencyMsMean"]),
            },
            "after": {
                "rigid6_mm": float(np.mean(aft_r6)),
                "sim7_mm": float(np.mean(aft_r7)),
                "icd_mae_mm": float(np.mean(aft_icd_err)),
                "alar_mae_mm": float(np.mean(aft_alar_err)),
                "ratio_mape_pct": float(np.mean(aft_ratio_mape)),
                "bary_ratio_mape_pct": float(np.mean(aft_bary_mape)),
                "d_ray_cos_mean": float(np.mean(dray_cos_all)),
                "d_ray_cos_min": float(np.min(dray_cos_all)),
                "alpha_null_mean": float(np.mean(aft_alphas)),
                "latency_ms_mean": float(np.mean(aft_ms)),
            },
        },
        "ast96": {
            "n_subjects": len(live["astResults"]),
            "engines": sorted({r["engine"] for r in live["astResults"]}),
            "before": {
                "rigid6_mm": float(np.mean(ast_bef_r6)),
                "sim7_mm": float(np.mean(ast_bef_r7)),
                "mesh_ratio_mape_pct": float(np.mean(ast_bef_mape)),
            },
            "after": {
                "rigid6_mm": float(np.mean(ast_aft_r6)),
                "sim7_mm": float(np.mean(ast_aft_r7)),
                "mesh_ratio_mape_pct": float(np.mean(ast_aft_mape)),
                "alpha_null_mean": float(np.mean(ast_alphas)),
                "latency_ms_mean": float(np.mean(ast_ms)),
            },
        },
        "n_view_coalition": live["nViewResults"],
    }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    in_path.unlink(missing_ok=True)
    out_path.unlink(missing_ok=True)
    runner_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

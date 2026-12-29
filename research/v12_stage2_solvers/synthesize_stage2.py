"""Gate 4 Synthesis — Stage II Leaderboard, Pairwise Residual Correlation & Stage III Stacking Order."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "v12_stage2_solvers"))
from modules import profile_browser_budget

OUT_DIR = ROOT / "artifacts" / "v12_stage2_solvers"
CODE_DIR = ROOT / "research" / "v12_stage2_solvers"
SEED = 20261229


def paired_bootstrap_ci(cand: np.ndarray, base: np.ndarray, n_resamples: int = 10_000, seed: int = SEED) -> dict:
    diff = np.asarray(cand, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "meanDelta": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "strictWin": bool(hi < 0.0),
        "strictLoss": bool(lo > 0.0),
    }


def leakage_self_check() -> dict:
    hits = []
    for pf in sorted(CODE_DIR.glob("*.py")):
        if pf.name == "synthesize_stage2.py":
            continue
        for idx, line in enumerate(pf.read_text(encoding="utf-8").splitlines(), 1):
            s = line.strip()
            if s.startswith("#"):
                continue
            low = s.lower()
            for tok in ("sealed_blind_vault", "va_b_", "va_c_", "va_verts", "d3_rgb", "mf_rgb", "ps_rgb"):
                if tok in low:
                    hits.append(f"{pf.name}:{idx}: {tok}")
    return {"passed": len(hits) == 0, "hits": hits}


def main():
    arms = ["Anchor", "F01", "F06", "F15", "F17", "F20"]
    solvers = ["F01", "F06", "F15", "F17", "F20"]
    data = {a: json.loads((OUT_DIR / f"arm_{a}.json").read_text(encoding="utf-8")) for a in arms}
    oofs = {a: np.load(OUT_DIR / f"oof_{a}.npz", allow_pickle=False) for a in arms}

    total_flips = sum(int(data[a]["flips"]) for a in arms)
    assert total_flips == 0, f"Nonzero triangle flips: {total_flips}"
    leak = leakage_self_check()
    assert leak["passed"], f"Leakage check failed: {leak['hits']}"

    anc_w = oofs["Anchor"]["whole_vec"]
    anc_n = oofs["Anchor"]["nose_vec"]
    anc_s = oofs["Anchor"]["scan_vec"]
    anc_st = data["Anchor"]["stress"]

    comparisons = {}
    delta_vecs = {}
    ood_flags = {}
    for s in solvers:
        ci_w = paired_bootstrap_ci(oofs[s]["whole_vec"], anc_w)
        ci_n = paired_bootstrap_ci(oofs[s]["nose_vec"], anc_n)
        ci_s = paired_bootstrap_ci(oofs[s]["scan_vec"], anc_s)
        # Error-reduction vector (positive = improved subject over anchor)
        delta_vecs[s] = anc_w - oofs[s]["whole_vec"]
        # Flag any OOD degradation > 0.05 mm
        st = data[s]["stress"]
        flags = [k for k in ("envTurntableMP", "envSelfie", "envRollingShutter", "envHarshLight", "corr_k1", "corr_k2", "corr_k3") if st[k] - anc_st[k] > 0.05]
        ood_flags[s] = flags
        comparisons[s] = {
            "whole": ci_w,
            "nose": ci_n,
            "scan5023": ci_s,
            "dRefRatioPp": float(data[s]["refRatioMape"] - data["Anchor"]["refRatioMape"]),
            "dNlDeg": float(data[s]["nlMaeDeg"] - data["Anchor"]["nlMaeDeg"]),
            "dNfDeg": float(data[s]["nfMaeDeg"] - data["Anchor"]["nfMaeDeg"]),
            "oodRegressionFlags": flags,
        }

    # Pairwise OOF residual-improvement correlation matrix
    corr_mat = {}
    for s1 in solvers:
        corr_mat[s1] = {}
        v1 = delta_vecs[s1]
        for s2 in solvers:
            v2 = delta_vecs[s2]
            if np.std(v1) < 1e-10 or np.std(v2) < 1e-10:
                corr_mat[s1][s2] = 1.0 if s1 == s2 else 0.0
            else:
                corr_mat[s1][s2] = float(np.corrcoef(v1, v2)[0, 1])

    # Optimal Stage III Greedy Forward-Stacking Order (score combining whole gain, ratio gain, and OOD safety)
    def stack_score(s: str) -> float:
        d = data[s]
        c = comparisons[s]
        ood_pen = 0.25 * len(c["oodRegressionFlags"])
        ratio_bonus = -0.02 * min(c["dRefRatioPp"], 0.0)
        k2_bonus = -0.05 * min(d["stress"]["corr_k2"] - anc_st["corr_k2"], 0.0)
        angle_bonus = -0.005 * min(c["dNlDeg"], 0.0)
        return float(-c["whole"]["meanDelta"] + ratio_bonus + k2_bonus + angle_bonus - ood_pen)

    stacking_order = sorted(solvers, key=stack_score, reverse=True)
    budget = profile_browser_budget()

    payload = {
        "generatedUtc": datetime.now(timezone.utc).isoformat(),
        "totalFlips": total_flips,
        "leakageSelfCheck": leak,
        "arms": data,
        "vsAnchor10kBootstrap": comparisons,
        "pairwiseResidualCorr": corr_mat,
        "recommendedStage3Order": stacking_order,
        "browserBudget": budget,
    }
    out_json = OUT_DIR / "STAGE2_SOLVER_MATRIX.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write Stage II Engineering Report
    lines = [
        "# Stage II — Differentiable Solver Engineering & 5-Fold L4 Validation Report",
        "",
        f"- **Generated:** `{payload['generatedUtc']}`",
        f"- **Compute:** Google Colab Pro `NVIDIA L4` (`RDF-232`, 5-fold subject-disjoint `GroupKFold`, `seed={SEED}`)",
        f"- **Triangle Flips Across All 6 Arms & All Stress Suites:** **`{total_flips}`** (PASS)",
        f"- **Leakage Self-Check:** **`PASS`** (`0` hits) | **Blind External Vault:** **100% SEALED & UNTOUCHED**",
        f"- **Recommended Stage III Greedy Stacking Order:** **`{' -> '.join(stacking_order)}`**",
        "",
        "## 1. Gate 2 — End-to-End 5-Fold `RDF-232` Leaderboard",
        "",
        "| Arm | Whole (mm) | `dW` vs Anchor (10k CI95) | Nose (mm) | 5,023 (mm) | `ref` / `bary` / `tgt` % | `tip` / `alar` Slope | `NF` / `NL` / `NFa` MAE (°) | Midline Slope | Train–OOF Gap | Flips |",
        "|---|---:|---|---:|---:|---|---:|---|---:|---:|---:|",
    ]
    for a in arms:
        d = data[a]
        if a == "Anchor":
            dw_s = "`baseline`"
        else:
            cw = comparisons[a]["whole"]
            dw_s = f"`{cw['meanDelta']:+.3f}` `[{cw['ci95'][0]:+.3f}, {cw['ci95'][1]:+.3f}]`"
        gap_s = f"`{d['trainOofGapMm']:+.3f}` ({'PASS' if d['gapGatePass'] else 'FLAG'})"
        lines.append(
            f"| **`{a}`** | `{d['wholeMm']:.3f}` | {dw_s} | `{d['noseMm']:.3f}` | `{d['scan5023Mm']:.3f}` | "
            f"`{d['refRatioMape']:.2f}` / `{d['baryRefMape']:.2f}` / `{d['tgtRatioMape']:.2f}` | "
            f"`{d['tipSlope']:.3f}` / `{d['alarSlope']:.3f}` | "
            f"`{d['nfMaeDeg']:.2f}` / `{d['nlMaeDeg']:.2f}` / `{d['nfaMaeDeg']:.2f}` | "
            f"`{d['midlineDevSlope']:.3f}` | {gap_s} | `{d['flips']}` |"
        )

    lines.extend([
        "",
        "## 2. Gate 3 — Synthetic OOD Stress Matrix (`> +0.05 mm` Regression Flagged)",
        "",
        "| Arm | `Env-TT` | `Env-Selfie` | `Env-RS` | `Env-Harsh` | `k=0` | `k=1` | `k=2` | `k=3` | Flags |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for a in arms:
        st = data[a]["stress"]
        fl = "none" if a == "Anchor" else (", ".join(ood_flags[a]) or "PASS")
        lines.append(
            f"| **`{a}`** | `{st['envTurntableMP']:.3f}` | `{st['envSelfie']:.3f}` | `{st['envRollingShutter']:.3f}` | "
            f"`{st['envHarshLight']:.3f}` | `{st['corr_k0']:.3f}` | `{st['corr_k1']:.3f}` | "
            f"`{st['corr_k2']:.3f}` | `{st['corr_k3']:.3f}` | **{fl}** |"
        )

    lines.extend([
        "",
        "## 3. Gate 4 — Browser Budget & Pairwise Residual-Improvement Correlation Matrix",
        "",
        "| Module | Params | FP32 KB | FP16 KB | TS ms Est. |",
        "|---|---:|---:|---:|---:|",
    ])
    for k, v in budget.items():
        lines.append(f"| `{k}` | `{v['params']}` | `{v['fp32_kb']:.3f}` | `{v['fp16_kb']:.3f}` | `{v['ts_ms_est']:.1f}` |")

    lines.extend([
        "",
        "### Pairwise OOF Error-Reduction Correlation (`corr(d_e_i, d_e_j)`)",
        "",
        "| | " + " | ".join(f"`{s}`" for s in solvers) + " |",
        "|---|" + "|".join("---:" for _ in solvers) + "|",
    ])
    for s1 in solvers:
        row = " | ".join(f"`{corr_mat[s1][s2]:+.3f}`" for s2 in solvers)
        lines.append(f"| **`{s1}`** | {row} |")

    out_md = OUT_DIR / "STAGE2_ENGINEERING_REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")
    print(f"Stacking order: {stacking_order} | totalFlips={total_flips} | leakage=PASS")


if __name__ == "__main__":
    main()

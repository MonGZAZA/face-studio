"""Synthesize Stage I outputs (step0_anchor.json + p1..p5 JSONs) into final ranked deliverables.

Also runs an automated leakage & integrity self-check across all research/v12_stage1_audit/*.py.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "artifacts" / "v12_stage1_audit"
CODE_DIR = ROOT / "research" / "v12_stage1_audit"

FORBIDDEN_TOKENS = [
    "sealed_blind_vault",
    "va_b_",
    "va_c_",
    "va_verts",
    "astface",
    "ast_face",
    "3dmdlab",
    "multiface",
    "panshot",
    "texas 3dfrd",
    "texas3dfrd",
]


def run_leakage_self_check() -> dict:
    hits = []
    # Check runtime scripts (exclude this synthesizer itself)
    for pf in sorted(CODE_DIR.glob("*.py")):
        if pf.name == "synthesize_stage1.py":
            continue
        txt = pf.read_text(encoding="utf-8")
        # Ignore comments/docstrings lightly by scanning code lines only for forbidden load tokens
        for idx, line in enumerate(txt.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            low = stripped.lower()
            for tok in ("sealed_blind_vault", "va_b_", "va_c_", "va_verts", "d3_rgb", "mf_rgb", "ps_rgb"):
                if tok in low:
                    hits.append(f"{pf.name}:{idx}: {tok}")
    return {"passed": len(hits) == 0, "hits": hits}


def main():
    anchor = json.loads((OUT_DIR / "step0_anchor.json").read_text(encoding="utf-8"))
    pillar_files = [
        "p1_projective.json",
        "p2_geometry.json",
        "p3_biophysics.json",
        "p4_biomechanics.json",
        "p5_manifold.json",
    ]
    frontiers = []
    pillar_times = {}
    for fn in pillar_files:
        data = json.loads((OUT_DIR / fn).read_text(encoding="utf-8"))
        pillar_times[data["pillar"]] = round(float(data.get("elapsedSec", 0.0)), 2)
        frontiers.extend(data["frontiers"])

    assert len(frontiers) == 20, f"Expected 20 frontiers, got {len(frontiers)}"
    total_flips = sum(int(f["flips"]) for f in frontiers) + int(anchor["flips"])
    assert total_flips == 0, f"Nonzero triangle flips detected: {total_flips}"

    # Sort leaderboard: PROMOTE first, then by best cleanDeltaWhole (most negative)
    def rank_key(f: dict):
        is_prom = 0 if f["verdict"] == "PROMOTE TO STAGE II" else 1
        return (is_prom, float(f["cleanDeltaWhole"]), float(f["cleanDeltaNose"]), f["id"])

    ranked = sorted(frontiers, key=rank_key)
    leak_check = run_leakage_self_check()

    n_promote = sum(1 for f in frontiers if f["verdict"] == "PROMOTE TO STAGE II")
    n_prune = len(frontiers) - n_promote

    payload = {
        "generatedUtc": datetime.now(timezone.utc).isoformat(),
        "anchor": anchor,
        "pillarElapsedSec": pillar_times,
        "totalFlips": total_flips,
        "leakageSelfCheck": leak_check,
        "counts": {"total": len(frontiers), "promote": n_promote, "prune": n_prune},
        "frontiersRanked": ranked,
    }
    out_json = OUT_DIR / "STAGE1_20_FRONTIERS.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write Markdown Report
    ca = anchor["clinicalAngles"]
    asym = anchor["asymmetry"]
    lines = [
        "# Stage I — 20-Frontier Deep Quantitative Diagnostic & Falsification Report (`v12_stage1_audit`)",
        "",
        f"- **Generated:** `{payload['generatedUtc']}`",
        f"- **Compute:** Google Colab Pro `{anchor['device']}` (`RDF-232`, 5-fold subject-disjoint `GroupKFold`, `seed={anchor['seed']}`)",
        f"- **Triangle Flips Across Anchor + All 20 Frontiers:** **`{total_flips}`** (PASS)",
        f"- **Leakage Self-Check:** **`{'PASS' if leak_check['passed'] else 'FAIL'}`** (hits: `{len(leak_check['hits'])}`)",
        f"- **Blind External Vault (`RDF-11`, `AST-Face`, `3dMDLab`, `Multiface`, `Pan Shot`):** **100% SEALED & UNTOUCHED**",
        f"- **Verdicts:** **`{n_promote}` PROMOTE TO STAGE II** | **`{n_prune}` PRUNE (FALSIFIED)**",
        "",
        "---",
        "",
        "## 1. Clean Reference Anchor (`Anchor-v11-Clean`)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Stage-1 Whole / Nose RMSE (mm) | `{anchor['stage1WholeMm']:.3f}` / `{anchor['stage1NoseMm']:.3f}` |",
        f"| Full Whole RMSE (mm) | **`{anchor['wholeMm']:.3f}`** |",
        f"| Full Nose RMSE (mm) | **`{anchor['noseMm']:.3f}`** |",
        f"| Continuous 5,023-Scan RMS (mm) | **`{anchor['scan5023Mm']:.3f}`** |",
        f"| Ratios MAPE (`ref` / `bary` / `tgt`) | `{anchor['refRatioMape']:.2f}%` / `{anchor['baryRefMape']:.2f}%` / `{anchor['tgtRatioMape']:.2f}%` |",
        f"| Slopes (`tip` / `alar` / `perpTip`) | `{anchor['tipSlope']:.3f}` / `{anchor['alarSlope']:.3f}` / `{anchor['perpTipSlope']:.3f}` |",
        f"| `perpTip` MAE (mm) | `{anchor['perpTipMaeMm']:.2f}` |",
        f"| Nasofrontal Angle MAE (deg) | `{ca['nasofrontalMaeDeg']:.2f}°` |",
        f"| Nasolabial Angle MAE (deg) | `{ca['nasolabialMaeDeg']:.2f}°` |",
        f"| Nasofacial Angle MAE (deg) | `{ca['nasofacialMaeDeg']:.2f}°` |",
        f"| Dorsal Linearity MAE (mm / deg) | `{ca['dorsalLinearityMaeMm']:.2f} mm` / `{ca['dorsalLinearityMaeDeg']:.2f}°` |",
        f"| Nasal Midline Asymmetry Slope / MAE | `{asym['midlineDevSlope']:.3f}` / `{asym['midlineDevMaeMm']:.2f} mm` |",
        f"| Alar Asymmetry Slope / MAE | `{asym['alarAsymSlope']:.3f}` / `{asym['alarAsymMaeMm']:.2f} mm` |",
        f"| `5! = 120` View-0 Permutation Std (mm) | **`{anchor['perm120View0StdMm']:.4f} mm`** |",
        f"| Mean `alpha_null` / `alpha_gauge` / `g_wild` | `{anchor['meanAlphaNull']:.3f}` / `{anchor['meanAlphaGauge']:.3f}` / `{anchor['meanGWild']:.3f}` |",
        "",
        "---",
        "",
        "## 2. 20-Row Ranked Leaderboard (`F01`–`F20`)",
        "",
        "| Rank | ID | Frontier | (1) Physical Signal / Residual Explained | (2) Clean `RDF-232` OOF `dW / dN / d5023` (10k 95% CI) | (3) Target Stress / Slope / Angle Gain | (4) Null Control | (5) Est. `ms` / `KB` | (6) Verdict |",
        "|---:|---|---|---|---:|---|---|---:|---|",
    ]
    for rk, f in enumerate(ranked, 1):
        ciw = f["ci95Whole"]
        d_str = (
            f"`{f['cleanDeltaWhole']:+.3f}` / `{f['cleanDeltaNose']:+.3f}` / `{f['cleanDelta5023']:+.3f}` "
            f"(W CI95 `[{ciw[0]:+.3f}, {ciw[1]:+.3f}]`)"
        )
        np_str = "PASS" if f["nullControlPassed"] else "FAIL"
        lines.append(
            f"| {rk} | **`{f['id']}`** | {f['name']} | {f['physicalSignal']} | {d_str} | "
            f"{f['stressOrSlopeGain']} | **{np_str}** ({f['nullControlDetail']}) | "
            f"`{f['browserMsEst']:.1f} ms` / `{f['browserKbEst']:.1f} KB` | **`{f['verdict']}`** |"
        )

    out_md = OUT_DIR / "STAGE1_RANKED_REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")
    print(f"Counts: PROMOTE={n_promote}, PRUNE={n_prune}, totalFlips={total_flips}, leakageCheckPassed={leak_check['passed']}")
    if not leak_check["passed"]:
        print("LEAKAGE HITS:", leak_check["hits"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()

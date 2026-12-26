"""Generate publication-quality SVG diagnostic plots for CGF-Net v5 in artifacts/v5_campaign/plots/."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
from plot_cgf_v4_figures import _bar_svg, _line_svg

CAMP = ROOT / "artifacts" / "v5_campaign"
PLOTS = CAMP / "plots"


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    t1 = json.loads((CAMP / "track_1_stage1.json").read_text(encoding="utf-8"))
    t3 = json.loads((CAMP / "track_3_stage2.json").read_text(encoding="utf-8"))
    t7 = json.loads((CAMP / "track_7_synthesis.json").read_text(encoding="utf-8"))

    # 1. Track 1 Stage-1 monotonic progression
    l1 = ["v3-S1", "+Rim", "+N_eff", "+Persp", "+IRLS"]
    v1 = [t1["fiveFoldCV_n232"][k]["wholeRmseMm"] for k in ("T1_0_v3_Stage1", "T1_1_Rim", "T1_2_Rim_Neff", "T1_3_Rim_Neff_Persp", "T1_4_All_IRLS")]
    (PLOTS / "track1_stage1_progression.svg").write_text(_bar_svg("Track 1: Stage-1 Geometric Progression (RDF-232 CV)", l1, v1, "Whole RMSE (mm)", "#7c3aed"), encoding="utf-8")

    # 2. Track 3 Stage-2 geometry progression
    l3 = ["v3 ref", "+Harmonic H_sr", "+MultiScale", "+ScaleCorr"]
    v3 = [t3["fiveFoldCV_n232"][k]["wholeRmseMm"] for k in ("T3_0_v3_ref", "T3_1_Harmonic", "T3_2_MultiScale", "T3_3_ScaleCorr")]
    (PLOTS / "track3_stage2_progression.svg").write_text(_bar_svg("Track 3: Stage-2 Elasticity & Scale Progression (RDF-232 CV)", l3, v3, "Whole RMSE (mm)", "#059669"), encoding="utf-8")

    # 3. Track 7 Synthesis comparison
    c7 = t7["fiveFoldCV_n232"]
    l7 = ["B0", "v5-Stage1", "v5-E3-Ctrl", "CGF-v5-Full"]
    w7 = [c7[k]["wholeRmseMm"] for k in ("B0", "CGF-v5-Stage1", "CGF-v5-E3-Control", "CGF-v5-Full")]
    n7 = [c7[k]["noseRmseMm"] for k in ("B0", "CGF-v5-Stage1", "CGF-v5-E3-Control", "CGF-v5-Full")]
    (PLOTS / "v5_synthesis_whole.svg").write_text(_bar_svg("CGF-Net v5 Grand Synthesis: Whole-Face RMSE (RDF-232 CV)", l7, w7, "Whole RMSE (mm)", "#2563eb"), encoding="utf-8")
    (PLOTS / "v5_synthesis_nose.svg").write_text(_bar_svg("CGF-Net v5 Grand Synthesis: Nose RMSE (RDF-232 CV)", l7, n7, "Nose RMSE (mm)", "#0d9488"), encoding="utf-8")

    # 4. Corruption stress curve k=0..3
    cs = t7["corruptionStress_RDF11"]
    ks = [0, 1, 2, 3]
    (PLOTS / "v5_corruption_stress.svg").write_text(_line_svg("CGF-Net v5 Dual-OOD Corruption Stress (RDF-11)", ks, {
        "B0": ([cs[str(k)]["B0"]["wholeRmseMm"] for k in ks], "#6b7280"),
        "v5-E3-Ctrl": ([cs[str(k)]["CGF-v5-E3-Control"]["wholeRmseMm"] for k in ks], "#f59e0b"),
        "CGF-v5-Full": ([cs[str(k)]["CGF-v5-Full"]["wholeRmseMm"] for k in ks], "#059669"),
    }, "Corrupted Views (k)", "Whole RMSE (mm)"), encoding="utf-8")
    print(f"wrote 5 SVG plots to {PLOTS}")


if __name__ == "__main__":
    main()

"""Generate CGF-Net v1 vs v2 summary comparison figure."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = ROOT / "research-output" / "cgf-v2-summary-comparison.png"


def main():
    v1 = json.loads((DATA / "cgf-phase2-full-results.json").read_text(encoding="utf-8"))
    v2 = json.loads((DATA / "cgf-v2-results.json").read_text(encoding="utf-8"))
    ext = json.loads((DATA / "cgf-v2-external-results.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=150)
    fig.suptitle("CGF-Net v2 Progress: Joint Stage 1 + CCC Slope Loss + Trained OOD Gate", fontsize=13, fontweight="bold")

    # Panel A: RDF-232 5-fold CV Whole & Nose RMSE
    ax = axes[0, 0]
    labels = ["B0\nBase", "CGF-v1\nStage1", "CGF-v2\nStage1", "CGF-v2\nE3-Ctrl", "CGF-v1\nFull", "CGF-v2\nFull"]
    wholes = [
        v2["fiveFoldCV_n232"]["B0"]["wholeRmseMm"],
        v1["fiveFoldCV_n232"]["CGF-Stage1-Only"]["wholeRmseMm"],
        v2["fiveFoldCV_n232"]["CGF-v2-Stage1"]["wholeRmseMm"],
        v2["fiveFoldCV_n232"]["CGF-v2-E3-Control"]["wholeRmseMm"],
        v1["fiveFoldCV_n232"]["CGF-Full"]["wholeRmseMm"],
        v2["fiveFoldCV_n232"]["CGF-v2-Full"]["wholeRmseMm"],
    ]
    noses = [
        v2["fiveFoldCV_n232"]["B0"]["noseRmseMm"],
        v1["fiveFoldCV_n232"]["CGF-Stage1-Only"]["noseRmseMm"],
        v2["fiveFoldCV_n232"]["CGF-v2-Stage1"]["noseRmseMm"],
        v2["fiveFoldCV_n232"]["CGF-v2-E3-Control"]["noseRmseMm"],
        v1["fiveFoldCV_n232"]["CGF-Full"]["noseRmseMm"],
        v2["fiveFoldCV_n232"]["CGF-v2-Full"]["noseRmseMm"],
    ]
    x = np.arange(len(labels)); w = 0.36
    ax.bar(x - w / 2, wholes, w, label="Whole RMSE (mm)", color="#2563eb")
    ax.bar(x + w / 2, noses, w, label="Nose RMSE (mm)", color="#0d9488")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("RMSE (mm)"); ax.set_title("A. RealDenseFace 5-Fold CV (n=232, 0 flips)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # Panel B: Tip Projection & Alar Width Slopes (v1 vs v2)
    ax = axes[0, 1]
    s_labels = ["B0", "CGF-v1 Full", "CGF-v2 E3", "CGF-v2 Full"]
    tip_s = [
        v2["fiveFoldCV_n232"]["B0"]["tipProjSlope"],
        v1["fiveFoldCV_n232"]["CGF-Full"]["tipProjSlope"],
        v2["fiveFoldCV_n232"]["CGF-v2-E3-Control"]["tipProjSlope"],
        v2["fiveFoldCV_n232"]["CGF-v2-Full"]["tipProjSlope"],
    ]
    alar_s = [
        v2["fiveFoldCV_n232"]["B0"]["alarSlope"],
        v1["fiveFoldCV_n232"]["CGF-Full"]["alarSlope"],
        v2["fiveFoldCV_n232"]["CGF-v2-E3-Control"]["alarSlope"],
        v2["fiveFoldCV_n232"]["CGF-v2-Full"]["alarSlope"],
    ]
    xs = np.arange(len(s_labels))
    ax.bar(xs - w / 2, tip_s, w, label="Tip Proj Slope", color="#7c3aed")
    ax.bar(xs + w / 2, alar_s, w, label="Alar Width Slope", color="#059669")
    ax.axhline(1.0, color="#0f172a", linestyle="--", linewidth=1, label="Ideal = 1.0")
    ax.set_xticks(xs); ax.set_xticklabels(s_labels, fontsize=9)
    ax.set_ylabel("Regression Slope"); ax.set_ylim(0, 1.15)
    ax.set_title("B. Calibration Slopes (CCC Loss Effect)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # Panel C: Zero-Shot External Ratio MAPE across 4 Cohorts
    ax = axes[1, 0]
    cohorts = ["Multiface\n(n=8)", "3dMDLab\n(8 scans)", "Pan Shot\n(n=15)", "AST-Face\n(n=96)"]
    b0_ext = [
        ext["multiface_n8"]["B0"]["pooledRatioMapePercent"],
        ext["ibug3dmdlab_8scans"]["B0"]["ratioMapePercent"],
        ext["panshot_n15_full"]["B0"]["ratioMapePercent"],
        ext["astFace_n96_zeroShot"]["B0"]["ratioMapePercent"],
    ]
    e3_ext = [
        ext["multiface_n8"]["CGF-v2-E3-Control"]["pooledRatioMapePercent"],
        ext["ibug3dmdlab_8scans"]["CGF-v2-E3-Control"]["ratioMapePercent"],
        ext["panshot_n15_full"]["CGF-v2-E3-Control"]["ratioMapePercent"],
        ext["astFace_n96_zeroShot"]["CGF-v2-E3-Control"]["ratioMapePercent"],
    ]
    v2_ext = [
        ext["multiface_n8"]["CGF-v2-Full"]["pooledRatioMapePercent"],
        ext["ibug3dmdlab_8scans"]["CGF-v2-Full"]["ratioMapePercent"],
        ext["panshot_n15_full"]["CGF-v2-Full"]["ratioMapePercent"],
        ext["astFace_n96_zeroShot"]["CGF-v2-Full"]["ratioMapePercent"],
    ]
    xc = np.arange(len(cohorts)); ww = 0.25
    ax.bar(xc - ww, b0_ext, ww, label="B0", color="#64748b")
    ax.bar(xc, e3_ext, ww, label="CGF-v2-E3", color="#2563eb")
    ax.bar(xc + ww, v2_ext, ww, label="CGF-v2-Full", color="#16a34a")
    ax.set_xticks(xc); ax.set_xticklabels(cohorts, fontsize=9)
    ax.set_ylabel("Ratio MAPE (%)"); ax.set_title("C. Zero-Shot External Ratio MAPE (0 flips)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # Panel D: Corrupted-View Stress Test (RDF-11)
    ax = axes[1, 1]
    st = ext["corruptionStress_RDF11"]
    ks = [0, 1, 2]
    for m, lab, col, mk in (
        ("B0", "B0 (Baseline)", "#64748b", "s"),
        ("CGF-v2-E3-Control", "CGF-v2-E3-Control", "#2563eb", "^"),
        ("CGF-v2-Full", "CGF-v2-Full", "#16a34a", "o"),
    ):
        ax.plot(ks, [st[str(k)][m] for k in ks], label=lab, color=col, marker=mk, linewidth=2.3, markersize=7)
    ax.set_xticks(ks); ax.set_xticklabels(["0 corrupted", "1 corrupted", "2 corrupted"])
    ax.set_ylabel("Whole-Face RMSE (mm)")
    ax.set_title("D. Corrupted-View Stress Test (RDF-11)")
    ax.legend(fontsize=8.5); ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

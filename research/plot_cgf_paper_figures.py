"""Generate 3 publication-quality CGF-Net paper figures in research-output/."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = ROOT / "research-output"


def plot_ablation_and_guard(p1: dict, p2: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)
    fig.suptitle("CGF-Net: Geometric Utility Injection & Local Topology Guard (5-Fold CV, n=232)", fontsize=13, fontweight="bold")

    # Panel A: Phase 1 Stage-1 Only Whole & Nose RMSE
    ax = axes[0]
    m1 = ("B0", "S1_Uniform", "S1_E9_Shuffled", "S1_E7_CGF", "S1_E3_Attn")
    l1 = ("B0\nBase", "S1\nUnif", "S1-E9\nShuf", "S1-E7\nCGF", "S1-E3\nAttn")
    x = np.arange(len(m1))
    w = 0.36
    whole1 = [p1["fiveFoldCV_n232"][m]["wholeRmseMm"] for m in m1]
    nose1 = [p1["fiveFoldCV_n232"][m]["noseRmseMm"] for m in m1]
    ax.bar(x - w / 2, whole1, w, label="Whole RMSE (mm)", color="#2563eb")
    ax.bar(x + w / 2, nose1, w, label="Nose RMSE (mm)", color="#0d9488")
    ax.set_xticks(x); ax.set_xticklabels(l1, fontsize=8.5)
    ax.set_ylabel("RMSE (mm)")
    ax.set_title("A. Phase 1 (Stage-1 Only)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Phase 2 Full Stack Whole RMSE
    ax = axes[1]
    m2 = ("B0", "CGF-Stage1-Only", "CGF-Full-GlobalGuard", "CGF-E3-Control", "CGF-Full")
    l2 = ("B0\nBase", "S1\nOnly", "Full\nGlobGrd", "E3\nFull", "CGF\nFull")
    whole2 = [p2["fiveFoldCV_n232"][m]["wholeRmseMm"] for m in m2]
    colors2 = ["#64748b", "#0891b2", "#f59e0b", "#2563eb", "#16a34a"]
    bars = ax.bar(np.arange(len(m2)), whole2, color=colors2)
    for b, val in zip(bars, whole2):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(m2))); ax.set_xticklabels(l2, fontsize=8.5)
    ax.set_ylabel("Whole-Face RMSE (mm)")
    ax.set_title("B. Phase 2 (Full CGF-Net Stack)")
    ax.set_ylim(0, max(whole2) * 1.15)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Displacement Retention (Global vs Local Guard)
    ax = axes[2]
    gm = ("CGF-Full-GlobalGuard", "CGF-E3-Control", "CGF-Full", "CGF-Stage1-Only")
    gl = ("Old Global\nGuard", "Local Guard\n(E3-Full)", "Local Guard\n(CGF-Full)", "Local Guard\n(S1-Only)")
    rets = [p2["fiveFoldCV_n232"][m]["meanDisplacementRetention"] * 100.0 for m in gm]
    bars = ax.bar(np.arange(len(gm)), rets, color=["#dc2626", "#2563eb", "#16a34a", "#0891b2"])
    for b, val in zip(bars, rets):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(94.0, color="#0f172a", linestyle="--", linewidth=1, label="94% target")
    ax.set_xticks(np.arange(len(gm))); ax.set_xticklabels(gl, fontsize=8.5)
    ax.set_ylabel("Mean Displacement Retention (%)")
    ax.set_ylim(0, 112)
    ax.set_title("C. Topology Guard Retention (0 Flips)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    path = OUT / "cgf-ablation-and-guard.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def plot_slopes(p1: dict, p2: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=150)
    fig.suptitle("Between-Subject Calibration Slopes (5-Fold CV, n=232)", fontsize=13, fontweight="bold")

    models = ("B0", "CGF-Stage1-Only", "CGF-E3-Control", "CGF-Full")
    labels = ("B0\nBase", "CGF\nS1-Only", "E3\nControl", "CGF\nFull")
    colors = ["#64748b", "#0891b2", "#2563eb", "#16a34a"]

    ax = axes[0]
    vals = [p2["fiveFoldCV_n232"][m]["tipProjSlope"] for m in models]
    bars = ax.bar(np.arange(len(models)), vals, color=colors)
    ax.axhline(1.0, color="#0f172a", linestyle="--", linewidth=1, label="Ideal slope = 1.0")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(np.arange(len(models))); ax.set_xticklabels(labels)
    ax.set_ylabel("Regression Slope (Predicted vs Scan)")
    ax.set_ylim(0, max(1.15, max(vals) + 0.15))
    ax.set_title("Nasal Tip Projection Slope")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    vals = [p2["fiveFoldCV_n232"][m]["alarSlope"] for m in models]
    bars = ax.bar(np.arange(len(models)), vals, color=colors)
    ax.axhline(1.0, color="#0f172a", linestyle="--", linewidth=1, label="Ideal slope = 1.0")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(np.arange(len(models))); ax.set_xticklabels(labels)
    ax.set_ylabel("Regression Slope (Predicted vs Scan)")
    ax.set_ylim(0, max(1.15, max(vals) + 0.15))
    ax.set_title("Alar Width Slope")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    path = OUT / "cgf-depth-and-width-slopes.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def plot_corruption(p3: dict):
    st = p3["corruptionStress_RDF11"]
    ks = [0, 1, 2]
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    for m, label, color, marker in (
        ("B0", "B0 (Baseline Face Studio)", "#64748b", "s"),
        ("CGF-E3-Control", "CGF-E3-Control (Unsupervised Attn)", "#2563eb", "^"),
        ("CGF-Full", "CGF-Full (Counterfactual LOO + Ray-WLS)", "#16a34a", "o"),
    ):
        ys = [st[str(k)][m] for k in ks]
        ax.plot(ks, ys, label=label, color=color, marker=marker, linewidth=2.3, markersize=7)
    ax.set_xticks(ks)
    ax.set_xticklabels(["0 corrupted", "1 corrupted view", "2 corrupted views"])
    ax.set_ylabel("Whole-Face RMSE (mm)  [lower is better]")
    ax.set_title("Corrupted-View Stress Test (Locked RealDenseFace Val, n=11)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = OUT / "cgf-corruption-stress-test.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p1 = json.loads((DATA / "cgf-phase1-stage1-results.json").read_text(encoding="utf-8"))
    p2 = json.loads((DATA / "cgf-phase2-full-results.json").read_text(encoding="utf-8"))
    p3 = json.loads((DATA / "cgf-phase3-external-transfer.json").read_text(encoding="utf-8"))
    plot_ablation_and_guard(p1, p2)
    plot_slopes(p1, p2)
    plot_corruption(p3)


if __name__ == "__main__":
    main()

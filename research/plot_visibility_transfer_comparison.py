"""Plot baseline vs point-ranking vs uncertainty-aware transfer MAPE."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"


def main():
    point = json.loads((DATA / "multiface-detector-regional-blend-transfer.json").read_text())["cohorts"]
    risk = json.loads((DATA / "realdenseface-uncertainty-aware-visibility-blend.json").read_text())["external"]
    calibrated = json.loads((DATA / "realdenseface-calibrated-visibility-blend.json").read_text())["external"]
    cohorts = ["multiface-holdout", "multiface-expansion", "multiface-fresh-v1", "multiface-fresh-v2"]
    labels = ["Holdout", "Expansion", "Fresh v1", "Fresh v2"]
    base = [point[c]["baselineRatioMapePercent"] for c in cohorts]
    point_mape = [point[c]["candidateRatioMapePercent"] for c in cohorts]
    risk_mape = [risk[c]["candidateRatioMapePercent"] for c in cohorts]
    calibrated_mape = [calibrated[c]["constantOffset"]["calibratedMapePercent"] for c in cohorts]
    x = np.arange(len(cohorts)); w = .20
    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=180)
    ax.bar(x-1.5*w, base, w, label="Baseline", color="#8f9aa8")
    ax.bar(x-.5*w, point_mape, w, label="Point utility blend", color="#1769aa")
    ax.bar(x+.5*w, calibrated_mape, w, label="+ frozen calibration", color="#2b8a3e")
    ax.bar(x+1.5*w, risk_mape, w, label="Uncertainty-aware control", color="#d17a22")
    ax.set_ylabel("Ratio MAPE (%)")
    ax.set_title("External transfer: regional visibility blend")
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    for i, n in enumerate([point[c]["subjects"] for c in cohorts]):
        ax.text(i, max(base[i], point_mape[i], risk_mape[i]) + .7, f"n={n}", ha="center", fontsize=9)
    fig.tight_layout()
    out = DATA / "multiface-visibility-transfer-comparison.png"
    fig.savefig(out, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()

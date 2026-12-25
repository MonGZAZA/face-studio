"""Plot locked selector transfer versus fixed five-view Face Studio."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
names = ["multiface-expansion", "multiface-holdout", "multiface-fresh-v1", "multiface-fresh-v2"]
labels = ["Expansion", "Holdout", "Fresh v1", "Fresh v2"]
base, selected, oracle = [], [], []
for n in names:
    x = json.loads((ROOT / "research-data" / n / "counterfactual-selector-transfer.json").read_text())
    base.append(x["baselineRatioApePercent"])
    selected.append(x["selectedRatioApePercent"])
    oracle.append(x["oracleRatioApePercent"])
fig, ax = plt.subplots(figsize=(8.2, 4.8))
x = range(len(labels)); w = .24
ax.bar([i-w for i in x], base, width=w, label="Fixed Face Studio", color="#64748b")
ax.bar(x, selected, width=w, label="Locked selector", color="#c2410c")
ax.bar([i+w for i in x], oracle, width=w, label="Target-informed oracle", color="#15803d")
ax.set_ylabel("Ratio APE (%)")
ax.set_xticks(list(x), labels)
ax.set_ylim(0, max(base + selected + oracle) * 1.18)
ax.set_title("Counterfactual five-photo transfer: independent Multiface cohorts")
ax.legend(frameon=False, ncols=3, fontsize=9)
ax.grid(axis="y", alpha=.2)
fig.tight_layout()
out = ROOT / "research-output" / "counterfactual-selector-external-transfer.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=180)
print(out)

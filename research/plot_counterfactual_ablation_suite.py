"""Plot the executed counterfactual ablation results."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "research-data/realdenseface-counterfactual-ablation-suite.json").read_text())
methods = data["methods"]
keys = ["B0_fixed_face_studio", "E1_uniform_candidate_expectation", "E2_residual_only",
        "E4_view_pose_only", "E3_geometry_attention_control_ratio",
        "E5_whole_face_utility_ratio", "E9_shuffled_utility_labels"]
labels = ["B0 fixed", "E1 uniform", "E2 residual", "E4 view-index", "E3 geometry", "E5 utility", "E9 shuffled"]
ratio = [methods[k]["ratioApePercent"] for k in keys]
geom = [methods[k]["geometryRmseMm"] for k in keys]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
for a, vals, title, unit in [(ax[0], ratio, "Ratio APE (lower is better)", "%"),
                             (ax[1], geom, "Full-mesh RMSE (lower is better)", "mm")]:
    colors = ["#23395d"] + ["#5d8aa8"] * (len(vals) - 1)
    a.bar(labels, vals, color=colors)
    a.set_title(title); a.set_ylabel(unit); a.tick_params(axis="x", rotation=35)
    for i, v in enumerate(vals): a.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
fig.suptitle("Strict five-photo counterfactual ablation — RealDenseFace validation (n=11)")
out = ROOT / "research-output/counterfactual-ablation-suite.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=180); print(out)

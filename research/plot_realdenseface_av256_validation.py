"""Plot the external RealDenseFace-Ava256 validation comparison."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    data = Path("research-data")
    result = json.loads((data / "realdenseface-av256-validation-comparison.json").read_text(encoding="utf-8"))
    rows = result["rows"]
    names = ["Face Studio", "UVFaceFusion", "VGGTFace"]
    keys = ["face_studio_error_percent", "uv_error_percent", "vgg_error_percent"]
    colors = ["#bb5d2b", "#37649a", "#24766c"]
    values = [np.asarray([row[key] for row in rows if key in row]) for key in keys]
    fig, ax = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
    positions = np.arange(len(names))
    ax.boxplot(values, positions=positions, widths=.52, patch_artist=True,
               boxprops={"facecolor": "#e6edf2", "edgecolor": "#334e68"},
               medianprops={"color": "#172b4d", "linewidth": 2},
               whiskerprops={"color": "#334e68"}, capprops={"color": "#334e68"},
               flierprops={"marker": "o", "markersize": 3, "alpha": .5})
    means = [float(v.mean()) for v in values]
    ax.scatter(positions, means, c=colors, s=45, zorder=3)
    for x, mean, count in zip(positions, means, map(len, values), strict=True):
        ax.text(x, mean + 1.5, f"{mean:.2f}% (n={count})", ha="center", fontsize=9)
    ax.set_xticks(positions, names)
    ax.set_ylabel("Absolute ratio error (MAPE, %)")
    ax.set_title("RealDenseFace-Ava256 validation: five calibrated views")
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(data / "realdenseface-av256-validation-comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

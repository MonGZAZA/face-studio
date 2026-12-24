"""Plot official-model runtime from the frozen benchmark logs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main(root=Path("research-data")):
    data = Path(root)
    rows = json.loads((data / "final-comparison-table.json").read_text())["rows"]
    rows = [row for row in rows if row["runtime_seconds_total"] is not None]
    labels = [row["method"] for row in rows]
    total = [row["runtime_seconds_total"] / 60 for row in rows]
    per_subject = [row["runtime_seconds_per_subject"] for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    colors = ["#2f6f8f", "#b85d3c"]
    axes[0].bar(labels, total, color=colors)
    axes[0].set_ylabel("Minutes")
    axes[0].set_title("Total frozen-benchmark runtime")
    axes[0].grid(axis="y", alpha=.2)
    axes[1].bar(labels, per_subject, color=colors)
    axes[1].set_ylabel("Seconds per subject")
    axes[1].set_title("Normalized runtime")
    axes[1].grid(axis="y", alpha=.2)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="x", rotation=18)
    figure.suptitle("Official five-photo AST-Face benchmark cost", fontsize=13)
    destination = data / "runtime-comparison.png"
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    print(destination)


if __name__ == "__main__":
    main()

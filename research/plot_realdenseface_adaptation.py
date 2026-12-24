"""Plot external-label budget versus held-out endpoint error."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    data = Path("research-data")
    result = json.loads((data / "realdenseface-av256-fewshot-adaptation.json").read_text(encoding="utf-8"))
    rows = result["results"]
    x = [row["adaptation_subjects"] for row in rows]
    y = [row["corrected_mape_mean_percent"] for row in rows]
    e = [row["corrected_mape_sd_percent"] for row in rows]
    raw = result["raw_external_mape_percent"]
    fig, ax = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
    ax.errorbar(x, y, yerr=e, fmt="o-", color="#37649a", capsize=4, label="Endpoint head (mean ± SD)")
    ax.axhline(raw, color="#bb5d2b", linestyle="--", label=f"Raw UVFaceFusion ({raw:.2f}%)")
    ax.axhline(8.82379495479144, color="#6b7174", linestyle=":", label="AST-only transfer (8.82%)")
    ax.set(xlabel="Labeled RealDenseFace adaptation subjects", ylabel="Held-out ratio MAPE (%)",
           title="Corrected UV-origin pilot: target adaptation")
    ax.set_xticks(x)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.savefig(data / "realdenseface-av256-adaptation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

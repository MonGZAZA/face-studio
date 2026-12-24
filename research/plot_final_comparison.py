"""Plot the corrected AST official-model and Pan Shot comparison."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(root=Path("research-data")):
    data = Path(root)
    dense = json.loads((data / "dense-benchmark/all/results.json").read_text())
    matched = json.loads((data / "dense-benchmark/all/matched-frames.json").read_text())
    fair = json.loads((data / "fair-local-blend.json").read_text())
    endpoint = json.loads((data / "endpoint-yaw-ordered-external.json").read_text())
    summary = json.loads((data / "experiment-summary.json").read_text())["pan_shot_final"]

    ast_labels = ["Face Studio\n(same frames)", "UVFaceFusion", "VGGTFace",
                  "UVFaceFusion\n+ fold calibration", "VGGTFace\n+ fold calibration"]
    ast_values = [
        matched["shared"]["methods"]["Face Studio (same decoded frames)"]["method"]["mape"],
        dense["uvfacefusion"]["metrics"]["mape"],
        dense["vggtface"]["metrics"]["mape"],
        matched["shared"]["dense_calibration_sensitivity"]["uvfacefusion"]["method"]["mape"],
        matched["shared"]["dense_calibration_sensitivity"]["vggtface"]["method"]["mape"],
    ]
    pan_labels = ["Original\nFace Studio", "Photo\nsettings", "Fair local\nnose + eye",
                  "Yaw endpoint", "Mixed-domain\nhead", "Calibrated\nUVFaceFusion"]
    pan_values = [summary["original_face_studio_mape_percent"],
                  summary["photo_settings_mape_percent"],
                  fair["pan_blend_mape_percent"],
                  endpoint["cohorts"]["pan-shot-final"]["mape_percent"],
                  summary["mixed_domain_head_mape_percent"],
                  summary["calibrated_uvfacefusion_mape_percent"]]

    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
    colors = ["#1f5fae", "#2f896c", "#be4b3a", "#d37825", "#8a5aa8"]
    y = np.arange(len(ast_values))
    axes[0].barh(y, ast_values, color=colors[:len(ast_values)])
    axes[0].set_yticks(y, ast_labels)
    axes[0].invert_yaxis()
    axes[0].set_title("AST-Face official benchmark\n97 five-photo sets")
    axes[0].set_xlabel("Ratio MAPE (%)")
    axes[0].grid(axis="x", alpha=.2)
    for i, value in enumerate(ast_values):
        axes[0].text(value + .5, i, f"{value:.2f}%", va="center", fontsize=9)

    y = np.arange(len(pan_values))
    axes[1].barh(y, pan_values, color=["#1f5fae", "#2f896c", "#4b9a8a", "#d37825", "#be4b3a", "#a94a3c"])
    axes[1].set_yticks(y, pan_labels)
    axes[1].invert_yaxis()
    axes[1].set_title("Pan Shot transfer benchmark\n9 eligible real-photo sets")
    axes[1].set_xlabel("Ratio MAPE (%)")
    axes[1].grid(axis="x", alpha=.2)
    for i, value in enumerate(pan_values):
        axes[1].text(value + .5, i, f"{value:.2f}%", va="center", fontsize=9)
    # Only draw intervals where the current artifact stores a paired interval.
    yaw_mean = endpoint["cohorts"]["pan-shot-final"]["reference_interval_minus_original_mean_pp"]
    yaw_ci = endpoint["cohorts"]["pan-shot-final"]["reference_interval_minus_original_ci95_pp"]
    axes[1].errorbar(pan_values[3], 3,
                     xerr=[[abs(yaw_mean - yaw_ci[0])], [abs(yaw_ci[1] - yaw_mean)]],
                     fmt="none", ecolor="#192633", capsize=4, linewidth=1.2)
    axes[1].axvline(summary["original_face_studio_mape_percent"], color="#192633", linestyle="--", linewidth=.8)
    for axis in axes:
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.set_axisbelow(True)
    figure.suptitle("Face Studio five-photo ratio evaluation — corrected comparison", fontsize=14)
    output = data / "final-comparison.png"
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()

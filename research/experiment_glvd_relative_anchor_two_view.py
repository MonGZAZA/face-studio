"""Fine-tune the relative-anchor corrector for two-view inference and transfer."""
from __future__ import annotations

import sys
from pathlib import Path

import experiment_glvd_relative_anchor_corrector as experiment
import train_surface_aware_projected_corrector as trainer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT_DIR = DATA / "glvd-relative-anchor-ablation"


def main() -> None:
    initial = OUT_DIR / "relative-anchor-best.pt"
    checkpoint = OUT_DIR / "relative-anchor-two-view-best.pt"
    trainer.VertexViewCorrector = experiment.RelativeAnchorVertexCorrector
    sys.argv = ["train_surface_aware_projected_corrector.py", "--two-view",
                "--init-checkpoint", str(initial), "--surface-loss-weight", "0.1",
                "--surface-points", "512", "--edge-smooth-weight", "0.25",
                "--triangle-validity-weight", "2.0",
                "--output", str(OUT_DIR / "realdenseface-two-view.json"),
                "--checkpoint", str(checkpoint),
                "--mesh-dir", str(OUT_DIR / "realdenseface-two-view-validation-meshes")]
    trainer.main()
    import transfer_projected_vertex_corrector_to_3dmdlab as transfer
    transfer.VertexViewCorrector = experiment.RelativeAnchorVertexCorrector
    sys.argv = ["transfer_projected_vertex_corrector_to_3dmdlab.py",
                "--checkpoint", str(checkpoint),
                "--output", str(OUT_DIR / "3dmdlab-two-view-transfer.json"),
                "--mesh-dir", str(OUT_DIR / "3dmdlab-two-view-meshes")]
    transfer.main()


if __name__ == "__main__":
    main()

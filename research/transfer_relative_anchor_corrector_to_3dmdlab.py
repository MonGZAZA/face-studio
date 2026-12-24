"""Transfer the frozen relative-anchor corrector to the existing 3dMDLab pilot."""
from __future__ import annotations

import sys
from pathlib import Path

import experiment_glvd_relative_anchor_corrector as experiment
import transfer_projected_vertex_corrector_to_3dmdlab as transfer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "glvd-relative-anchor-ablation"


def main() -> None:
    transfer.VertexViewCorrector = experiment.RelativeAnchorVertexCorrector
    sys.argv = ["transfer_projected_vertex_corrector_to_3dmdlab.py",
                "--checkpoint", str(OUT / "relative-anchor-best.pt"),
                "--output", str(OUT / "3dmdlab-transfer.json"),
                "--mesh-dir", str(OUT / "3dmdlab-meshes")]
    transfer.main()


if __name__ == "__main__":
    main()

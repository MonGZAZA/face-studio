"""Select a global residual scale on training-only early-stop identities."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import experiment_glvd_relative_anchor_corrector as experiment
import train_surface_aware_projected_corrector as trainer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT_DIR = DATA / "glvd-relative-anchor-ablation"
CHECKPOINT = OUT_DIR / "relative-anchor-best.pt"
OUT = OUT_DIR / "training-only-shrinkage-selection.json"


class ScaledRelativeAnchor(experiment.RelativeAnchorVertexCorrector):
    alpha = 1.0

    def forward(self, *args):
        return self.alpha * super().forward(*args)


def main() -> None:
    trainer.VertexViewCorrector = experiment.RelativeAnchorVertexCorrector
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required")
    records, _, _, _ = trainer.load_records()
    targets = json.loads(trainer.TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]["train"]["rows"]
    target_map = {int(r["subject"]): r for r in targets}
    train_records = [r for r in records if r["split"] == "train"]
    early_indices = np.asarray([i for i, r in enumerate(records)
                                if r["split"] == "train" and r["subject"] % 5 == 0], dtype=np.int64)
    early_records = [records[int(i)] for i in early_indices]
    features = np.load(trainer.FEATURES, mmap_mode="r")
    faces = np.asarray(json.loads(trainer.FS_PATH.read_text(encoding="utf-8"))["triangles"], dtype=np.int64).reshape(-1, 3)
    dense_faces = np.load(trainer.ASSETS, allow_pickle=False)["faces"].astype(np.int64)
    surfaces = trainer.prepare_surfaces(early_records, target_map, faces, dense_faces, 512)
    surface_loader = DataLoader(trainer.SurfaceSubjects(records, features, early_indices,
                                                         surfaces, faces, target_map),
                                batch_size=2, shuffle=False, num_workers=0)
    metric_loader = DataLoader(trainer.ProjectedSubjects(records, features, early_indices),
                               batch_size=2, shuffle=False, num_workers=0)
    model = experiment.RelativeAnchorVertexCorrector().to(device).eval()
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    face_tensor = torch.as_tensor(faces, dtype=torch.long, device=device)
    scores = []
    for alpha in np.linspace(0., 1., 11):
        class Scaled(torch.nn.Module):
            def __init__(self, base, scale):
                super().__init__(); self.base, self.scale = base, float(scale)
            def forward(self, *args):
                return self.scale * self.base(*args)
        scaled = Scaled(model, alpha).to(device).eval()
        pred = trainer.predict_metrics(scaled, metric_loader, device, records, early_indices)
        candidate_rows = [{"subject": s, **r["candidateMetrics"]} for s, r in pred.items()]
        baseline_rows = [{"subject": s, **r["baselineMetrics"]} for s, r in pred.items()]
        balanced = trainer.balanced_score(candidate_rows, baseline_rows)
        surface_ratio = trainer.eval_early_surface(scaled, surface_loader, device, face_tensor)
        scores.append({"alpha": float(alpha), "balancedGeometryMeasurementRatio": balanced,
                       "surfaceChamferRatio": surface_ratio,
                       "selectionObjective": (balanced + surface_ratio) / 2.})
        print(json.dumps(scores[-1]), flush=True)
    chosen = min(scores, key=lambda r: (r["selectionObjective"], r["alpha"]))
    result = {"dataset": "46 RealDenseFace training-only early-stop identities",
              "checkpoint": str(CHECKPOINT), "selectedAlpha": chosen["alpha"],
              "selectionObjective": "mean of balanced six-metric candidate/baseline ratio and symmetric scan-surface Chamfer ratio; no validation or transfer identities used",
              "grid": scores}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selectedAlpha": chosen["alpha"],
                      "selected": chosen}, indent=2))


if __name__ == "__main__":
    main()

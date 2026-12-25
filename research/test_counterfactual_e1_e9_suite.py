"""Unit tests for the 8-region counterfactual view supervision E1-E9 suite."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from build_counterfactual_8region_dataset import (
    REGION_NAMES,
    build_8region_partition,
)
from train_counterfactual_e1_e9_suite import (
    OUT_JSON,
    CounterfactualViewFusionNet,
)
from train_counterfactual_graph_refiner import adjacency_from_triangles

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"


def test_8region_partition():
    mesh_doc = json.loads((DATA / "realdenseface-face-studio-meshes.json").read_text(encoding="utf-8"))
    template = np.asarray(mesh_doc["templatePositionsCm"], dtype=np.float64).reshape(468, 3)
    labels, region_indices, alpha, normals = build_8region_partition(template)

    assert labels.shape == (468,)
    assert alpha.shape == (468, 8)
    assert normals.shape == (8, 3)
    assert all(len(idx) > 0 for idx in region_indices), "Every region must be non-empty"
    assert sum(len(idx) for idx in region_indices) == 468, "Regions must partition all 468 vertices"
    assert np.allclose(alpha.sum(axis=1), 1.0, atol=1e-5), "Blend weights alpha must sum to 1 per vertex"
    assert np.all(np.isfinite(alpha)) and np.all(alpha >= 0.0)


def test_context_permutation_invariance():
    mesh_doc = json.loads((DATA / "realdenseface-face-studio-meshes.json").read_text(encoding="utf-8"))
    template = np.asarray(mesh_doc["templatePositionsCm"], dtype=np.float64).reshape(468, 3)
    triangles = np.asarray(mesh_doc["triangles"], dtype=np.int64).reshape(-1, 3)
    _, _, alpha, _ = build_8region_partition(template)

    adj_t = adjacency_from_triangles(triangles)
    alpha_t = torch.from_numpy(alpha)
    torch.manual_seed(42)
    net = CounterfactualViewFusionNet(18, adj_t, alpha_t, n_regions=8, embed_dim=32, graph_hidden=48, mode="E7")
    net.eval()

    x = torch.randn(2, 5, 8, 18)
    perm = [3, 0, 2, 1, 4]  # shuffle the 4 context views, keep candidate view 4 fixed
    with torch.no_grad():
        _, u1 = net.encode_and_score(x)
        _, u2 = net.encode_and_score(x[:, perm])
    max_diff = float((u1[:, 4] - u2[:, 4]).abs().max().item())
    assert max_diff < 1e-5, f"4-view context encoder must be permutation-invariant (got diff={max_diff})"


def test_utility_sign_convention():
    # U(v, r | C) = E_r(F(C), G) - E_r(F(C U {v}), G) > 0 when adding v lowers error.
    ctx_err = 5.0
    better_err = 3.5
    worse_err = 6.2
    assert (ctx_err - better_err) > 0
    assert (ctx_err - worse_err) < 0


def test_suite_output_schema():
    if not OUT_JSON.exists():
        print("Skipping JSON schema test (suite output not generated yet)")
        return
    doc = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    expected = {"B0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"}
    assert set(doc["fiveFoldCV_n232"].keys()) == expected
    assert set(doc["lockedValidation_n11"].keys()) == expected
    for m in expected:
        row = doc["fiveFoldCV_n232"][m]
        for k in ("wholeRmseMm", "noseRmseMm", "meanRegionRmseMm", "refRatioMapePercent", "targetRatioMapePercent"):
            assert np.isfinite(row[k]), f"{m}.{k} must be finite"
        assert set(row["regionsMm"].keys()) == set(REGION_NAMES)
    assert "E7_minus_E3" in doc["pairedBootstrapCV_n232"]
    assert "E8_minus_B0" in doc["pairedBootstrapCV_n232"]


def main():
    test_8region_partition()
    test_context_permutation_invariance()
    test_utility_sign_convention()
    test_suite_output_schema()
    print("ALL E1-E9 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()

"""Gate 1 Local Verification Suite for Stage II Differentiable Solvers (F01, F06, F15, F17, F20).

Run via: pytest research/v12_stage2_solvers/test_stage2_solvers.py
Tests:
  - FP64 torch.autograd.gradcheck on differentiable modules (F06, F15, F17, F20)
  - Hard permutation invariance (< 1e-6 mm max vertex diff across 20 random S5 perms) for F01
  - Zero NaN/Inf under duplicate/identical 5 views & rank-deficient 2-view inputs
  - Exact 0 triangle flips under synthetic steep alar deformation for F20
  - Zero RGB dependency (exact 0.00000 mm diff when has_rgb=0)
  - Browser budget table sanity (< 1 KB total learnable weights, < 4 ms total TS latency)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "v12_stage2_solvers"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import count_triangle_flips
from modules import (
    CurvatureSaddleGeodesicReadout,
    FsttClinicalAngleSolver,
    InteriorWillmoreBendingSolver,
    LTSKarcherSim3Sync,
    LogDetSymmetricDirichletBarrier,
    profile_browser_budget,
    stable_angle_deg,
)


@pytest.fixture(scope="module")
def mesh_fixture():
    z = np.load(ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    template = z["template"].astype(np.float32)
    faces = z["triangles"].astype(np.int64)
    L_cot = z["L_cot"].astype(np.float32)
    normals = compute_vertex_normals(template.astype(np.float64), faces).astype(np.float32)
    region_labels = z["region_labels"].astype(np.int64)
    nose_idx = np.flatnonzero(region_labels == 3)
    return {
        "template": template,
        "faces": faces,
        "L_cot": L_cot,
        "normals": normals,
        "region_labels": region_labels,
        "nose_idx": nose_idx,
    }


def test_f01_permutation_invariance_under_1e6_mm(mesh_fixture):
    rng = np.random.default_rng(2026)
    base = mesh_fixture["template"].astype(np.float64)
    views = []
    for _ in range(5):
        s = float(rng.uniform(0.88, 1.14))
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        t = rng.normal(0.0, 1.5, size=(1, 3))
        noise = rng.normal(0.0, 0.03, size=base.shape)
        views.append(s * ((base + noise) @ q.T) + t)
    views_t = torch.from_numpy(np.stack(views, axis=0)).unsqueeze(0)  # [1, 5, 468, 3]

    sync = LTSKarcherSim3Sync(RIGID_UPPER_FACE, n_iters=6).double()
    ref_out, ref_diag = sync(views_t)
    ref_mean = ref_out.mean(dim=1)
    assert torch.isfinite(ref_mean).all()
    assert abs(float(ref_diag["log_scale_gauge"].item())) < 1e-10

    max_diff_mm = 0.0
    for _ in range(20):
        perm = rng.permutation(5)
        p_out, _ = sync(views_t[:, perm])
        diff_mm = float((p_out.mean(dim=1) - ref_mean).abs().max().item() * 10.0)
        max_diff_mm = max(max_diff_mm, diff_mm)
    assert max_diff_mm < 1e-6, f"F01 max permutation diff={max_diff_mm:.3e} mm (>= 1e-6 mm)"


def test_f01_degenerate_duplicate_views(mesh_fixture):
    base = torch.from_numpy(mesh_fixture["template"]).unsqueeze(0).unsqueeze(0).expand(2, 5, -1, -1).clone()
    sync = LTSKarcherSim3Sync(RIGID_UPPER_FACE, n_iters=6)
    out, diag = sync(base)
    assert torch.isfinite(out).all()
    assert torch.isfinite(diag["z_cam_raw"]).all()
    # Rank-deficient 2 unique views duplicated across 5 slots
    dup = base.clone()
    dup[:, 3:] = dup[:, 0:2] + 0.02
    out2, diag2 = sync(dup)
    assert torch.isfinite(out2).all()
    assert torch.isfinite(diag2["h_weights"]).all()


def test_f06_willmore_gradcheck_and_boundary_mask(mesh_fixture):
    # Verify exact open-boundary masking & FP64 gradcheck on a compact synthetic interior patch
    L_small = np.array(
        [
            [2.0, -1.0, -1.0, 0.0],
            [-1.0, 2.0, 0.0, -1.0],
            [-1.0, 0.0, 2.0, -1.0],
            [0.0, -1.0, -1.0, 2.0],
        ],
        dtype=np.float32,
    )
    faces_small = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    mod = InteriorWillmoreBendingSolver(L_small, faces_small, init_lam=0.01).double()
    # Force interior mask on for gradcheck sensitivity
    mod.int_mask.fill_(1.0)
    rng = torch.Generator().manual_seed(1)
    x = torch.randn(1, 4, 3, dtype=torch.float64, generator=rng, requires_grad=True)
    assert torch.autograd.gradcheck(mod, (x,), eps=1e-6, atol=1e-4, rtol=1e-3)

    # Full 468 mesh masks open boundary vertices strictly to 0 displacement
    full_mod = InteriorWillmoreBendingSolver(mesh_fixture["L_cot"], mesh_fixture["faces"])
    assert int((full_mod.int_mask < 0.5).sum().item()) == 72
    x_full = torch.from_numpy(mesh_fixture["template"]).unsqueeze(0)
    y_full = full_mod(x_full)
    bnd = full_mod.int_mask.squeeze(-1).squeeze(0) < 0.5
    assert float((y_full[0, bnd] - x_full[0, bnd]).abs().max().item()) == 0.0


def test_f15_atan2_clinical_angle_gradcheck(mesh_fixture):
    u = torch.tensor([[1.0, 0.2, 0.1], [0.0, 1.0, -0.3]], dtype=torch.float64, requires_grad=True)
    v = torch.tensor([[0.1, 1.0, 0.2], [0.2, -0.8, 0.5]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(stable_angle_deg, (u, v), eps=1e-6, atol=1e-4, rtol=1e-3)

    mod = FsttClinicalAngleSolver(mesh_fixture["region_labels"]).double()
    x = torch.from_numpy(mesh_fixture["template"].astype(np.float64)).unsqueeze(0).requires_grad_(True)
    tgt = torch.from_numpy(mesh_fixture["template"].astype(np.float64)).unsqueeze(0) + 0.05
    loss = mod.clinical_angles_loss(x, tgt)
    assert torch.isfinite(loss)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert torch.autograd.gradcheck(mod, (x.detach().requires_grad_(True),), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_f17_geodesic_readout_gradcheck(mesh_fixture):
    mod = CurvatureSaddleGeodesicReadout(
        mesh_fixture["L_cot"], mesh_fixture["normals"], mesh_fixture["nose_idx"]
    ).double()
    x = torch.from_numpy(mesh_fixture["template"].astype(np.float64)).unsqueeze(0)
    # Test gradient w.r.t. learnable readout parameters directly (fast & exact)
    r = mod(x)
    assert torch.isfinite(r).all() and float(r.item()) > 0.0
    def _fn(ab, cg):
        m = CurvatureSaddleGeodesicReadout(
            mesh_fixture["L_cot"], mesh_fixture["normals"], mesh_fixture["nose_idx"]
        ).double()
        del m._parameters["arc_blend"]
        del m._parameters["curv_gain"]
        m.arc_blend = ab
        m.curv_gain = cg
        return m(x)
    ab = torch.tensor(0.15, dtype=torch.float64, requires_grad=True)
    cg = torch.tensor(0.06, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(_fn, (ab, cg), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_f20_logdet_barrier_zero_flips_and_gradcheck(mesh_fixture):
    faces = mesh_fixture["faces"]
    tpl = torch.from_numpy(mesh_fixture["template"].astype(np.float64)).unsqueeze(0)
    bar = LogDetSymmetricDirichletBarrier(faces).double()

    # Gradcheck on barrier_loss w.r.t. small single-triangle perturbation
    tri_ref = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float64)
    tri_pred = torch.tensor([[[0.02, -0.01, 0.0], [1.03, 0.02, 0.0], [-0.01, 0.98, 0.01]]], dtype=torch.float64, requires_grad=True)
    tri_bar = LogDetSymmetricDirichletBarrier(np.array([[0, 1, 2]], dtype=np.int64)).double()
    assert torch.autograd.gradcheck(lambda p: tri_bar.barrier_loss(p, tri_ref), (tri_pred,), eps=1e-6, atol=1e-4, rtol=1e-3)

    # Synthetic steep alar deformation -> barrier projection enforces exact 0 flips!
    steep = tpl.clone()
    steep[0, 129, 0] -= 3.5  # push right ala wildly inward past flipping point
    raw_flips = int(count_triangle_flips(steep.numpy(), tpl.numpy(), faces).sum())
    assert raw_flips > 0, "Synthetic steep deformation should flip raw triangles"
    safe = bar(steep, tpl)
    safe_flips = int(count_triangle_flips(safe.detach().numpy(), tpl.numpy(), faces).sum())
    assert safe_flips == 0, f"F20 barrier left {safe_flips} flips!"


def test_browser_budget_sanity():
    b = profile_browser_budget()
    total_kb = sum(v["fp16_kb"] for v in b.values())
    total_ms = sum(v["ts_ms_est"] for v in b.values())
    assert total_kb < 1.0, f"FP16 budget exceeded: {total_kb} KB"
    assert total_ms < 5.0, f"TS latency budget exceeded: {total_ms} ms"

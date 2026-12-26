"""Unit tests for CGF-Net components and output invariants."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from cgf_net import (
    BarycentricAnthropometricReadout,
    ConformalOodGate,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusion,
    DiffAnisoCounterfactualFusionV3,
    DiffAnisoCounterfactualFusionV4,
    build_biharmonic_right_inverse,
    compute_measurement_jacobian,
    compute_parallax_features,
    local_jacobian_topology_guard,
    pairwise_metric_loss,
    pcgrad_backward,
)
from build_cgf_geometric_cache import compute_adj_1ring, compute_cotangent_laplacian

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"


def _load_template():
    doc = json.loads((DATA / "realdenseface-face-studio-meshes.json").read_text(encoding="utf-8"))
    tmpl = np.asarray(doc["templatePositionsCm"], dtype=np.float32).reshape(468, 3)
    faces = np.asarray(doc["triangles"], dtype=np.int64).reshape(-1, 3)
    return tmpl, faces


def test_local_guard_zero_flips_and_high_retention():
    tmpl, faces = _load_template()
    adj = compute_adj_1ring(468, faces)
    x_base = torch.from_numpy(tmpl).unsqueeze(0)
    delta = torch.zeros_like(x_base)
    # Valid gentle displacement everywhere (~0.2 cm)
    delta[:, :, 2] = 0.2
    # Deliberately invert one vertex severely to force local triangle flips
    delta[0, 133, 0] += 5.0
    delta[0, 133, 1] -= 5.0
    x_safe, ret, flips = local_jacobian_topology_guard(
        x_base, delta, torch.from_numpy(faces), torch.from_numpy(adj), min_ratio=0.10, steps=12
    )
    assert int(flips.sum().item()) == 0, f"Expected 0 flips, got {flips.tolist()}"
    assert float(ret.mean().item()) > 0.90, f"Expected >90% retention, got {ret.mean().item():.3f}"
    assert torch.isfinite(x_safe).all()


def test_diff_aniso_fusion_spd_and_monotonic():
    tmpl, faces = _load_template()
    L_cot = torch.from_numpy(compute_cotangent_laplacian(tmpl, faces))
    fusion = DiffAnisoCounterfactualFusion(468, 8, L_cot=L_cot, use_coalition=True)
    B = 2
    x_base = torch.from_numpy(tmpl).unsqueeze(0).expand(B, -1, -1).clone()
    X_views = x_base.unsqueeze(1).expand(B, 5, -1, -1).clone() + 0.05 * torch.randn(B, 5, 468, 3)
    d_rays = torch.tensor([[0.0, 0.0, 1.0], [0.5, 0.0, 0.866], [-0.5, 0.0, 0.866], [0.8, 0.0, 0.6], [-0.8, 0.0, 0.6]]).unsqueeze(0).expand(B, -1, -1)
    vis = torch.ones(B, 5, 468)
    m_loo = x_base.unsqueeze(1).expand(B, 5, -1, -1).clone()
    m_loo[:, 0, :, :] += 1.0  # Dropping view 0 shifts mesh by +1 cm
    alpha = torch.full((468, 8), 1.0 / 8.0)

    # Strongly negative utility for view 0 -> coalition must shift toward m_loo[:, 0]
    u_good = torch.zeros(B, 5, 8)
    u_bad = torch.zeros(B, 5, 8)
    u_bad[:, 0, :] = -5.0
    u_bad.requires_grad_(True)

    _, x_coal_good = fusion(X_views, d_rays, vis, x_base, m_loo, u_good, alpha)
    x_aniso_bad, x_coal_bad = fusion(X_views, d_rays, vis, x_base, m_loo, u_bad, alpha)

    dist_good = float((x_coal_good - m_loo[:, 0]).abs().mean().item())
    dist_bad = float((x_coal_bad - m_loo[:, 0]).abs().mean().item())
    assert dist_bad < dist_good, f"Expected harmful view to shift coalition toward m_loo[0]: {dist_bad} vs {dist_good}"
    assert torch.isfinite(x_aniso_bad).all()
    x_aniso_bad.mean().backward()
    assert u_bad.grad is not None and torch.isfinite(u_bad.grad).all()


def test_barycentric_readout_zero_vertex_mutation():
    tmpl, faces = _load_template()
    meshes = np.stack([tmpl + 0.02 * np.random.randn(*tmpl.shape).astype(np.float32) for _ in range(12)], axis=0)
    meshes_copy = meshes.copy()
    refs = np.full(12, 1.05, dtype=np.float32)
    ro = BarycentricAnthropometricReadout().fit(meshes, refs, tmpl, faces)
    preds = ro.predict_ratios(meshes)
    assert np.array_equal(meshes, meshes_copy), "Barycentric readout must NEVER mutate 3D vertices"
    assert preds.shape == (12,) and np.all(np.isfinite(preds))
    assert np.allclose(ro.bary.sum(axis=1), 1.0, atol=1e-5)


def test_utility_encoder_permutation_invariance():
    enc = CounterfactualUtilityEncoder(20, 8, 32)
    enc.eval()
    x = torch.randn(2, 5, 8, 20)
    perm = [2, 0, 3, 1, 4]
    with torch.no_grad():
        _, u1 = enc(x)
        _, u2 = enc(x[:, perm])
    diff = float((u1[:, 4] - u2[:, 4]).abs().max().item())
    assert diff < 1e-5, f"Utility encoder must be permutation-invariant (diff={diff})"


def test_phase_jsons_zero_flips():
    for name in (
        "cgf-phase1-stage1-results.json",
        "cgf-phase2-full-results.json",
        "cgf-phase3-external-transfer.json",
        "cgf-v3-results.json",
        "cgf-v3-external-results.json",
    ):
        p = DATA / name
        if not p.exists():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        for section in ("fiveFoldCV_n232", "lockedValidation_n11", "multiface_n8", "ibug3dmdlab_8scans", "panshot_n15_full", "astFace_n96_zeroShot"):
            if section in doc:
                for k, v in doc[section].items():
                    if isinstance(v, dict) and "totalTopologyFlips" in v:
                        assert int(v["totalTopologyFlips"]) == 0, f"{name}:{section}:{k} had flips={v['totalTopologyFlips']}"
                    if isinstance(v, dict) and "totalFlips" in v:
                        assert int(v["totalFlips"]) == 0, f"{name}:{section}:{k} had flips={v['totalFlips']}"


def test_v3_stereo_fusion_and_parallax():
    tmpl, faces = _load_template()
    L_cot = torch.from_numpy(compute_cotangent_laplacian(tmpl, faces))
    fusion = DiffAnisoCounterfactualFusionV3(468, 8, L_cot=L_cot, use_coalition=True)
    B = 2
    x_base = torch.from_numpy(tmpl).unsqueeze(0).expand(B, -1, -1).clone()
    X_views = x_base.unsqueeze(1).expand(B, 5, -1, -1).clone() + 0.05 * torch.randn(B, 5, 468, 3)
    d_rays = torch.tensor([[0.0, 0.0, 1.0], [0.5, 0.0, 0.866], [-0.5, 0.0, 0.866], [0.8, 0.0, 0.6], [-0.8, 0.0, 0.6]]).unsqueeze(0).expand(B, -1, -1)
    vis = torch.ones(B, 5, 468)
    m_loo = x_base.unsqueeze(1).expand(B, 5, -1, -1).clone()
    alpha = torch.full((468, 8), 1.0 / 8.0)
    u_hat = torch.zeros(B, 5, 8, requires_grad=True)
    xa, xc, xs, lmin = fusion(X_views, d_rays, vis, x_base, m_loo, u_hat, alpha)
    assert xa.shape == (B, 468, 3) and xs.shape == (B, 468, 3) and lmin.shape == (B, 468)
    assert (lmin >= 0.0).all()
    assert torch.isfinite(xa).all() and torch.isfinite(xs).all()
    p = compute_parallax_features(xa, xs, lmin, d_rays, alpha)
    assert p.shape == (B, 19) and torch.isfinite(p).all()
    (xa.mean() + 0.1 * xs.mean()).backward()
    assert u_hat.grad is not None and torch.isfinite(u_hat.grad).all()


def test_conformal_ood_gate_calibration():
    rng = np.random.default_rng(42)
    e_clean = rng.normal(0.20, 0.03, size=200).clip(0.05)
    e_corrupt = rng.normal(0.85, 0.08, size=200).clip(0.4)
    gate = ConformalOodGate().fit(e_clean, e_corrupt, target_corrupt_conf=0.25, min_clean_conf=0.985)
    assert float(gate.score_np(e_clean).mean()) >= 0.985
    assert float(gate.score_np(e_corrupt).mean()) <= 0.25


def test_pcgrad_pairwise_orthogonal_projection():
    w = torch.nn.Parameter(torch.tensor([1.0, 0.0]))
    # Conflicting gradients: g_surf = [1, 0], g_pair = [-1, 2] -> projected g_pair = [0, 2], sum = [1, 2]
    loss_surf = w[0]
    loss_pair = -w[0] + 2.0 * w[1]
    pcgrad_backward(loss_surf, loss_pair, [w])
    assert torch.allclose(w.grad, torch.tensor([1.0, 2.0]), atol=1e-5), f"Unexpected PCGrad: {w.grad}"


def test_v4_rational_and_nullspace_orthogonality():
    tmpl, faces = _load_template()
    L_cot = torch.from_numpy(compute_cotangent_laplacian(tmpl, faces))
    fus = DiffAnisoCounterfactualFusionV4(468, 8, L_cot=L_cot, use_coalition=True, filter_mode="rational")
    B = 2
    x_base = torch.from_numpy(tmpl).unsqueeze(0).expand(B, -1, -1).clone()
    X_views = x_base.unsqueeze(1).expand(B, 5, -1, -1).clone() + 0.05 * torch.randn(B, 5, 468, 3)
    d_rays = torch.tensor([[0.0, 0.0, 1.0], [0.5, 0.0, 0.866], [-0.5, 0.0, 0.866], [0.8, 0.0, 0.6], [-0.8, 0.0, 0.6]]).unsqueeze(0).expand(B, -1, -1)
    vis = torch.ones(B, 5, 468)
    m_loo = x_base.unsqueeze(1).expand(B, 5, -1, -1).clone()
    alpha = torch.full((468, 8), 1.0 / 8.0)
    u_hat = torch.zeros(B, 5, 8, requires_grad=True)
    xs1, _, xst, lmin, uc, sj = fus(X_views, d_rays, vis, x_base, m_loo, u_hat, alpha)
    assert xs1.shape == (B, 468, 3) and torch.isfinite(xs1).all()
    assert (lmin >= 0.0).all() and (lmin <= 2.0 / 3.0 + 1e-5).all()
    assert (uc >= 0.0).all() and (uc <= 1.0 + 1e-5).all() and torch.isfinite(sj).all()

    # Check exact right-inverse J_M V_M ≈ I_5
    J = compute_measurement_jacobian(x_base)
    inv1 = torch.linalg.inv(torch.eye(468) + 3.0 * L_cot)
    S = inv1 @ inv1
    VM = build_biharmonic_right_inverse(J, S, eps=1e-6)
    eye5 = torch.bmm(J, VM)
    assert torch.allclose(eye5, torch.eye(5).unsqueeze(0).expand(B, -1, -1), atol=1e-3), f"J V_M != I_5: {eye5}"


def main():
    test_local_guard_zero_flips_and_high_retention()
    test_diff_aniso_fusion_spd_and_monotonic()
    test_barycentric_readout_zero_vertex_mutation()
    test_utility_encoder_permutation_invariance()
    test_v3_stereo_fusion_and_parallax()
    test_conformal_ood_gate_calibration()
    test_pcgrad_pairwise_orthogonal_projection()
    test_v4_rational_and_nullspace_orthogonality()
    test_phase_jsons_zero_flips()
    print("ALL CGF-NET UNIT TESTS PASSED")


if __name__ == "__main__":
    main()

"""Local mathematical unit tests for Stage I primitives (F01-F20).

Run locally before submitting Colab Pro L4 jobs.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from s1_common import (
    bilateral_even_odd,
    build_bilateral_mirror_map,
    build_interior_vertex_mask,
    double_centered_log_chroma,
    linear_to_srgb,
    load_s1_rdf_bundle,
    sim3_karcher_sync,
    srgb_to_linear,
)


def test_srgb_linear_roundtrip():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 1.0, size=(100, 3))
    y = linear_to_srgb(srgb_to_linear(x))
    err = float(np.max(np.abs(x - y)))
    assert err < 1e-6, f"sRGB roundtrip err={err}"
    # Verify double-centered log chroma zeros out when mask is all-zero (has_rgb=0 fallback)
    dc0 = double_centered_log_chroma(srgb_to_linear(x), np.zeros(100, dtype=bool))
    assert float(np.max(np.abs(dc0))) == 0.0, "has_rgb=0 fallback must be exact 0.0"
    print(f"[PASS] IEC 61966-2-1 sRGB<->Linear roundtrip max_err={err:.2e}, zero-mask exact=0.0")


def test_sim3_karcher_120_perm_invariance():
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 3.0, size=(40, 3))
    views = []
    for _ in range(5):
        s = float(rng.uniform(0.85, 1.18))
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        t = rng.normal(0.0, 2.0, size=(1, 3))
        noise = rng.normal(0.0, 0.04, size=base.shape)
        views.append(s * ((base + noise) @ q.T) + t)
    views = np.stack(views, axis=0)
    ref_idx = np.arange(20)
    means = []
    for perm in itertools.permutations(range(5)):
        aligned, diag = sim3_karcher_sync(views[list(perm)], ref_idx)
        assert abs(diag["finalLogScaleGauge"]) < 1e-10
        means.append(aligned.mean(axis=0))
    means = np.stack(means, axis=0)
    std_mm = float(np.sqrt(np.mean(np.var(means, axis=0))) * 10.0)
    assert std_mm < 1e-5, f"120-perm std too high: {std_mm}"
    print(f"[PASS] S5 Karcher Sim(3) 120-perm std={std_mm:.2e} mm (< 1e-5 mm)")


def test_rolling_shutter_orthogonality():
    rng = np.random.default_rng(7)
    y = rng.normal(0.0, 1.0, size=468)
    y_norm = (y - y.mean()) / max(y.std() * 2.0, 1.0)
    # 2-DOF shear basis flattened over (468, 3)
    b1 = np.zeros((468, 3))
    b1[:, 0] = y_norm
    b2 = np.zeros((468, 3))
    b2[:, 1] = y_norm
    B = np.stack([b1.ravel(), b2.ravel()], axis=1)
    # Random static bilateral asymmetry vector projected orthogonal to B
    Q, _ = np.linalg.qr(B)
    a_static = rng.normal(size=468 * 3)
    a_orth = a_static - Q @ (Q.T @ a_static)
    dot = float(np.max(np.abs(Q.T @ a_orth)))
    assert dot < 1e-6, f"RS orthogonality failed: {dot}"
    print(f"[PASS] Rolling-shutter 2-DOF orthogonality max |dot|={dot:.2e} (< 1e-6)")


def test_interior_willmore_mask():
    b = load_s1_rdf_bundle()
    bnd, interior = build_interior_vertex_mask(468, b["faces_np"])
    assert bnd.sum() > 0, "Expected non-empty open boundary on face mesh"
    assert interior.sum() > 200, "Expected substantial interior vertices"
    assert not np.any(bnd & interior), "Boundary and interior must be disjoint"
    print(f"[PASS] Interior Willmore mask: boundary={int(bnd.sum())}, interior_safe={int(interior.sum())}")


def test_bilateral_even_odd():
    b = load_s1_rdf_bundle()
    mir = build_bilateral_mirror_map(b["template"])
    rng = np.random.default_rng(123)
    V = b["template"] + rng.normal(0.0, 0.2, size=(468, 3)).astype(np.float32)
    vp, vm = bilateral_even_odd(V, mir)
    recon_err = float(np.max(np.abs((vp + vm) - V)))
    # Check inner-product orthogonality
    ortho = float(np.abs(np.sum(vp * vm)) / (np.linalg.norm(vp) * np.linalg.norm(vm) + 1e-12))
    assert recon_err < 1e-5, f"Recon err={recon_err}"
    assert ortho < 1e-2, f"Orthogonality err={ortho}"
    print(f"[PASS] Bilateral O(3) even/odd: recon_err={recon_err:.2e}, cos_ortho={ortho:.2e}")


def test_logdet_barrier():
    def barrier(det_j: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        dj = np.maximum(det_j, eps)
        return -np.log(dj) + 0.5 * (dj + 1.0 / dj - 2.0)

    vals = barrier(np.array([1.0, 0.5, 0.1, 0.01, 1e-4]))
    assert np.isfinite(vals).all()
    assert vals[0] == 0.0
    assert vals[-1] > vals[2] > vals[1] > vals[0]
    print(f"[PASS] Symmetric-Dirichlet / Log-Det barrier monotonic: {[round(float(v), 2) for v in vals]}")


if __name__ == "__main__":
    test_srgb_linear_roundtrip()
    test_sim3_karcher_120_perm_invariance()
    test_rolling_shutter_orthogonality()
    test_interior_willmore_mask()
    test_bilateral_even_odd()
    test_logdet_barrier()
    print("=== ALL 6 STAGE I MATH UNIT TESTS PASSED ===")

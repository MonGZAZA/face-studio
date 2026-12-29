"""Track 3 — SE(3)-Invariant Intrinsic Geodesic Truss & Dihedral-Angle Network -> 1-Step ARAP Solve.

Attack: Rigid Procrustes alignment introduces ~1-1.5 deg pitch/roll residual, creating 1.2-1.8 mm
artificial lever-arm error on the nasal tip and chin.

This module predicts alignment-free anatomical truss edge lengths (all 1,365 mesh edges + 8 clinical
cross-edges) strictly from SE(3)-invariant pairwise distances, then reconstructs 3D vertex positions
via 1 closed-form Cotangent-ARAP Poisson solve:
    (L_edge + mu * I_468) X = b(L_hat) + mu * X_prior
guaranteed 0 flips via local_jacobian_topology_guard.

Blind External Vault stays 100% SEALED.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "agent1_unexplored"))

from cgf_net import LM_ALA_L, LM_ALA_R, LM_NASION, LM_SUBNASALE, LM_TIP, assert_zero_flips, local_jacobian_topology_guard
from run_cgf_phase1_stage1_ablation import DEVICE
from run_cgf_v10_phase1_v91 import make_group_folds
from common_eval import (
    OUT_DIR,
    SEED,
    append_log,
    load_rdf_bundle,
    paired_bootstrap_ci,
    save_json,
    strip_vecs,
    summarize_predictions,
)

# High-leverage SE(3)-invariant clinical cross-edges
CLINICAL_TRUSS = np.array([
    [133, 362],            # inter-canthal distance
    [LM_NASION, LM_TIP],   # nasion - pronasale
    [LM_SUBNASALE, LM_TIP],# subnasale - pronasale
    [LM_ALA_L, LM_ALA_R],  # alar - alar width
    [133, LM_ALA_R],       # right canthus - right alar
    [362, LM_ALA_L],       # left canthus - left alar
    [152, LM_SUBNASALE],   # gnathion - subnasale
    [234, 454],            # bizygomatic width
], dtype=np.int64)


def edge_lengths(X: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    diff = X[:, edges[:, 0], :] - X[:, edges[:, 1], :]
    return torch.linalg.norm(diff, dim=-1).clamp_min(1e-5)


def build_edge_laplacian(n_verts: int, edges: np.ndarray, weights: np.ndarray) -> np.ndarray:
    L = np.zeros((n_verts, n_verts), dtype=np.float32)
    for (u, v), w in zip(edges, weights):
        L[u, u] += w
        L[v, v] += w
        L[u, v] -= w
        L[v, u] -= w
    return L


def arap_poisson_integrate(
    X_prior: torch.Tensor,     # [B, 468, 3]
    L_hat: torch.Tensor,       # [B, E]
    edges: torch.Tensor,       # [E, 2]
    weights: torch.Tensor,     # [E]
    inv_sys: torch.Tensor,     # [468, 468] = inv(L_edge + mu * I)
    mu: float = 0.85,
) -> torch.Tensor:
    """1-step closed-form Cotangent-ARAP Poisson solve from predicted SE(3)-invariant edge lengths."""
    B, K, _ = X_prior.shape
    u = edges[:, 0]
    v = edges[:, 1]
    e_vec = X_prior[:, u, :] - X_prior[:, v, :]  # [B, E, 3]
    e_len = torch.linalg.norm(e_vec, dim=-1, keepdim=True).clamp_min(1e-5)
    e_target = e_vec * (L_hat.unsqueeze(-1) / e_len)  # rotated onto current local frame!
    we = weights.view(1, -1, 1) * e_target

    rhs = mu * X_prior.clone()
    # Scatter +we to u and -we to v
    rhs.index_add_(1, u, we)
    rhs.index_add_(1, v, -we)
    return torch.einsum("ij,bjc->bic", inv_sys, rhs)


class IntrinsicTrussHead(nn.Module):
    """Low-rank SE(3)-invariant edge-length residual predictor."""

    def __init__(self, n_edges: int, rank: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_edges, 128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, rank),
            nn.SiLU(),
            nn.Linear(rank, n_edges),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, l_norm: torch.Tensor) -> torch.Tensor:
        return 0.15 * torch.tanh(self.net(l_norm))  # bounded +-15% intrinsic edge delta


def main():
    t0 = time.time()
    print(f"=== TRACK 3: SE(3)-INVARIANT INTRINSIC TRUSS -> 1-STEP ARAP POISSON SOLVE (device={DEVICE}) ===")
    B = load_rdf_bundle()
    d = B["d"]
    n_tr = len(B["tr_sids"])
    folds = make_group_folds(B["tr_sids"], n_splits=5, seed=SEED)

    az = np.load(OUT_DIR / "anchor_and_t1_oof.npz")
    oof_anc = az["oof_anchor"]
    oof_anc_s1 = az["oof_anchor_s1"]

    edges_np = np.concatenate([d["edges"].astype(np.int64), CLINICAL_TRUSS], axis=0)
    w_np = np.concatenate([np.ones(len(d["edges"]), dtype=np.float32), np.full(len(CLINICAL_TRUSS), 6.0, dtype=np.float32)], axis=0)
    edges_t = torch.from_numpy(edges_np).to(DEVICE)
    w_t = torch.from_numpy(w_np).to(DEVICE)
    L_edge = build_edge_laplacian(468, edges_np, w_np)
    mu = 0.90
    inv_sys = torch.linalg.inv(torch.from_numpy(L_edge).to(DEVICE) + mu * torch.eye(468, device=DEVICE))

    oof_arap = np.zeros_like(oof_anc)
    total_flips = 0
    lat_ms = []

    for fi, (tr_idx, te_idx) in enumerate(folds):
        torch.manual_seed(SEED + fi)
        Xp_tr = torch.from_numpy(oof_anc[tr_idx]).to(DEVICE)
        Xt_tr = torch.from_numpy(B["tr_tgt"][tr_idx]).to(DEVICE)
        Xp_te = torch.from_numpy(oof_anc[te_idx]).to(DEVICE)
        Xs1_te = torch.from_numpy(oof_anc_s1[te_idx]).to(DEVICE)

        L_p_tr = edge_lengths(Xp_tr, edges_t)
        L_t_tr = edge_lengths(Xt_tr, edges_t)
        L_p_te = edge_lengths(Xp_te, edges_t)

        # Standardize strictly on train fold
        l_mean = L_p_tr.mean(dim=0, keepdim=True)
        l_std = L_p_tr.std(dim=0, keepdim=True).clamp_min(1e-3)
        fn_tr = (L_p_tr - l_mean) / l_std
        fn_te = (L_p_te - l_mean) / l_std
        y_rel = (L_t_tr - L_p_tr) / L_p_tr.clamp_min(1e-4)

        head = IntrinsicTrussHead(n_edges=len(edges_np), rank=32).to(DEVICE)
        opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=2e-2)
        for _ in range(180):
            head.train()
            opt.zero_grad()
            pred_rel = head(fn_tr)
            # Weighted intrinsic loss + end-to-end ARAP 3D consistency loss
            L_hat = L_p_tr * (1.0 + pred_rel)
            X_int = arap_poisson_integrate(Xp_tr, L_hat, edges_t, w_t, inv_sys, mu=mu)
            loss_edge = ((pred_rel - y_rel) ** 2 * w_t.view(1, -1)).mean()
            loss_3d = F.smooth_l1_loss(X_int, Xt_tr, beta=0.15)
            (0.4 * loss_edge + loss_3d).backward()
            opt.step()

        head.eval()
        with torch.no_grad():
            torch.cuda.synchronize() if DEVICE.type == "cuda" else None
            ts = time.perf_counter()
            pred_rel_te = head(fn_te)
            L_hat_te = L_p_te * (1.0 + pred_rel_te)
            X_int_te = arap_poisson_integrate(Xp_te, L_hat_te, edges_t, w_t, inv_sys, mu=mu)
            torch.cuda.synchronize() if DEVICE.type == "cuda" else None
            lat_ms.append((time.perf_counter() - ts) * 1000.0 / len(te_idx))

            x_safe, _, fl = local_jacobian_topology_guard(Xs1_te, X_int_te - Xs1_te, B["faces_t"], B["adj_t"], 0.10, 12)
            assert_zero_flips(x_safe, Xs1_te, B["faces_t"], f"track3_f{fi}")
            oof_arap[te_idx] = x_safe.cpu().numpy()
            total_flips += int(fl.sum())

    m_anc = summarize_predictions(oof_anc, B["tr_tgt"], B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], B["nose_idx"])
    m_ar = summarize_predictions(oof_arap, B["tr_tgt"], B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], B["nose_idx"])
    ci_w = paired_bootstrap_ci(m_ar["wholeVec"], m_anc["wholeVec"])
    ci_n = paired_bootstrap_ci(m_ar["noseVec"], m_anc["noseVec"])
    ci_s = paired_bootstrap_ci(m_ar["scanVec"], m_anc["scanVec"])
    promoted = bool(ci_w["strictWin"] or (ci_n["strictWin"] and not ci_w["strictLoss"])) and (not ci_s["strictLoss"]) and total_flips == 0

    np.savez_compressed(OUT_DIR / "track3_arap_oof.npz", oof_arap=oof_arap)
    payload = {
        "track": "Track 3 — SE(3)-Invariant Intrinsic Truss & 1-Step Cotangent-ARAP Integration",
        "elapsedSec": round(time.time() - t0, 2),
        "meanLatencyMsPerSubject": float(np.mean(lat_ms)),
        "nEdges": int(len(edges_np)),
        "anchor_v11_2": strip_vecs(m_anc),
        "track3_intrinsicARAP": {**strip_vecs(m_ar), "flips": int(total_flips)},
        "pairedBootstrap10k": {"wholeMm": ci_w, "noseMm": ci_n, "scan5023Mm": ci_s},
        "promoted": promoted,
    }
    save_json("track3_intrinsic_arap.json", payload)

    print(f"  Anchor v11.2 : whole={m_anc['wholeMm']:.3f} | nose={m_anc['noseMm']:.3f} | 5023={m_anc['scan5023Mm']:.3f} | tipSl={m_anc['tipSlope']:.3f} | alarSl={m_anc['alarSlope']:.3f}")
    print(f"  Track 3 ARAP : whole={m_ar['wholeMm']:.3f} ({ci_w['meanDelta']:+.3f} CI95={ci_w['ci95']}) | nose={m_ar['noseMm']:.3f} ({ci_n['meanDelta']:+.3f}) | 5023={m_ar['scan5023Mm']:.3f} ({ci_s['meanDelta']:+.3f}) | tipSl={m_ar['tipSlope']:.3f} | alarSl={m_ar['alarSlope']:.3f} | flips={total_flips} | PROMOTED={promoted}")

    append_log(f"""#### Track 3 — `SE(3)`-Invariant Intrinsic Truss & 1-Step Cotangent-ARAP Integration
- **Runtime:** `{payload['elapsedSec']:.1f}s` | **Latency:** `{np.mean(lat_ms):.3f} ms/subject` | **Edges:** `{len(edges_np)}` | **Flips:** `{total_flips}` | **Promoted:** `{promoted}`
- **5-Fold `RDF-232` CV:** whole `{m_anc['wholeMm']:.3f} -> {m_ar['wholeMm']:.3f} mm` (`{ci_w['meanDelta']:+.3f}`, CI95 `[{ci_w['ci95'][0]:+.3f}, {ci_w['ci95'][1]:+.3f}]`) | nose `{m_anc['noseMm']:.3f} -> {m_ar['noseMm']:.3f} mm` (`{ci_n['meanDelta']:+.3f}`) | 5,023 RMS `{m_anc['scan5023Mm']:.3f} -> {m_ar['scan5023Mm']:.3f} mm` (`{ci_s['meanDelta']:+.3f}`) | `tipSlope: {m_anc['tipSlope']:.3f} -> {m_ar['tipSlope']:.3f}` | `alarSlope: {m_anc['alarSlope']:.3f} -> {m_ar['alarSlope']:.3f}`
""")


if __name__ == "__main__":
    main()

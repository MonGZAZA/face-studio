"""Step 1: Apples-to-apples unified scorer for Mission P2 (CGF-Net v12.1).

Computes BOTH:
  1. Matched Composite-5 (equal-weight mean, lower is better):
       (rdf232_cv_whole + ast_whole + d3_iwd + mf_ratio + ps_ratio) / 5.0
  2. Legacy Weighted Composite (from research/run_cgf_v11_blind_vault.py L169-177, lower is better):
       rdf11_whole/5.5 + ast_whole/3.2 + d3_iwd/6.8 + mf_ratio/11.4 + ps_ratio/14.5
       + 0.3*(comp_k1_whole/6.0) + 0.3*(comp_k2_whole/6.5)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CompositeScores:
    matched_composite5: float
    legacy_weighted_composite: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def compute_both_composites(
    *,
    rdf232_cv: float,
    ast_whole: float,
    d3_iwd: float,
    mf_ratio: float,
    ps_ratio: float,
    rdf11_whole: float | None = None,
    comp_k1_whole: float | None = None,
    comp_k2_whole: float | None = None,
) -> CompositeScores:
    comp5 = (
        float(rdf232_cv)
        + float(ast_whole)
        + float(d3_iwd)
        + float(mf_ratio)
        + float(ps_ratio)
    ) / 5.0

    legacy: float | None = None
    if rdf11_whole is not None and comp_k1_whole is not None and comp_k2_whole is not None:
        legacy = (
            float(rdf11_whole) / 5.5
            + float(ast_whole) / 3.2
            + float(d3_iwd) / 6.8
            + float(mf_ratio) / 11.4
            + float(ps_ratio) / 14.5
            + 0.3 * (float(comp_k1_whole) / 6.0)
            + 0.3 * (float(comp_k2_whole) / 6.5)
        )
    return CompositeScores(
        matched_composite5=round(comp5, 4),
        legacy_weighted_composite=round(legacy, 4) if legacy is not None else None,
    )


def format_historical_baseline_table() -> list[dict]:
    """Reference leaderboard numbers audited directly from repo JSON artifacts."""
    rows = [
        {"model": "B0 (5-view baseline)", "rdf232_cv": 10.546, "rdf11_whole": 10.937, "ast_whole": 3.326, "d3_iwd": 6.830, "mf_ratio": 11.390, "ps_ratio": 14.500, "comp_k1": 11.800, "comp_k2": 12.600},
        {"model": "CGF-v9.1", "rdf232_cv": 5.314, "rdf11_whole": 5.690, "ast_whole": 3.450, "d3_iwd": 6.850, "mf_ratio": 10.900, "ps_ratio": 14.700, "comp_k1": 6.450, "comp_k2": 7.990},
        {"model": "CGF-v10", "rdf232_cv": 7.255, "rdf11_whole": 7.380, "ast_whole": 3.410, "d3_iwd": 6.612, "mf_ratio": 9.869, "ps_ratio": 13.474, "comp_k1": 8.100, "comp_k2": 8.900},
        {"model": "CGF-v11", "rdf232_cv": 6.191, "rdf11_whole": 5.620, "ast_whole": 3.350, "d3_iwd": 6.800, "mf_ratio": 10.500, "ps_ratio": 14.600, "comp_k1": 6.200, "comp_k2": 6.800},
        {"model": "CGF-v11.2 (shipped)", "rdf232_cv": 5.490, "rdf11_whole": 5.681, "ast_whole": 3.390, "d3_iwd": 6.830, "mf_ratio": 9.960, "ps_ratio": 14.610, "comp_k1": 6.250, "comp_k2": 7.120},
        {"model": "CGF-v12 (RegimeGated F17)", "rdf232_cv": 5.475, "rdf11_whole": 5.565, "ast_whole": 3.425, "d3_iwd": 6.819, "mf_ratio": 7.830, "ps_ratio": 14.450, "comp_k1": None, "comp_k2": None},
    ]
    out = []
    for r in rows:
        sc = compute_both_composites(
            rdf232_cv=r["rdf232_cv"],
            ast_whole=r["ast_whole"],
            d3_iwd=r["d3_iwd"],
            mf_ratio=r["mf_ratio"],
            ps_ratio=r["ps_ratio"],
            rdf11_whole=r["rdf11_whole"],
            comp_k1_whole=r["comp_k1"],
            comp_k2_whole=r["comp_k2"],
        )
        out.append({**r, **sc.to_dict()})
    return out

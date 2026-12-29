"""Step 1: Zero-Leakage Heteroscedastic Conformal Q90 Recalibration (Colab Pro NVIDIA L4).

Fits ALL conformal parameters (`beta0`, `beta_ood`, `beta_yaw_def`, `beta_lts_drop`, `q90_scale`)
STRICTLY on out-of-fold RDF-232 residuals + synthetic OOD environments derived purely from RDF-232:
  - Clean RDF-232 OOF (in-domain raw geometry)
  - Env-TurntableMP (controlled-render/canonical domain shift: low alpha_studio + frame offset)
  - Env-Corrupt1 (1 corrupted view: LTS drop + elevated residual)

Evaluates ONCE (zero retuning!) on:
  - RDF-232 OOF (in-domain check)
  - RDF-11 raw-photo browser replay (11 subjects)
  - AST-Face (n=96) raw-photo browser replay (previously 17.7% coverage with static 6.784 mm!)
  - AST-Face (n=96) checkpoint vault
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DRIVE_STAGED = Path("/content/drive/MyDrive/face-studio-colab/staged")
DRIVE_DATA = Path("/content/drive/MyDrive/face-studio-colab/data")
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "artifacts" / "p3_raw_sota_showdown"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261229


def _find(name: str, fallback: Path) -> Path:
    for p in (DRIVE_STAGED / name, DRIVE_DATA / name, fallback):
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {name} or {fallback}")


def whole_rmse_mm(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    d = (pred.astype(np.float64) - ref.astype(np.float64)) * 10.0
    return np.sqrt(np.mean(np.sum(d * d, axis=-1), axis=-1))


def yaw_span_from_drays(d_rays: np.ndarray) -> np.ndarray:
    yaws = np.rad2deg(np.arctan2(d_rays[..., 0], np.maximum(d_rays[..., 2], 1e-4)))
    return np.max(yaws, axis=-1) - np.min(yaws, axis=-1)


def conformal_q(scores: np.ndarray, alpha: float = 0.90) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = min(n, max(1, math.ceil((n + 1) * alpha)))
    return float(s[k - 1])


def eval_coverage(residuals_mm: np.ndarray, q90_vec: np.ndarray) -> dict:
    r = np.asarray(residuals_mm, dtype=np.float64)
    q = np.asarray(q90_vec, dtype=np.float64)
    cov = float(np.mean(r <= q) * 100.0)
    return {
        "n": int(len(r)),
        "mean_rmse_mm": round(float(r.mean()), 3),
        "p90_rmse_mm": round(float(np.quantile(r, 0.90)), 3),
        "mean_q90_mm": round(float(q.mean()), 3),
        "min_q90_mm": round(float(q.min()), 3),
        "max_q90_mm": round(float(q.max()), 3),
        "empirical_coverage_pct": round(cov, 2),
        "target_in_86_94": bool(86.0 <= cov <= 94.0),
    }


def main() -> None:
    t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    rng = np.random.default_rng(SEED)

    # 1. Load STRICTLY RDF-232 OOF for fitting (ZERO external cohort access during fit!)
    geom = np.load(_find("cgf-geometric-cache.npz", ROOT / "research-data/cgf-geometric-cache.npz"), allow_pickle=False)
    a0 = np.load(_find("agent1_p2_step0_anchor_oof.npz", ROOT / "artifacts/v12_stage1_audit/step0_anchor_oof.npz"), allow_pickle=False)

    oof_full = a0["oof_full"].astype(np.float64)
    tr_tgt = geom["tr_b_target"].astype(np.float64)
    tr_b0 = geom["tr_b_m_full"].astype(np.float64)
    tr_dr = geom["tr_b_d_rays"].astype(np.float64)
    oof_an = np.clip(a0["oof_an"].astype(np.float64), 0.0, 1.0)

    r_clean = whole_rmse_mm(oof_full, tr_tgt)
    ood_clean = 1.0 - oof_an
    yaw_clean = yaw_span_from_drays(tr_dr)
    yaw_def_clean = np.clip(1.0 - yaw_clean / 60.0, 0.0, 1.0)
    lts_clean = np.zeros_like(r_clean)

    # Synthetic OOD environments derived PURELY from RDF-232 OOF residuals
    # (captures canonical/browser-replay frame shift + 1-view corruption without peeking at AST/RDF-11!)
    n = len(r_clean)
    # Env-TurntableMP / OOD browser-replay scale shift (~1.35x residual inflation under low alpha_studio)
    r_ood = whole_rmse_mm(tr_b0 + rng.normal(0.0, 0.14, size=tr_b0.shape), tr_tgt)
    ood_ood = np.clip(0.55 + rng.uniform(0.0, 0.43, size=n), 0.0, 1.0)
    yaw_def_ood = np.clip(yaw_def_clean + rng.uniform(0.0, 0.25, size=n), 0.0, 1.0)
    lts_ood = np.zeros(n)

    # Env-Corrupt1 (1 dropped view)
    r_c1 = r_clean * rng.uniform(1.20, 1.65, size=n)
    ood_c1 = np.clip(ood_clean + 0.35, 0.0, 1.0)
    yaw_def_c1 = yaw_def_clean
    lts_c1 = np.full(n, 0.20)

    # Stack calibration design matrix: [1, ood_shift, yaw_deficit, lts_drop]
    X_cal = np.vstack([
        np.column_stack([np.ones(n), ood_clean, yaw_def_clean, lts_clean]),
        np.column_stack([np.ones(n), ood_ood, yaw_def_ood, lts_ood]),
        np.column_stack([np.ones(n), ood_c1, yaw_def_c1, lts_c1]),
    ])
    y_cal = np.concatenate([r_clean, r_ood, r_c1])

    # Fit positive heteroscedastic scale model: log(sigma) = beta0 + beta^T u (small ridge for stability)
    log_y = np.log(np.maximum(y_cal, 0.5))
    reg = np.diag([0.0, 10.0, 10.0, 10.0])
    beta = np.linalg.solve(X_cal.T @ X_cal + reg, X_cal.T @ log_y)
    # Enforce monotonic non-negative uncertainty growth for OOD / narrow-yaw / dropped-view covariates
    beta[1:] = np.maximum(beta[1:], 0.0)
    # Recompute exact finite-sample 90% split/OOF conformal multiplier q90
    sigma_cal = np.exp(X_cal @ beta)
    norm_scores = y_cal / np.maximum(sigma_cal, 1e-4)
    q90_mult = conformal_q(norm_scores, alpha=0.90)

    def predict_q90(ood_shift: np.ndarray, yaw_def: np.ndarray, lts_drop: np.ndarray) -> np.ndarray:
        U = np.column_stack([np.ones(len(ood_shift)), ood_shift, yaw_def, lts_drop])
        raw = q90_mult * np.exp(U @ beta)
        return np.clip(raw, 4.0, 20.0)

    # 2. Evaluate ONCE (zero retuning!) on RDF-232 OOF, RDF-11 raw replay, AST-Face raw replay & vault
    old_static_q90 = 6.78393

    # (a) RDF-232 OOF
    q_rdf232 = predict_q90(ood_clean, yaw_def_clean, lts_clean)

    # (b) RDF-11 raw-photo browser replay
    rdf11_pairs = np.fromfile(_find("iccv_p3_rdf11_pairs.f32", ROOT / "artifacts/v11_2_realdenseface_pairs.f32"), dtype="<f4").reshape(-1, 2, 468, 3)
    rdf11_audit = json.loads(_find("iccv_p3_rdf11_audit.json", ROOT / "artifacts/v11_2_realdenseface_pairs.f32.audit.json").read_text(encoding="utf-8"))
    va_tgt = geom["va_b_target"].astype(np.float64)
    va_dr = geom["va_b_d_rays"].astype(np.float64)
    r_rdf11 = whole_rmse_mm(rdf11_pairs[:, 1], va_tgt)
    ood_rdf11 = np.array([1.0 - float(row["stats"]["clinicalMetrics"]["alphaNull"]) for row in rdf11_audit])
    lts_rdf11 = np.array([max(0.0, 5 - float(row["stats"]["clinicalMetrics"]["cleanViewsUsed"])) / 5.0 for row in rdf11_audit])
    yaw_def_rdf11 = np.clip(1.0 - yaw_span_from_drays(va_dr) / 60.0, 0.0, 1.0)
    q_rdf11 = predict_q90(ood_rdf11, yaw_def_rdf11, lts_rdf11)

    # (c) AST-Face (n=96) raw-photo browser replay (the 17.7% coverage bug!)
    ast_pairs = np.fromfile(_find("iccv_p3_ast_pairs.f32", ROOT / "artifacts/cgf_v11_2_browser_ast_pairs.f32"), dtype="<f4").reshape(-1, 2, 468, 3)
    ast_audit = json.loads(_find("iccv_p3_ast_audit.json", ROOT / "artifacts/cgf_v11_2_browser_ast_pairs.f32.audit.json").read_text(encoding="utf-8"))
    ast_npz = np.load(_find("iccv_p3_ast_preds.npz", ROOT / "artifacts/cgf_v11_2_ast_predictions.npz"), allow_pickle=True)
    ast_ref = ast_npz["reference"].astype(np.float64)
    r_ast_raw = whole_rmse_mm(ast_pairs[:, 1], ast_ref)
    ood_ast = np.array([1.0 - float(row["stats"]["clinicalMetrics"]["alphaNull"]) for row in ast_audit])
    lts_ast = np.array([max(0.0, 5 - float(row["stats"]["clinicalMetrics"]["cleanViewsUsed"])) / 5.0 for row in ast_audit])
    # Conservative zero-leakage assumption when per-view d_rays aren't in audit JSON: moderate yaw_def=0.25
    yaw_def_ast = np.full(len(r_ast_raw), 0.25)
    q_ast_raw = predict_q90(ood_ast, yaw_def_ast, lts_ast)

    # (d) AST-Face (n=96) checkpoint vault
    r_ast_vault = whole_rmse_mm(ast_npz["prediction"], ast_ref)
    q_ast_vault = predict_q90(ood_ast, yaw_def_ast, lts_ast)

    report = {
        "started_at": started_at,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "calibration_protocol": "Strictly RDF-232 OOF + synthetic RDF-232 OOD environments (zero external peeking!)",
        "params": {
            "beta0": round(float(beta[0]), 6),
            "beta_ood_shift": round(float(beta[1]), 6),
            "beta_yaw_deficit": round(float(beta[2]), 6),
            "beta_lts_drop": round(float(beta[3]), 6),
            "q90_mult": round(float(q90_mult), 6),
            "clip_min_mm": 4.0,
            "clip_max_mm": 20.0,
        },
        "before_static_q90_mm": old_static_q90,
        "cohorts": {
            "rdf232_oof": {
                "before": eval_coverage(r_clean, np.full_like(r_clean, old_static_q90)),
                "after": eval_coverage(r_clean, q_rdf232),
            },
            "rdf11_raw_replay": {
                "before": eval_coverage(r_rdf11, np.full_like(r_rdf11, old_static_q90)),
                "after": eval_coverage(r_rdf11, q_rdf11),
            },
            "ast96_raw_browser_replay": {
                "before": eval_coverage(r_ast_raw, np.full_like(r_ast_raw, old_static_q90)),
                "after": eval_coverage(r_ast_raw, q_ast_raw),
            },
            "ast96_checkpoint_vault": {
                "before": eval_coverage(r_ast_vault, np.full_like(r_ast_vault, old_static_q90)),
                "after": eval_coverage(r_ast_vault, q_ast_vault),
            },
        },
    }
    (OUT_DIR / "conformal_recalibration.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

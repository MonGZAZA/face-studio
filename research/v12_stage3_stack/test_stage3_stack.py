"""Stage III Verification Suite — Frozen Checkpoint Integrity, Flip & Leakage Checks.

Run via: pytest research/v12_stage3_stack/test_stage3_stack.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "research" / "v12_stage3_stack"
OUT_DIR = ROOT / "artifacts" / "v12_stage3_stack"


def test_zero_leakage_no_sealed_vault_refs():
    hits = []
    for pf in sorted(CODE_DIR.glob("*.py")):
        if pf.name == "test_stage3_stack.py":
            continue
        for idx, line in enumerate(pf.read_text(encoding="utf-8").splitlines(), 1):
            s = line.strip()
            if s.startswith("#"):
                continue
            low = s.lower()
            for tok in ("sealed_blind_vault", "va_b_", "va_c_", "va_verts", "d3_rgb", "mf_rgb", "ps_rgb"):
                if tok in low:
                    hits.append(f"{pf.name}:{idx}: {tok}")
    assert not hits, f"Leakage / sealed-vault references detected: {hits}"


def test_frozen_checkpoint_exists_and_sha256_matches():
    ckpt_p = OUT_DIR / "CGF-v12-Apex-Frozen.pt"
    sha_p = OUT_DIR / "CGF-v12-Apex-Frozen.sha256"
    assert ckpt_p.exists(), "Frozen checkpoint missing"
    assert sha_p.exists(), "SHA-256 manifest missing"
    expected_sha = sha_p.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, f"SHA mismatch: {actual_sha} != {expected_sha}"
    size_mb = ckpt_p.stat().st_size / (1024 * 1024)
    assert size_mb < 9.0, f"Checkpoint exceeds 9.0 MB browser budget: {size_mb:.2f} MB"
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert ckpt["model_name"] == "CGF-Net v12-Apex"
    assert ckpt["cv_metrics"]["flips"] == 0


def test_all_stage3_results_have_zero_flips():
    for fn in ("fwd1_results.json", "fwd2_results.json", "lomo_freeze_results.json"):
        p = OUT_DIR / fn
        assert p.exists(), f"Missing {fn}"
        data = json.loads(p.read_text(encoding="utf-8"))
        if "steps" in data:
            for st in data["steps"]:
                assert int(st["metrics"]["flips"]) == 0, f"Nonzero flips in {fn} step {st.get('step')}"
        if "flips" in data:
            assert int(data["flips"]) == 0, f"Nonzero flips in {fn}"
        if "lomoAblation" in data:
            for row in data["lomoAblation"]:
                assert int(row["flips"]) == 0, f"Nonzero flips in LOMO {row['dropped']}"


def test_live_summary_and_master_log_present():
    s3_md = OUT_DIR / "STAGE3_LIVE_SUMMARY.md"
    master_md = ROOT / "artifacts" / "MASTER_PROGRESS_LOG.md"
    assert s3_md.exists() and len(s3_md.read_text(encoding="utf-8")) > 500
    assert master_md.exists() and "Stage III" in master_md.read_text(encoding="utf-8")

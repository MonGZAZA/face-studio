"""Phase 1 — Programmatic Workspace & .md / .json Forensics Audit (READ-ONLY).

Inventories every .md report and key .json summary across research/, artifacts/, docs/,
and scripts/ without modifying any sibling files. Writes phase1_forensics.json.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "artifacts" / "cgf_v12_complete"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


def main():
    md_files = []
    for base in ("research", "artifacts", "docs", "scripts"):
        bp = ROOT / base
        if not bp.exists():
            continue
        for p in sorted(bp.rglob("*.md")):
            md_files.append({
                "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "bytes": int(p.stat().st_size),
                "group": base,
            })

    json_summary_paths = [
        "artifacts/v12_stage1_audit/STAGE1_20_FRONTIERS.json",
        "artifacts/v12_stage2_solvers/STAGE2_SOLVER_MATRIX.json",
        "artifacts/v12_stage3_stack/lomo_freeze_results.json",
        "artifacts/v12_stage4_vault/blind_vault_results.json",
        "artifacts/v12_stage4_vault/ts_parity_report.json",
        "artifacts/agent1_unexplored/track7_blind_vault_and_synthesis.json",
        "artifacts/v11_2_paired_ast_frontier_comparison.json",
        "artifacts/v11_2_ast_mica_metric_comparison.json",
        "artifacts/v11_2_realdenseface_frontier_comparison.json",
        "artifacts/v11_2_ast_uvfacefusion_template_metric_comparison.json",
        "artifacts/v6_campaign/track1_external_sota.json",
    ]
    jsons_found = {}
    for rel in json_summary_paths:
        p = ROOT / rel
        if p.exists():
            d = safe_load_json(p)
            jsons_found[rel] = {
                "exists": True,
                "bytes": int(p.stat().st_size),
                "topKeys": list(d.keys())[:12] if isinstance(d, dict) else ["<list>"],
            }
        else:
            jsons_found[rel] = {"exists": False}

    # Historical verified snapshot table (sourced strictly from existing .md / .json records)
    history = {
        "B0_RDF11_val": {"wholeMm": 10.937, "noseMm": 4.701, "scan5023Mm": 11.531, "refRatio": 14.95},
        "CGF_v9_RDF232": {"wholeMm": 5.314, "noseMm": 2.201, "scan5023Mm": 4.258},
        "CGF_v10_External": {"panShotRef": 13.474, "multifaceRef": 9.869, "d3Iwd": 6.612},
        "CGF_v11_Reference": {"astWholeMm": 3.351, "d3Iwd": 6.743, "k1CorruptMm": 6.425, "compositeRef": 5.9801},
        "CGF_v11_2_VaultMatched": {"rdf232WholeMm": 5.490, "rdf11WholeMm": 5.681, "astWholeMm": 3.390, "d3Iwd": 6.830, "multifaceRef": 9.961, "panShotRef": 14.605, "composite5": 8.0552},
        "CGF_v12_Apex_VaultMatched": {"rdf232WholeMm": 5.475, "rdf11WholeMm": 5.565, "rdf11NoseMm": 2.141, "astWholeMm": 3.425, "d3Iwd": 6.819, "multifaceRef": 10.874, "panShotRef": 14.374, "composite5Mesh": 8.1934, "composite5Geo": 8.5621},
    }

    # Check external pretrained checkpoint availability on local disk / Drive
    drive_data = Path(r"G:\My Drive\face-studio-colab\data")
    ext_weights = {
        "MICA": any((ROOT / "research" / "external" / "MICA").rglob("*.tar")) or any((ROOT / "research" / "external" / "MICA").rglob("*.pth")),
        "VGGT": (drive_data / "vggt_1b.pt").exists() if drive_data.exists() else False,
        "MASt3R": (drive_data / "mast3r.pth").exists() if drive_data.exists() else False,
        "SMIRK_3DDFAv3": (drive_data / "smirk.pt").exists() if drive_data.exists() else False,
    }

    # Count .md files by directory
    counts_by_dir = {}
    for row in md_files:
        counts_by_dir[row["group"]] = counts_by_dir.get(row["group"], 0) + 1

    payload = {
        "generatedUtc": datetime.now(timezone.utc).isoformat(),
        "totalMdFiles": len(md_files),
        "mdCountsByDir": counts_by_dir,
        "keyJsonSummaries": jsons_found,
        "historicalSnapshots": history,
        "externalPretrainedStagedLocally": ext_weights,
        "mdInventorySample": md_files[:60],
    }
    out_p = OUT_DIR / "phase1_forensics.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Phase 1 forensics complete: {len(md_files)} .md files indexed -> {out_p}")
    print("Dir counts:", counts_by_dir)
    print("External weights staged locally:", ext_weights)
    print("Key JSONs present:", {k: v["exists"] for k, v in jsons_found.items()})


if __name__ == "__main__":
    main()

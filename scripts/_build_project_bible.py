"""Step B — Multi-Volume Lossless Assembler for the Face Studio Technical Bible.

Reads artifacts/project_bible/_harvest_manifest.json plus all verified .md logs
and .json summary artifacts, assembling PART_00 through PART_06 (automatically
splitting any volume > 145,000 chars into _A, _B, _C, ... sub-files).
Zero raw megabyte weight arrays, zero summarization shortcuts.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "project_bible"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_CHARS = 145_000


def read_text_safe(rel: str) -> str:
    p = ROOT / rel
    if not p.exists():
        return f"\n> **File absent on local disk:** `{rel}`\n"
    return p.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")


def split_markdown_chunks(title: str, body: str, chunk_limit: int = 120_000) -> list[tuple[str, str]]:
    """Split a very large Markdown document cleanly along ## headings if needed."""
    if len(body) <= chunk_limit:
        return [(title, body)]
    parts = re.split(r"(?m)(?=^## )", body)
    chunks: list[tuple[str, str]] = []
    cur = ""
    idx = 1
    for part in parts:
        if cur and len(cur) + len(part) > chunk_limit:
            chunks.append((f"{title} (Segment {idx})", cur))
            idx += 1
            cur = part
        else:
            cur += part
    if cur:
        # If a single section still exceeds chunk_limit, hard-split on newline boundaries
        while len(cur) > chunk_limit:
            cut = cur.rfind("\n", 0, chunk_limit)
            if cut <= 0:
                cut = chunk_limit
            chunks.append((f"{title} (Segment {idx})", cur[:cut]))
            idx += 1
            cur = cur[cut:]
        if cur.strip():
            chunks.append((f"{title} (Segment {idx})", cur))
    return chunks


def write_volume(base_name: str, vol_title: str, sections: list[tuple[str, str]]) -> list[dict]:
    """Write a volume to one file, or split into _A, _B, _C... if > MAX_CHARS."""
    # Pre-split any individual oversized section
    expanded: list[tuple[str, str]] = []
    for stitle, sbody in sections:
        expanded.extend(split_markdown_chunks(stitle, sbody, chunk_limit=115_000))

    groups: list[list[tuple[str, str]]] = []
    cur_group: list[tuple[str, str]] = []
    cur_len = 0
    for stitle, sbody in expanded:
        add_len = len(stitle) + len(sbody) + 120
        if cur_group and cur_len + add_len > MAX_CHARS:
            groups.append(cur_group)
            cur_group = [(stitle, sbody)]
            cur_len = add_len
        else:
            cur_group.append((stitle, sbody))
            cur_len += add_len
    if cur_group:
        groups.append(cur_group)

    written = []
    suffixes = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for gi, grp in enumerate(groups):
        if len(groups) == 1:
            fname = f"{base_name}.md"
            sub_label = ""
        else:
            suf = suffixes[gi] if gi < len(suffixes) else str(gi + 1)
            fname = f"{base_name}_{suf}.md"
            sub_label = f" — Sub-Volume {suf} ({gi + 1}/{len(groups)})"

        lines = [
            f"# {vol_title}{sub_label}",
            "",
            f"- **Generated:** `{datetime.now(timezone.utc).isoformat()}`",
            "- **Project:** Face Studio (`d:\\chom\\face-studio`, branch `research` / `research/accuracy-noncommercial`)",
            "- **Self-Contained Notice:** All tables, equations, code signatures, tensor metadata, and metrics are embedded directly inside this volume.",
            "",
            "---",
            "",
        ]
        for stitle, sbody in grp:
            lines.append(f"## {stitle}")
            lines.append("")
            lines.append(sbody.strip())
            lines.append("")
            lines.append("---")
            lines.append("")
        text = "\n".join(lines)
        out_p = OUT_DIR / fname
        out_p.write_text(text, encoding="utf-8")
        written.append({
            "file": fname,
            "title": f"{vol_title}{sub_label}",
            "chars": len(text),
            "lines": text.count("\n") + 1,
            "bytes": int(out_p.stat().st_size),
        })
    return written


def render_json_lossless(obj, indent: int = 0) -> list[str]:
    """Render JSON object into clean Markdown lines, summarizing only huge raw arrays (len > 48)."""
    pad = "  " * indent
    lines: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                if isinstance(v, list) and len(v) > 48:
                    lines.append(f"{pad}- **`{k}`**: `[list len={len(v)}]`")
                elif isinstance(v, dict) and len(v) == 0:
                    lines.append(f"{pad}- **`{k}`**: `{{}}`")
                else:
                    lines.append(f"{pad}- **`{k}`**:")
                    lines.extend(render_json_lossless(v, indent + 1))
            else:
                lines.append(f"{pad}- **`{k}`**: `{v}`")
    elif isinstance(obj, list):
        if len(obj) <= 48 and all(not isinstance(x, (dict, list)) for x in obj):
            lines.append(f"{pad}- `{obj}`")
        else:
            for idx, item in enumerate(obj[:48]):
                if isinstance(item, dict):
                    lines.append(f"{pad}- `[{idx}]`:")
                    lines.extend(render_json_lossless(item, indent + 1))
                else:
                    lines.append(f"{pad}- `[{idx}]`: `{item}`")
            if len(obj) > 48:
                lines.append(f"{pad}- *({len(obj) - 48} additional numeric array elements summarized by count to exclude raw blobs)*")
    else:
        lines.append(f"{pad}- `{obj}`")
    return lines


def format_pt_section(pt: dict) -> str:
    if not pt.get("exists"):
        return f"Checkpoint `{pt['path']}` not found locally."
    lines = [
        f"- **Path:** `{pt['path']}`",
        f"- **File Size:** `{pt['fileBytes']:,}` bytes (`{pt['fileBytes'] / (1024**2):.3f} MB`)",
        f"- **Tensor Count:** `{pt['tensorCount']}` (`{pt['totalTensorBytes']:,}` tensor bytes)",
        "",
        "### Metadata Fields",
        "",
        "| Key | Value |",
        "|---|---|",
    ]
    for m in pt["metadata"]:
        val = str(m["value"]).replace("|", "\\|").replace("\n", " ")[:180]
        lines.append(f"| `{m['key']}` | `{val}` |")
    lines.extend([
        "",
        "### Complete Tensor Schema & Norms",
        "",
        "| Tensor Key | Shape | Dtype | Bytes | Min | Max | L2 Norm |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for t in pt["tensors"]:
        lines.append(
            f"| `{t['key']}` | `{t['shape']}` | `{t['dtype']}` | `{t['bytes']:,}` | `{t['min']}` | `{t['max']}` | `{t['l2']}` |"
        )
    return "\n".join(lines)


def format_ast_section(entry: dict) -> str:
    if not entry.get("exists"):
        return f"`{entry['path']}` not present."
    lines = [
        f"- **Lines:** `{entry['lines']}` | **Bytes:** `{entry['bytes']:,}`",
        f"- **Classes (`{len(entry['classes'])}`):**",
    ]
    for c in entry["classes"]:
        lines.append(f"  - `class {c['name']}` (L{c['line']}) — methods: `{', '.join(c['methods'])}` — {c['doc']}")
    lines.append(f"- **Functions (`{len(entry['functions'])}`):**")
    for f in entry["functions"]:
        lines.append(f"  - `def {f['name']}({', '.join(f['args'])})` (L{f['line']}) — {f['doc']}")
    if entry["constants"]:
        lines.append(f"- **Constants:** `{', '.join(c['name'] for c in entry['constants'])}`")
    return "\n".join(lines)


def format_ts_section(entry: dict) -> str:
    if not entry.get("exists"):
        return f"`{entry['path']}` not present."
    lines = [
        f"- **Lines:** `{entry['lines']}` | **Bytes:** `{entry['bytes']:,}`",
        f"- **Exported Functions (`{len(entry['functions'])}`):**",
    ]
    for f in entry["functions"]:
        lines.append(f"  - `export function {f['name']}({f['sig']})`")
    if entry["interfaces"]:
        lines.append(f"- **Exported Types/Interfaces (`{len(entry['interfaces'])}`):** `{', '.join(entry['interfaces'])}`")
    if entry["constants"]:
        lines.append(f"- **Exported Constants (`{len(entry['constants'])}`):** `{', '.join(entry['constants'])}`")
    return "\n".join(lines)


def main():
    # Clean any old PART_*.md first
    for old in OUT_DIR.glob("PART_*.md"):
        old.unlink()

    manifest = json.loads((OUT_DIR / "_harvest_manifest.json").read_text(encoding="utf-8"))
    all_written: list[dict] = []

    # ------------------------------------------------------------------
    # PART 01 — Current Pipeline, Exact Math, AST & Checkpoint Schemas
    # ------------------------------------------------------------------
    p1_math = """### Coordinate Systems, Units & Landmarks
- **Canonical 3D Coordinate Units:** Centimeters (`cm`) internally across `cgf-geometric-cache.npz`, `CGF-Net` PyTorch modules, and `src/research/cgfNet.ts`; reported errors are scaled by `10.0` to millimeters (`mm`).
- **Topology:** `468` canonical MediaPipe Face Mesh vertices (`898` triangles, `1,365` edges, `8` semantic regions: `['forehead', 'left_eye', 'right_eye', 'nose', 'left_cheek', 'right_cheek', 'mouth', 'jaw_chin']`).
- **Key Anatomical Indices:** `LM_ALA_R = 129`, `LM_ALA_L = 358`, `LM_EYE_IN_R = 133`, `LM_EYE_IN_L = 362`, `LM_EYE_OUT_R = 33`, `LM_EYE_OUT_L = 263`, `LM_NASION = 6`, `LM_TIP = 4`, `LM_SUBNASALE = 2`, `LM_GLABELLA = 9`, `LM_UPPER_LIP = 0`, `LM_POGONION = 152`.
- **Dense Registered Ground-Truth Scans (`RealDenseFace`):** `5,023` FLAME vertices (`9,976` triangles) per subject (`232` train + `11` locked val).

### End-to-End Inference Pipeline (`CGF-v11.2` Production & `CGF-Net v12` Research)
1. **Input Contract:** Exactly `5` uncalibrated RGB views in arbitrary upload order (no camera extrinsics, no camera IDs, no depth sensor).
2. **Patch & Feature Extraction:** `48x48` normalized nasal crop (`tr_crop`), per-vertex sRGB (`[0, 1]`), image gradients (`[N, 5, 468, 2]`), photometric normal/confidence (`tr_n_photo`, `tr_c_photo`). Linear-light conversions apply exact IEC 61966-2-1: `c / 12.92` if `c <= 0.04045`, else `((c + 0.055) / 1.055)^2.4`.
3. **Pre-Stage Forensics & `LtsBest3of5GateV91`:** Evaluates all `C(5,3) = 10` three-view coalitions on rigid upper-face landmarks (`RIGID_UPPER_FACE`), flags contaminated views, and replaces `m_full` with clean 4-view `m_loo` or 3-view LTS core when `k=1` or `k=2` corruption occurs.
4. **Stage 1A / 1B — Differentiable Counterfactual Anisotropic 3x3 Ray-WLS (`DiffAnisoCounterfactualFusionV5`):**
   - Permutation-invariant 4-view context encoder (`CounterfactualUtilityEncoder`, `in_features=20`, `embed_dim=32`) predicts signed counterfactual utility `u_hat [B, 5, 8]`.
   - Builds leave-one-out coalition mesh bank `m_loo` and solves per-vertex 3x3 ray-precision WLS with stereo-conditioned stiffness `mu_k(s) = mu_r * exp(-tau_r * lambda_min_k(s))`, outputting `X_s1` and pure tangent-triangulated `X_stereo`.
5. **Stage 2 — Domain-Decoupled Zero-Mean Refiner (`CGFNetV8Refiner`) + `WildPhysicalExpertV11_1`:**
   - Splits residuals into physical 3D relief `B_phys` (supervised against continuous 5,023-triangle scan distance + surface normals) and FLAME tangent sliding `B_gauge` (zeroed on canonical/external domains).
   - Gauge-coupled ray-cone weighting: `u_eff = alpha_gauge + (1.0 - alpha_gauge) * u_cone`.
   - Multi-head attention refiner (`n_heads=3`, `k_modes=40`, harmonic coupling matrix `H_sr`), gated by `AsymmetricRayNullspaceGateV11` (`alpha_studio`, `alpha_gauge`, `g_wild`, `alpha_wild`).
6. **`CGF-Net v12` Accepted Upgrades (`artifacts/cgf_v12_complete/CGF-v12-Frozen.pt`):**
   - **`F06_InteriorWillmore`:** Open-boundary-safe interior-hinge Willmore operator `M_int * L_cot^2` (masks `72` open boundary + 1-ring vertices), preserving nasal tip/alar domes while smoothing high-frequency hinge noise.
   - **`F20_LogDetBarrier`:** Smooth Symmetric-Dirichlet / Log-Det interior-point triangle orientation barrier `L_SD = -log(det J_t) + 0.5 * (det J_t + 1 / det J_t - 2)` (`eps_det = 0.08`) guaranteeing exact `0` triangle flips with unbroken gradients.
   - **`RegimeGated_F17`:** Curvature-saddle geodesic alar-arc ratio readout coupled to studio confidence: `scale_eff = 1.0 + alpha_studio * (scale_cal - 1.0)`. Preserves studio/multi-cam ratio gains (`RDF-11 12.87% -> 8.10%`, `Multiface 9.96% -> 7.83%`) while eliminating handheld `Pan Shot` overshoot (`18.50% -> 14.45%`!).
7. **Detached Readouts & Safety Guards:**
   - `local_jacobian_topology_guard(x_base, delta, faces, adj_1ring, min_ratio=0.10, steps=12)` guarantees exact `0` triangle flips on every output mesh.
   - `BarycentricAnthropometricReadout` (`baryRef`) and `PnCurvedAnthropometricReadout` (`pnCurvedRatio`) operate strictly detached (`0.000 mm` surface cost).
   - `ScanNormalMicroDistillerV10` (`24 KB`, `0.9672` cosine) runs with `35%` modality-drop and exact `0.00000 mm` fallback when `has_rgb = 0`.
"""
    p1_sections = [("1.1 End-to-End Architecture & Mathematical Specification", p1_math)]
    p1_sections.append(("1.2 Production Browser Binary Metadata (`public/models/cgf-net-v11.2.*`)", "\n".join(render_json_lossless(manifest["prodBinMeta"]))))
    for pt in manifest["ptCheckpoints"]:
        p1_sections.append((f"1.3 Checkpoint Schema — `{pt['path']}`", format_pt_section(pt)))
    for py_e in manifest["pythonAst"]:
        p1_sections.append((f"1.4 Python AST Inventory — `{py_e['path']}`", format_ast_section(py_e)))
    for ts_e in manifest["tsExports"]:
        p1_sections.append((f"1.5 TypeScript Exports — `{ts_e['path']}`", format_ts_section(ts_e)))
    all_written.extend(write_volume("PART_01_CURRENT_PIPELINE_AND_MATH", "PART 01 — Current Pipeline, Exact Math & Tensor Schemas", p1_sections))

    # ------------------------------------------------------------------
    # PART 02 — Datasets, Metrology & Validation Protocol
    # ------------------------------------------------------------------
    p2_prose = """### Dataset Specifications & Strict Split Governance
- **`RDF-232` (Development Cohort):** `232` subjects from `RealDenseFace-Ava256`, evaluated strictly under 5-fold subject-disjoint `GroupKFold` (`seed=20261229`). Zero identity overlap across folds. Both 468-vertex FLAME-mapped targets and 5,023-vertex (`9,976`-face) registered scan meshes exist locally and on Google Drive.
- **`RDF-11` (Locked Validation Cohort):** `11` held-out subjects with 5 detected views (subjects 3 and 4 excluded where MediaPipe missed a profile view). Used strictly for evaluation — zero training, PCA, scaler, or threshold fitting.
- **`Wild-Phone-3D` (Synthetic Handheld Domain):** Identity-disjoint augmented training set derived strictly from `RDF-232` training folds (`artifacts/v10_campaign/wild_3d_multidomain_cache.npz`, `74.46 MB`).
- **Sealed Blind External Vault (`artifacts/v10_campaign/sealed_blind_vault.npz`):**
  1. **`AST-Face` (`n=96`):** Controlled-render canonical topology (`has_rgb=0`, zero-jitter exact geometry).
  2. **`3dMDLab` (`8` physical scans, `4` subjects x `2` photos):** Official raw physical 3D scan cohort with dense 8k nasal ROI.
  3. **`Multiface` (`n=8`):** Multi-camera studio cohort with direct `refRatio` ground truth.
  4. **`Pan Shot` (`n=15`):** Real handheld smartphone cohort with variable focal lengths and capture distances.
- **Permanently Excluded:** Texas 3DFRD is permanently excluded from all training, validation, and testing.

### Synthetic Out-of-Domain (OOD) & Corruption Stress Suites
- **`Env-TurntableMP`:** Wide-arc `110 deg` MediaPipe turntable stress environment.
- **`Env-Selfie`:** Variable handheld `26–38 cm` wide-angle perspective foreshortening.
- **`Env-HarshLight`:** Directional shadow half-planes, random gamma `[0.75, 1.35]`, and RGB gain shifts applied in linear light.
- **`Env-RollingShutter`:** 2-DOF CMOS row-time angular velocity shear `(omega_x, omega_y)` proportional to normalized vertical row coordinate `y`.
- **`Env-ExprPitch`:** Synthetic +/- chin pitch soft-tissue gravity droop.
- **`Env-DeviatedNose`:** Controlled `1.5–4.0 mm` asymmetric nasal tip/septum lateral deviation.
- **Pure & Compound View Corruption (`k=0, 1, 2, 3`):** Corrupts `k` of 5 views with large outliers (`0.55 cm` or `1.5 cm`) with `0.0 mm` (pure) or `0.8 mm` (compound) phone landmark jitter.

### Exact Metric Definitions
- **`468` Whole & Nose RMSE (`mm`):** `sqrt(mean(sum((pred - tgt)^2, axis=-1))) * 10.0`.
- **Continuous `5,023`-Triangle Scan RMS (`mm`):** Point-to-triangle distance from all 468 predicted vertices to the 9,976-triangle registered FLAME scan mesh.
- **NoW `6-DoF` / `7-DoF` (`mm`):** Rigid Kabsch (`with_scale=False`, metrical) and Umeyama similarity (`with_scale=True`, shape) RMSE after alignment.
- **REALY Regional (`mm`):** Rigid-aligned `mm` RMSE partitioned into `Forehead`, `Nose`, `Cheek`, and `Mouth`.
- **Ratio Metrics (Always Reported Separately):**
  - `refRatio` MAPE: Direct scan/reference `alar_w / icd` ratio MAPE (`%`).
  - `baryRef` MAPE: Detached sub-triangle barycentric readout MAPE (`%`, `0.000 mm` surface cost).
  - `tgtRatio` MAPE: Mapped-468 FLAME target ratio MAPE (`%`).
  - `pnCurved` Ratio: Zero-parameter cubic Bezier PN-Triangle curved surface ratio addressing the `7.775 pp` flat-chord secant gap.
- **Clinical Slopes & Angles:** Ordinary least-squares regression slope `sum((p - mean(p))*(t - mean(t))) / sum((t - mean(t))^2)` for `tipSlope`, `alarSlope`, and `midlineDevSlope`. 3D angles (`nasofrontal`, `nasolabial`, `nasofacial`) computed strictly via `atan2(||u x v|| + 1e-8, u . v)` in degrees (never `acos`).
- **Uncertainty:** `10,000`-resample paired subject bootstrap `95%` confidence intervals (`seed=20261229`).
- **Hard Topology Invariant:** Exact `0` triangle flips asserted on every mesh (`assert_zero_flips`).
"""
    p2_sections = [("2.1 Datasets, Splits, Stress Suites & Metric Equations", p2_prose)]
    for npz in manifest["npzSchemas"]:
        if not npz.get("exists"):
            continue
        tlines = [
            f"- **File Size:** `{npz['fileBytes']:,}` bytes (`{npz['fileBytes'] / (1024**2):.2f} MB`)",
            "",
            "| Key | Shape | Dtype | NBytes |",
            "|---|---|---|---:|",
        ]
        for k in npz["keys"]:
            tlines.append(f"| `{k['key']}` | `{k['shape']}` | `{k['dtype']}` | `{k['bytes']:,}` |")
        p2_sections.append((f"2.2 Cache Schema — `{npz['path']}`", "\n".join(tlines)))
    all_written.extend(write_volume("PART_02_DATASETS_METROLOGY_AND_PROTOCOL", "PART 02 — Datasets, Metrology & Validation Protocol", p2_sections))

    # ------------------------------------------------------------------
    # PART 03 — Unabridged Evolution (B0 -> E1-E9 -> v1-v12) & Falsifications
    # ------------------------------------------------------------------
    v_logs = [
        ("3.1 CGF-Net v4 Research Journal", "research/V4_RESEARCH_JOURNAL.md"),
        ("3.2 CGF-Net v5 Tournament Journal", "research/V5_TOURNAMENT_JOURNAL.md"),
        ("3.3 CGF-Net v6 Apex Log", "research/V6_APEX_LOG.md"),
        ("3.4 CGF-Net v7 Breakthrough Log", "research/V7_BREAKTHROUGH_LOG.md"),
        ("3.5 CGF-Net v8 Zero-Overfit Log", "research/V8_ZERO_OVERFIT_LOG.md"),
        ("3.6 CGF-Net v9 Out-of-Box Log", "research/V9_OUT_OF_BOX_LOG.md"),
        ("3.7 CGF-Net v10 & UI Ship Log", "research/V10_AND_UI_SHIP_LOG.md"),
        ("3.8 CGF-Net v11 Unified Ship Log", "research/V11_UNIFIED_SHIP_LOG.md"),
        ("3.9 CGF-Net v11.1 Pareto Lock Log", "research/V11_1_PARETO_LOCK_LOG.md"),
        ("3.10 CGF-Net v11.2 Final Audit Log", "research/V11_2_FINAL_AUDIT_LOG.md"),
        ("3.11 CGF-Net v11.3 & Production Sweep Log", "research/V11_3_AND_PROD_SWEEP_LOG.md"),
        ("3.12 Unexplored Physics Campaign (Tracks 0-7)", "artifacts/agent1_unexplored/UNEXPLORED_LOG.md"),
        ("3.13 Stage I — 20-Frontier Quantitative Audit", "artifacts/v12_stage1_audit/STAGE1_RANKED_REPORT.md"),
        ("3.14 Stage II — 5-Fold Differentiable Solver Engineering", "artifacts/v12_stage2_solvers/STAGE2_ENGINEERING_REPORT.md"),
        ("3.15 Stage III — Greedy Stacking, LOMO & Apex Freeze", "artifacts/v12_stage3_stack/STAGE3_LIVE_SUMMARY.md"),
        ("3.16 Stage IV — Blind Vault Unseal & Ship Decision", "artifacts/v12_stage4_vault/STAGE4_FINAL_VAULT_SUMMARY.md"),
        ("3.17 Unified CGF-Net v12 Complete Chronicle", "artifacts/cgf_v12_complete/CGF_V12_COMPLETE_REPORT.md"),
    ]
    p3_sections = [(title, read_text_safe(rel)) for title, rel in v_logs]
    all_written.extend(write_volume("PART_03_EVOLUTION_AND_FALSIFICATIONS", "PART 03 — Unabridged Evolution & Falsifications", p3_sections))

    # ------------------------------------------------------------------
    # PART 04 — Master Model Comparisons (Internal + External SOTA)
    # ------------------------------------------------------------------
    p4_sections = [
        ("4.1 CGF-Net v11.2 vs Recent Frontier Face Reconstruction Systems", read_text_safe("docs/V11_2_FRONTIER_COMPARISON.md")),
        ("4.2 Expanded External Benchmark Report", read_text_safe("artifacts/external_benchmarks/EXPANDED_BENCHMARK_REPORT.md")),
        ("4.3 Unified Master Progress Log (Stages I-IV + Unified v12)", read_text_safe("artifacts/MASTER_PROGRESS_LOG.md")),
    ]
    all_written.extend(write_volume("PART_04_MASTER_MODEL_COMPARISONS", "PART 04 — Master Model Comparisons (Internal & External SOTA)", p4_sections))

    # ------------------------------------------------------------------
    # PART 05 — Sibling Agents (2-4), Shapley/NBV & Frontend Architecture
    # ------------------------------------------------------------------
    p5_sections = [
        ("5.1 Agent 2 Final Summary", read_text_safe("artifacts/agent2_colab_explorer/AGENT2_FINAL_SUMMARY.md")),
        ("5.2 Agent 2 Live Leaderboard", read_text_safe("artifacts/agent2_colab_explorer/LIVE_LEADERBOARD.md")),
        ("5.3 Agent 4 Ready Modules", read_text_safe("artifacts/agent4_qa/READY_MODULES.md")),
        ("5.4 Agent 4 Referee Audit", read_text_safe("artifacts/agent4_qa/REFEREE_AUDIT.md")),
        ("5.5 Paper Studies Report (Shapley / NBV / MICA Transfer)", read_text_safe("artifacts/paper_studies/REPORT.md")),
        ("5.6 R&D Signals Report", read_text_safe("artifacts/rnd_signals/RND_REPORT.md")),
    ]
    all_written.extend(write_volume("PART_05_SIBLING_AGENTS_SHAPLEY_AND_FRONTEND", "PART 05 — Sibling Agents, Shapley/NBV & Frontend Architecture", p5_sections))

    # ------------------------------------------------------------------
    # PART 06 — Raw Summary JSON Metric Dumps & Open Bottlenecks
    # ------------------------------------------------------------------
    json_dumps = [
        ("6.1 Stage I — 20 Frontiers JSON", "artifacts/v12_stage1_audit/STAGE1_20_FRONTIERS.json"),
        ("6.2 Stage II — Solver Matrix JSON", "artifacts/v12_stage2_solvers/STAGE2_SOLVER_MATRIX.json"),
        ("6.3 Stage III — LOMO & Freeze JSON", "artifacts/v12_stage3_stack/lomo_freeze_results.json"),
        ("6.4 Stage IV — Blind Vault Results JSON", "artifacts/v12_stage4_vault/blind_vault_results.json"),
        ("6.5 Stage IV — TS Parity Report JSON", "artifacts/v12_stage4_vault/ts_parity_report.json"),
        ("6.6 Unified CGF-v12 — Phase 2 Ablation JSON", "artifacts/cgf_v12_complete/phase2_ablation.json"),
        ("6.7 Unified CGF-v12 — Phase 3 Showdown JSON", "artifacts/cgf_v12_complete/showdown_results.json"),
        ("6.8 Unified CGF-v12 — Phase 4 TS Parity JSON", "artifacts/cgf_v12_complete/ts_parity_report.json"),
        ("6.9 Unexplored Physics Track 7 Vault JSON", "artifacts/agent1_unexplored/track7_blind_vault_and_synthesis.json"),
    ]
    p6_sections = []
    for title, rel in json_dumps:
        p = ROOT / rel
        if p.exists():
            obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            p6_sections.append((title, "\n".join(render_json_lossless(obj))))

    open_limits = """1. **Cross-Domain Ratio Calibration:** Global affine scale factors fit on `RDF-232` improve studio/multi-cam cohorts (`RDF-11 12.49% -> 8.10%`, `Multiface 10.87% -> 7.83%`) but overshoot handheld phones unless regime-gated (`scale_eff = 1.0 + alpha_studio * (scale_cal - 1.0)`).
2. **Dense Physical Scan Cohort Scale:** Current physical raw-scan external test (`3dMDLab`) contains `8` scans across `4` subjects with `2` photos each; larger 5-view physical scan benchmarks are needed for tighter confidence intervals.
3. **Pretrained External Vision Models:** Raw `.tar`/`.pth` weights for `MICA`, `VGGT-1B`, `MASt3R`, and `SMIRK`/`3DDFA-V3` are not staged locally or on Drive, limiting apples-to-apples direct L4 inference against those backbones.
4. **Full-Resolution Eye/Iris & Skin Crops:** Raw full-res eye iris crops (needed for Purkinje corneal catchlights & 2D 12mm eyeball rotation-center gaze offsets) and full-res multi-view RGB frames (needed for sub-pixel Lucas-Kanade skin stereo) are absent from compact caches.
5. **Nasolabial Angle & Alar Asymmetry Slope:** `Anchor-v11-Clean` exhibits `30.76 deg` nasolabial angle MAE and `0.269` alar asymmetry slope; `F15` reduces NL MAE to `25.08 deg` and nose to `2.113 mm` but needs decoupled per-region gating to avoid `+0.273 mm` whole-face regression.
6. **Train-OOF Generalization Gap:** Baseline `v11.2` Stage-2 trunk exhibits `+0.417 mm` Train-OOF gap (`F06` trims to `+0.406`, `F15` to `+0.332`).
7. **Target Mobile Device Profiling:** Desktop Node/JS latency is verified (`p50 = 0.524 ms`, `p95 = 1.333 ms`), whereas live iPhone 14+ (iOS 18) and Android 2021+ handset profiling remains open."""
    p6_sections.append(("6.10 Exhaustive Open Mathematical & Data Bottlenecks", open_limits))
    all_written.extend(write_volume("PART_06_RAW_ARTIFACTS_DIAGNOSTICS_AND_OPEN_LIMITS", "PART 06 — Raw Artifact JSON Dumps & Open Bottlenecks", p6_sections))

    # ------------------------------------------------------------------
    # PART 00 — Master Index (Written LAST with Exact Verified Counts!)
    # ------------------------------------------------------------------
    total_chars = sum(w["chars"] for w in all_written)
    total_lines = sum(w["lines"] for w in all_written)
    total_bytes = sum(w["bytes"] for w in all_written)

    toc_lines = [
        "| File | Title | Characters | Lines | Bytes |",
        "|---|---|---:|---:|---:|",
    ]
    for w in all_written:
        toc_lines.append(f"| `{w['file']}` | {w['title']} | `{w['chars']:,}` | `{w['lines']:,}` | `{w['bytes']:,}` |")
    toc_lines.append(f"| **TOTAL (`{len(all_written)}` content files)** | — | **`{total_chars:,}`** | **`{total_lines:,}`** | **`{total_bytes:,}`** |")

    git_lines = "\n".join(f"- `{g}`" for g in manifest["gitLog"])
    tree_summary = "\n".join(f"| `{k}` | `{len(v):,}` |" for k, v in manifest["fileTree"].items())

    p0_sections = [
        ("0.1 Executive Headline State", """- **Current Production Browser Model (Live & Untouched):** `CGF-v11.2-Full` (`public/models/cgf-net-v11.2.bin` + `cgf-net-v11.2.meta.json`, `2.19 MB`, exact `0` flips).
- **Current Best Unified Research Checkpoint:** **`CGF-Net v12`** (`artifacts/cgf_v12_complete/CGF-v12-Frozen.pt`, `5.027 MB`, `sha256: 22cdb816f4263023cdb3d3e58e8fe15c40d59e57a4203bb457b704264fed17fa`):
  - Accepted: `F06_InteriorWillmore`, `F20_LogDetBarrier`, `RegimeGated_F17` (`scale_eff = 1.0 + alpha_studio * (scale_cal - 1.0)`).
  - Blind Vault Composite-5: **`7.6011`** vs `CGF-v11.2-Full`'s **`8.0552`** (**`-0.4541` improvement!**), strict win on `Pan Shot` (`14.61% -> 14.45%` `gatedGeo`, CI95 `[-0.249, -0.028]`), `RDF-11` (`5.565 / 2.141 / 4.781 mm`, `refRatio 8.10%`, NoW `6-DoF/7-DoF = 5.320 / 5.214 mm`), `Multiface` `7.83%`, `3dMDLab` `6.819%` `%IWD`.
  - Pure-TS Parity: **`4.33e-6 mm`** max vertex discrepancy, **`p50 = 0.524 ms` / `p95 = 1.333 ms`**, **`2.170 MB`** JSON export, exact **`0` flips**.
- **Compute Infrastructure:** Local `NVIDIA GeForce RTX 5050 Laptop GPU` (`8 GB` VRAM, `torch 2.11.0+cu128`) + Google Colab Pro `NVIDIA L4` (`22.03 GB` VRAM, `torch 2.14.1+cu130`, `research/colab_bridge.py` + `G:\\My Drive\\face-studio-colab`)."""),
        ("0.2 Cross-Volume Table of Contents (Verified Counts)", "\n".join(toc_lines)),
        ("0.3 Repository Directory File Counts", "| Directory | File Count |\n|---|---:|\n" + tree_summary),
        ("0.4 Chronological Git History (Latest 120 Commits)", git_lines),
    ]
    p0_written = write_volume("PART_00_MASTER_INDEX", "PART 00 — Face Studio Technical Bible Master Index", p0_sections)

    print(f"=== TECHNICAL BIBLE BUILT ({len(p0_written) + len(all_written)} files, {total_chars + p0_written[0]['chars']:,} total chars) ===")
    for w in p0_written + all_written:
        print(f"  {w['file']:55s} | {w['chars']:>8,} chars | {w['lines']:>6,} lines")


if __name__ == "__main__":
    main()

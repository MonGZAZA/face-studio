# PART 00 — Face Studio Technical Bible Master Index

- **Generated:** `2026-12-29T15:39:21.815364+00:00`
- **Project:** Face Studio (`d:\chom\face-studio`, branch `research` / `research/accuracy-noncommercial`)
- **Self-Contained Notice:** All tables, equations, code signatures, tensor metadata, and metrics are embedded directly inside this volume.

---

## 0.1 Executive Headline State

- **Current Production Browser Model (Live & Untouched):** `CGF-v11.2-Full` (`public/models/cgf-net-v11.2.bin` + `cgf-net-v11.2.meta.json`, `2.19 MB`, exact `0` flips).
- **Current Best Unified Research Checkpoint:** **`CGF-Net v12`** (`artifacts/cgf_v12_complete/CGF-v12-Frozen.pt`, `5.027 MB`, `sha256: 22cdb816f4263023cdb3d3e58e8fe15c40d59e57a4203bb457b704264fed17fa`):
  - Accepted: `F06_InteriorWillmore`, `F20_LogDetBarrier`, `RegimeGated_F17` (`scale_eff = 1.0 + alpha_studio * (scale_cal - 1.0)`).
  - Blind Vault Composite-5: **`7.6011`** vs `CGF-v11.2-Full`'s **`8.0552`** (**`-0.4541` improvement!**), strict win on `Pan Shot` (`14.61% -> 14.45%` `gatedGeo`, CI95 `[-0.249, -0.028]`), `RDF-11` (`5.565 / 2.141 / 4.781 mm`, `refRatio 8.10%`, NoW `6-DoF/7-DoF = 5.320 / 5.214 mm`), `Multiface` `7.83%`, `3dMDLab` `6.819%` `%IWD`.
  - Pure-TS Parity: **`4.33e-6 mm`** max vertex discrepancy, **`p50 = 0.524 ms` / `p95 = 1.333 ms`**, **`2.170 MB`** JSON export, exact **`0` flips**.
- **Compute Infrastructure:** Local `NVIDIA GeForce RTX 5050 Laptop GPU` (`8 GB` VRAM, `torch 2.11.0+cu128`) + Google Colab Pro `NVIDIA L4` (`22.03 GB` VRAM, `torch 2.14.1+cu130`, `research/colab_bridge.py` + `G:\My Drive\face-studio-colab`).

---

## 0.2 Cross-Volume Table of Contents (Verified Counts)

| File | Title | Characters | Lines | Bytes |
|---|---|---:|---:|---:|
| `PART_01_CURRENT_PIPELINE_AND_MATH.md` | PART 01 — Current Pipeline, Exact Math & Tensor Schemas | `69,190` | `869` | `70,453` |
| `PART_02_DATASETS_METROLOGY_AND_PROTOCOL.md` | PART 02 — Datasets, Metrology & Validation Protocol | `12,458` | `234` | `12,711` |
| `PART_03_EVOLUTION_AND_FALSIFICATIONS.md` | PART 03 — Unabridged Evolution & Falsifications | `127,431` | `1,496` | `129,852` |
| `PART_04_MASTER_MODEL_COMPARISONS_A.md` | PART 04 — Master Model Comparisons (Internal & External SOTA) — Sub-Volume A (1/2) | `109,010` | `2,353` | `111,468` |
| `PART_04_MASTER_MODEL_COMPARISONS_B.md` | PART 04 — Master Model Comparisons (Internal & External SOTA) — Sub-Volume B (2/2) | `60,871` | `440` | `61,818` |
| `PART_05_SIBLING_AGENTS_SHAPLEY_AND_FRONTEND_A.md` | PART 05 — Sibling Agents, Shapley/NBV & Frontend Architecture — Sub-Volume A (1/3) | `118,048` | `773` | `120,256` |
| `PART_05_SIBLING_AGENTS_SHAPLEY_AND_FRONTEND_B.md` | PART 05 — Sibling Agents, Shapley/NBV & Frontend Architecture — Sub-Volume B (2/3) | `100,711` | `659` | `102,390` |
| `PART_05_SIBLING_AGENTS_SHAPLEY_AND_FRONTEND_C.md` | PART 05 — Sibling Agents, Shapley/NBV & Frontend Architecture — Sub-Volume C (3/3) | `111,550` | `836` | `112,415` |
| `PART_06_RAW_ARTIFACTS_DIAGNOSTICS_AND_OPEN_LIMITS.md` | PART 06 — Raw Artifact JSON Dumps & Open Bottlenecks | `53,121` | `1,384` | `54,569` |
| **TOTAL (`9` content files)** | — | **`762,390`** | **`9,044`** | **`775,932`** |

---

## 0.3 Repository Directory File Counts

| Directory | File Count |
|---|---:|
| `research` | `1,528` |
| `src` | `364` |
| `scripts` | `56` |
| `public` | `24` |
| `.agents/skills` | `719` |
| `docs` | `139` |
| `artifacts` | `744` |

---

## 0.4 Chronological Git History (Latest 120 Commits)

- `4f9150b | 2026-12-29 | research(agent1): complete unified CGF-Net v12 forensics, ablation, showdown, TS parity, and chronicle`
- `333b5ce | 2026-12-29 | research(agent1): complete Stage IV blind vault unseal, TS parity, and archive CGF-v12-Apex`
- `db9c313 | 2026-12-29 | research(agent1): complete Stage III stacking, LOMO ablation, and freeze CGF-v12-Apex`
- `6833ace | 2026-12-29 | research(agent1): complete Stage II 5-fold differentiable solver validation on Colab Pro L4`
- `ddd8d42 | 2026-12-29 | research(agent1): complete Stage I 20-frontier quantitative audit on Colab Pro L4`
- `9b03c51 | 2026-12-29 | research(agent1): complete 7-track unexplored physics campaign and blind vault unseal`
- `41e7b78 | 2026-12-28 | feat(capture): restore adjustable oval frame Size & Height controls`
- `46aca0c | 2026-12-28 | feat(ui): restore 100% of Face Studio features inside clean Gallery Portrait shell`
- `0c91228 | 2026-12-28 | feat(ui): clean-room Gallery Portrait rebuild from zero with Face-ID capture & on-model 3D pins`
- `b7c416d | 2026-12-28 | Compare iris correction with matched RDF OOF models`
- `f8467e2 | 2026-12-28 | Recover exact RDF baseline with original iris landmarks`
- `2672856 | 2026-12-28 | Audit original RDF baseline replay`
- `cada3c4 | 2026-12-28 | Record RDF common-base replay mismatch`
- `636d4bb | 2026-12-28 | Recreate and audit guarded v11.2 research folds`
- `bfd6d3e | 2026-12-28 | Record descriptive common-input RDF11 comparison`
- `a4b84b1 | 2026-12-28 | Compare configured v11.2 on shared 3DWF inputs`
- `376f664 | 2026-12-28 | Audit external comparator provenance in Wave 52`
- `fce0e41 | 2026-12-28 | Compare saved CGF baselines on 3DWF`
- `dcd1cc5 | 2026-12-28 | Correct per-marker 3DWF effects in Wave 50`
- `3b0d223 | 2026-12-28 | Correct marker grouping and record Wave 49 audit`
- `e0c5987 | 2026-12-28 | Queue Agent 2 Wave 49 marker signal audit`
- `7445feb | 2026-12-28 | Record Agent 2 Wave 48 marker effect audit`
- `ee72d76 | 2026-12-28 | Document Agent 2 Wave 47 gate calibration failure`
- `796a307 | 2026-12-28 | Record Agent 2 Wave 46 Chamfer gate study`
- `1d75ccb | 2026-12-28 | Record Agent 2 Wave 45 robust support results`
- `034a3b6 | 2026-12-28 | Record Agent 2 Wave 44 support reject study`
- `9dfece0 | 2026-12-28 | Record Agent 2 Wave 43 scale-free gate results`
- `5a67a2a | 2026-12-28 | Record Agent 2 Wave 42 scale ablation`
- `2c21a79 | 2026-12-28 | Document Agent 2 Wave 41 gate domain shift`
- `afc1fbd | 2026-12-28 | Record Agent 2 Wave 40 external gate failure`
- `74b471b | 2026-12-28 | Add Agent 2 Waves 36-39 audit and gate results`
- `ea75f65 | 2026-12-28 | Audit public Figshare face datasets in Wave 35`
- `05bef3e | 2026-12-28 | Audit GitHub face data and CRBP access for Agent 2`
- `52c3afd | 2026-12-28 | Audit public Zenodo face datasets in Wave 32`
- `134bd9b | 2026-12-28 | Document Waves 30-31 dataset access audit`
- `da86c53 | 2026-12-28 | Add Wave 30 public dataset metadata audit`
- `3e5f1c6 | 2026-12-28 | Document Wave 29 fallback calibration sweep`
- `9dfed44 | 2026-12-28 | Add Wave 27-29 temporal selector research`
- `437fcee | 2026-12-28 | Document Wave 26 locked policy diagnostic`
- `17a35f3 | 2026-12-28 | Add Wave 25 nested temporal policy evaluation`
- `8e19df2 | 2026-12-28 | Record Agent 2 Wave 24 temporal sweep result`
- `1e11875 | 2026-12-28 | Record Agent 2 Wave 23 D-optimal audit`
- `cf09156 | 2026-12-28 | Record Agent 2 Wave 22 quality selector result`
- `16a4672 | 2026-12-28 | Record Agent 2 Waves 20-21 selector evaluations`
- `9bf4539 | 2026-12-28 | Record Agent 2 Wave 19 disagreement audit`
- `c5db1e6 | 2026-12-28 | Record Agent 2 Waves 17-18 iris distance studies`
- `2d0edca | 2026-12-28 | Record Agent 2 Wave 16 MAD audit`
- `7fd79d0 | 2026-12-28 | Record Agent 2 Wave 15 distance selection`
- `14a9b1a | 2026-12-28 | Record Agent 2 Wave 14 robustness results`
- `fe554f3 | 2026-12-28 | Record Agent 2 perspective validation waves 8-13`
- `73e2ac7 | 2026-12-28 | Evaluate Wave 5 condition-number selector`
- `b986617 | 2026-12-28 | Expand Wave 5 sweep benchmark to RDF-232`
- `a5d875e | 2026-12-28 | Record Wave 5 synthetic sweep evaluation`
- `84f8fdd | 2026-12-28 | Add Wave 7 conformal uncertainty calibration`
- `4e31a27 | 2026-12-28 | Test Wave 6 DINO and shading Pareto blend`
- `84aded4 | 2026-12-28 | Add nested Wave 3 SH9 shading evaluation`
- `992d184 | 2026-12-28 | Complete Agent 2 SPIGA and DINO student evaluations`
- `eedde4e | 2026-12-28 | Evaluate LTS and 2D-FAN; stage depth teacher extraction`
- `536e2c7 | 2026-12-27 | Evaluate rank-4 denoising with fold-isolated CGF on L4`
- `fc13101 | 2026-12-27 | Evaluate fold-isolated RDF TTA on L4`
- `a3eafac | 2026-12-27 | Add Agent 2 L4 TTA and dataset audit`
- `1e272e0 | 2026-12-27 | Default 3D viewer to Face only and add opt-in Head & Hair View popover`
- `c61f53f | 2026-12-27 | Research: add 3DWF auxiliary L4 benchmark`
- `1b5c359 | 2026-12-27 | Redesign Stage 03 right toolbar & dossier in Architectural Atelier style`
- `bf7616f | 2026-12-27 | feat(ui): total Architectural Atelier rebuild — editorial serif, limestone 3D stage, plaster/wire/points, CAD caliper`
- `511b587 | 2026-12-27 | feat(ui): Calm Clinical Studio daylight UX overhaul, 5-angle checklist, plain-language measurements`
- `bc533d7 | 2026-12-27 | fix(app): enable CGF-Net v11.2 loading inside Web Worker, prefetch weights, label v11.2 in UI`
- `81c04f3 | 2026-12-27 | feat(prod+research): Float16 binary weights (-71.7%), lean cgfNetProd (-80.8% chunk), strict TS-PyTorch parity, SW v2, v11.3 eval`
- `cbc1727 | 2026-12-27 | feat(cgf-v11.2): fix LTS 72% clean drop & TS expert parity, new best composite 5.7543`
- `40a13bc | 2026-12-27 | feat(cgf-v11.1): new best composite 5.8494, AST 3.28mm, MF 10.60%, 0.000mm RGB mesh diff`
- `b3bc41f | 2026-12-27 | Document AST-Face access limits`
- `a589acb | 2026-12-27 | Report true 3D error in ratio ledger`
- `b6756e7 | 2026-12-27 | Add cross-fitted trifocal benchmark`
- `cf5fb23 | 2026-12-27 | Benchmark MICA ray consensus on CAFCA`
- `57f7bd9 | 2026-12-27 | Benchmark frozen models on CAFCA synthetic cohort`
- `023969d | 2026-12-27 | feat(cgf-v11): AST-Face cured (3.35mm), k=1 slashed (-2.25mm), 24KB RGB normal distiller shipped to prod`
- `dc159fb | 2026-12-27 | Stage CAFCA synthetic five-view benchmark`
- `f23a5bb | 2026-12-27 | feat(cgf-v10): Colab Pro v9.1/v10 campaign, normal distiller, blind vault unseal, and live UI integration`
- `f4a6bd7 | 2026-12-26 | Audit Loop subdivision flips in ratio gap study`
- `62c1b89 | 2026-12-26 | Document 3dMDLab synthetic preflight`
- `e984b93 | 2026-12-26 | research: finish repeated v8 dense benchmark audit`
- `a555a7f | 2026-12-26 | feat(research): add CGF-Net v8 & v9 (Best-3-of-5 LTS, Curved PN-Triangles, 5023-scan eval, TS parity 8/8)`
- `df078fd | 2026-12-26 | Publish Face Studio Agent 2 resolution studies and handoff`
- `63e7884 | 2026-12-26 | Research: add CGF-Net v5 9-track tournament, TS port, and paper-ready package`
- `8152aa8 | 2026-12-26 | Research: add CGF-Net v3 and v4 6-phase campaign, TS ports, and monograph`
- `405f727 | 2026-12-26 | Research: add CGF-Net v2 suite, 4-cohort external eval, and TypeScript port`
- `9aad843 | 2026-12-25 | Research: add counterfactual E1-E9 suite and CGF-Net Phases 1-4`
- `192cafa | 2026-12-24 | Docs: name the noncommercial research branch`
- `e594a77 | 2026-12-24 | Research: add reconstruction benchmarks and accuracy audits`
- `a71d13c | 2026-12-05 | Research: detector on a textured real scan (Lee Perry-Smith, CC BY 3.0); nose depth still close to the constant`
- `cad8bb2 | 2026-12-05 | Merge branch 'main' into research/accuracy-noncommercial`
- `9ad2311 | 2026-12-05 | README: link the accuracy summary and the real-device checklist`
- `d643675 | 2026-12-05 | Merge branch 'main' into research/accuracy-noncommercial`
- `da550f1 | 2026-12-05 | Docs: accuracy summary updated (prior weight, wide scan, E-line range, collapsible note)`
- `dd7be57 | 2026-12-05 | Research: wide scans keep the generic prior (five-view test)`
- `4cc370c | 2026-12-05 | Research: Thai prior weight with three turned views is mixed`
- `44141eb | 2026-12-05 | Merge branch 'main' into research/accuracy-noncommercial`
- `538155e | 2026-12-05 | Reconstruction: stronger prior weight for captures without turned views (priorDepth 1)`
- `d3e6acc | 2026-12-05 | Research: stronger prior weight for front-only fusion`
- `4817893 | 2026-12-05 | Merge branch 'main' into research/accuracy-noncommercial`
- `efc1cac | 2026-12-05 | Analysis: reliability note is a collapsible row with a visible one-line summary`
- `f83882d | 2026-12-05 | Research: upper-lip figure does not help the Thai prior`
- `21978c2 | 2026-12-05 | Merge branch 'main' into research/accuracy-noncommercial`
- `bfa5998 | 2026-12-05 | Test: field-of-view timing bound only catches a blow-up (it is 4-5 s after the heavy tests of its file on a busy PC)`
- `3652a18 | 2026-12-05 | Merge main into the research branch`
- `357e1f6 | 2026-12-05 | E-line reference range is the Thai adult range (note 116)`
- `333b4c5 | 2026-12-05 | Merge branch 'main' into research/accuracy-noncommercial`
- `834a0b6 | 2026-12-05 | Docs: one-page accuracy summary`
- `0c263af | 2026-12-05 | Research: multi-style training gives nothing over the mean face on an unseen style`
- `ed03233 | 2026-12-05 | Merge branch 'main' into research/accuracy-noncommercial`
- `3c88d3f | 2026-12-05 | Checklist: items from the accuracy research`
- `616ded1 | 2026-12-05 | Merge main into the research branch`
- `96c3a92 | 2026-12-05 | README: restore the code names lost from the previous edit`
- `51c0531 | 2026-12-05 | README: latest changes and single-photo limitation updated for the prior and the honesty notes`
- `0366d62 | 2026-12-05 | Metrics calibrated to the capture's own starting face (Thai prior for thin captures)`
- `e05e5ee | 2026-12-05 | Reconstruction: typical Thai profile prior for photo uploads and captures without turned views (note 115)`
- `18c15c6 | 2026-12-05 | Research: Thai nose+lip prior with the real detector output halves front-only lip error`
- `8a348b1 | 2026-12-05 | Balance buttons: tooltips say ranges are general and depth is estimated`
- `86ce325 | 2026-12-05 | Research: Depth Anything V2 Small carries no individual nose or chin depth`
- `29f3404 | 2026-12-05 | README: depth accuracy section corrected (real tracker gives no individual nose depth)`

---

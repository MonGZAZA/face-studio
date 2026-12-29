# Mission P1: RDF-11 Cryptographic Split Audit & Dual-Reference Zero-Flip Topology Report

**Date:** 2026-12-29  
**Branch:** `research`  
**Split Verdict:** `PROVEN_DISJOINT_LOCAL_INT_INDEX_ARTIFACT`  
**Topology Verdict:** `all_cohorts_zero_flips_all_refs = True`

---

## 1. Cryptographic 3D Scan Split-Disjointness Proof (`RDF-11` vs. `RDF-232`)

- **Train / Val counts:** `232` / `11` (unique train scan hashes: `232`, unique val scan hashes: `11`)
- **Local integer ID overlap (1-indexed folder artifact in Agent 3 script):** `[1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13]`
- **`sourceSubject` string overlap:** **`0`**
- **5,023-vertex scan SHA-256 overlap:** **`0`**
- **468-vertex target SHA-256 overlap:** **`0`**
- **Minimum scan-to-scan `6-DoF` RMS distance:** **`5.7136 mm`**
- **Minimum scan-to-scan `7-DoF` RMS distance:** **`4.0662 mm`** (duplicate threshold `< 0.5 mm`, disjoint proof `> 2.0 mm`)
- **Cache Patch:** Non-destructively added globally unique string UIDs (`tr_subject_uid`, `va_subject_uid`) into `artifacts/v9_campaign/rdf_5023_scan_cache.npz` and saved sidecar `artifacts/p1_integrity_topology/rdf_split_uids.json`.

### Per-Subject Proof Table (All 11 `RDF-11` Subjects vs. 232 `RDF-232` Training Subjects)

| Val Idx | Local Int ID | `sourceSubject` | Scan SHA-256 (prefix 16) | Nearest Train `sourceSubject` (7-DoF) | Min 6-DoF (mm) | Min 7-DoF (mm) | Min Tgt468 7-DoF (mm) | Dup? |
| :---: | :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 0 | 1 | `20220216--1324--ZSE894` | `30236774c8f91b86...` | `20220811--1704--HAZ933` | 9.3782 | 7.1425 | 5.8588 | False |
| 1 | 2 | `20220310--1128--ZSC414` | `5d97101bdb65c5e5...` | `20230915--0810--EVY126` | 7.4249 | 5.6486 | 5.8543 | False |
| 2 | 5 | `20230320--0810--ZJN985` | `bd7eca6df0ea4ded...` | `20230508--1015--XGD109` | 9.0612 | 7.0748 | 4.9088 | False |
| 3 | 6 | `20230323--1348--ZQK191` | `44e79aa3b156ed44...` | `20230728--1203--FGK870` | 7.1651 | 5.5193 | 4.8936 | False |
| 4 | 7 | `20230324--1118--ZZS850` | `a76a80d5b95abcc2...` | `20230317--1648--ONK818` | 7.3735 | 5.7813 | 4.0382 | False |
| 5 | 8 | `20230421--1716--ZWR419` | `9be43a8c50dcb515...` | `20230501--1015--PHE887` | 7.9664 | 6.0631 | 5.0125 | False |
| 6 | 9 | `20230512--1009--ZEL435` | `b276d9b8524810c7...` | `20230615--1702--DAT749` | 7.1970 | 6.3657 | 4.7384 | False |
| 7 | 10 | `20230607--1652--ZUE409` | `4fbcbcf90832819d...` | `20230810--1355--AJR151` | 6.3594 | 4.0662 | 4.6053 | False |
| 8 | 11 | `20230703--0826--ZWG600` | `90bb4f1a21cc395f...` | `20230920--1404--INQ807` | 6.4035 | 5.6340 | 4.6420 | False |
| 9 | 12 | `20230718--1434--YYA788` | `b5525faccdb9e52e...` | `20230407--1229--UMQ592` | 5.7136 | 5.2898 | 3.6215 | False |
| 10 | 13 | `20230915--1145--ZEM686` | `9b9d7a13f1ab2c26...` | `20230809--1645--ITH925` | 8.4922 | 4.7118 | 4.4071 | False |

---

## 2. Dual/Triple-Reference Zero-Flip Topology Audit (`Template` + `B0` + `Stage-1`)

Implemented `dual_reference_jacobian_guard` + `repair_stage1_topology` + `count_triangle_flips_torch` in `research/cgf_net.py`, and exact parity `dualReferenceJacobianGuard` + `repairStage1Topology` + `countTriangleFlips` in `src/research/cgfNet.ts` (re-exported in `src/research/cgfNetProd.ts`). Eliminated whole-face `alpha = 0` rollback in favor of localized per-vertex untangling toward the aligned canonical template only on conflicting vertices.

| Cohort | N | Stage-1 Src | Before Flips (Tmpl / B0 / S1) | After Flips (Tmpl / B0 / S1) | S1 Repaired Verts | Retention | Disp RMS (mm) | RMSE Delta (mm) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RDF-232 OOF (v11.2 wave55) | 232 | `b0_baseline_from_wave55` | 527 / 0 / 0 | **0 / 0 / 0** | 374 | 0.9333 | 2.1679 | +0.4657 |
| RDF-232 OOF (v12 Anchor, true Stage-1) | 232 | `oof_s1` | 478 / 184 / 0 | **0 / 0 / 0** | 896 | 0.9280 | 1.9313 | +0.3658 |
| RDF-11 (shipped v11.2 replay) | 11 | `b0_from_replay_pairs` | 14 / 10 / 10 | **0 / 0 / 0** | 45 | 0.9775 | 0.4797 | +0.0607 |
| AST-Face (n=96, v11.2) | 96 | `b0_baseline` | 660 / 28 / 28 | **0 / 0 / 0** | 1213 | 0.8975 | 0.4233 | +0.0200 |
| AST-Face (n=96, browser replay) | 96 | `b0_from_replay_pairs` | 36 / 7 / 7 | **0 / 0 / 0** | 48 | 0.9933 | 0.1192 | -0.0034 |
| 3dMDLab (n=8, B0 vault) | 8 | `b0_self` | 0 / 0 / 0 | **0 / 0 / 0** | 0 | 1.0000 | 0.0000 | — |
| Multiface (n=8, B0 vault) | 8 | `b0_self` | 0 / 0 / 0 | **0 / 0 / 0** | 0 | 1.0000 | 0.0000 | — |
| Pan Shot (n=15, B0 vault) | 15 | `b0_self` | 0 / 0 / 0 | **0 / 0 / 0** | 0 | 1.0000 | 0.0000 | — |

> **Honest RMSE note:** On `RDF-232 OOF (v11.2 wave55)` and `RDF-232 OOF (v12 Anchor)`, the raw baseline `B0` / `Stage-1` meshes themselves already contained `193` pre-existing flips vs the canonical `template` across `61/232` subjects (`AST-Face v11.2` raw `B0` contained `641` flips vs `template`). Enforcing exact `0 / 0 / 0` orientation across all three references simultaneously requires moving those vertices locally, producing `+0.466 mm` (`v11.2 wave55`) and `+0.366 mm` (`v12 Anchor`, reduced `-60.9%` from `+0.937 mm` before removing whole-face rollback) when retrofitted onto checkpoints trained without the dual-reference guard. On `AST-Face` browser replay it **improves** RMSE by `-0.0034 mm` (`retention = 0.9933`), and on `RDF-11` it costs only `+0.0607 mm` (`retention = 0.9775`).

> **3DWF note:** No standalone `3DWF` 468-vertex mesh prediction cache was present alongside `sealed_blind_vault.npz`; all 6 available cohorts (`RDF-232 OOF v11.2`, `RDF-232 OOF v12 Anchor`, `RDF-11`, `AST-Face`, `3dMDLab`, `Multiface`, `Pan Shot`) were audited.

---

## 3. Timing & Verification Breakdown

| Phase | Start (UTC) | Duration | Result |
| :--- | :---: | :---: | :--- |
| Step 1: SHA-256 & 6/7-DoF NN audit (`audit_rdf_cryptographic_splits.py`) | `2026-12-29T16:06:38.104867+00:00` | `2.018 s` | `PROVEN_DISJOINT_LOCAL_INT_INDEX_ARTIFACT` |
| Step 2–3: Dual-ref guard audit (`audit_dual_reference_topology.py`) | `2026-12-29T16:10:09.040108+00:00` | `1.759 s` | `all_cohorts_zero_flips_all_refs = True` |
| Step 4: Python unit tests (`py -3.11 research/test_cgf_net.py`) | `2026-12-29T16:10:35Z` | `~4 s` | `ALL CGF-NET UNIT TESTS PASSED` |
| Step 4: TS guard test (`vitest run src/research/cgfNet.test.ts -t dualReferenceJacobianGuard`) | `2026-12-29T16:10:39Z` | `0.31 s` | **1/1 passed** |
| Step 4: Reconstruct tests (`vitest run src/reconstruct/`) | `2026-12-29T16:10:41Z` | `3.57 s` | **11/11 files, 48/48 passed** |
| Step 4: `npm run typecheck` & `npm run build` | `2026-12-29T16:10:45Z` | `~2 s` | **`TC=0 BD=0`** |

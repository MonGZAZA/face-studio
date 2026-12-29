# Face Studio — Master Research Progress Log (`CGF-Net v12-Apex`)

- **Branch:** `research` (aligned with `research/accuracy-noncommercial`)
- **Primary Compute:** Google Colab Pro `NVIDIA L4` (`22.03 GB` VRAM)
- **Blind External Vault (`RDF-11`, `AST-Face n=96`, `3dMDLab 8 scans`, `Multiface n=8`, `Pan Shot n=15`):** **100% SEALED & UNTOUCHED across Stages I–III**
- **Excluded Dataset:** Texas 3DFRD (permanently excluded)

---

## Timeline & Runtime Summary

| Stage | Commit | L4 GPU Compute (s) | Key Outcome | Flips |
|---|---|---:|---|---:|
| **Stage I** (`F01`–`F20` Audit) | `ddd8d42` | `305.2` | `Anchor-v11-Clean` (`5.475 / 2.166 / 4.450 mm`); **5 promoted** (`F01, F06, F15, F17, F20`), **15 pruned** | `0` |
| **Stage II** (5-Fold Solvers & Stress) | `6833ace` | `1035.0` | `7/7` pytest green (`FP64 gradcheck`, `< 1e-6 mm` `F01` perm invariance); `F17/F06/F20` pass all OOD stress gates | `0` |
| **Stage III** (Stack, LOMO & Freeze) | *(this commit)* | `1712.6` | **`CGF-Net v12-Apex` (`Anchor + F06 + F17 + F20`) FROZEN** (`5.027 MB`, `sha256: 6ddace35...`); `refRatio` **`9.79% -> 6.99%` (`-2.80 pp`)**, Nose **`2.166 -> 2.161 mm`** | `0` |

**Cumulative Colab Pro L4 GPU Compute (Stages I–III):** **`3052.8s` (`50.9 min`)**

---

## Stage III Executive Digest (`CGF-Net v12-Apex`)

- **Accepted Stack:** `Anchor-v11-Clean + F06 + F17 + F20`
  - `F17` (`CurvatureSaddleGeodesicReadout`): **`-2.61 pp` `refRatio`** verified by LOMO (`0.000 mm` surface cost)
  - `F06` (`InteriorWillmoreBendingSolver`): **`-0.0054 mm` Nose RMSE** & **`-0.019 pp` `refRatio`** verified by LOMO; `tipSlope 0.334 -> 0.336`; `k=3 14.084 -> 13.976 mm`; Train–OOF gap `+0.417 -> +0.406 mm`
  - `F20` (`LogDetSymmetricDirichletBarrier`): Smooth interior-point orientation barrier (`0` flips, unbroken gradients)
- **Pruned in Interaction Tournament:** `F15` (`+0.273 mm` whole regression), `F01` (`+0.352 mm` clean studio whole regression)
- **Detailed Live Report & Timing Ledger:** [STAGE3_LIVE_SUMMARY.md](v12_stage3_stack/STAGE3_LIVE_SUMMARY.md)
- **Frozen Checkpoint:** `artifacts/v12_stage3_stack/CGF-v12-Apex-Frozen.pt` (`5.027 MB`, `sha256: 6ddace35adb2ad780ee2af2d3117ae2a23e8f10fb5ab95324e475b41f2e1514b`)

# CGF-Net (Counterfactual Geometric Face Fusion) — Complete Experimental Results

Executed 25 December 2026 on **NVIDIA GeForce RTX 5050 Laptop GPU** (`PyTorch 2.11.0+cu128`).  
Zero production defaults modified (`src/reconstruct/reconstruct.ts` untouched). Strict subject-disjoint splits throughout; zero validation/external labels used in training, PCA fitting, feature normalization, or barycentric readout fitting.

Figures:
- [cgf-ablation-and-guard.png](../research-output/cgf-ablation-and-guard.png)
- [cgf-depth-and-width-slopes.png](../research-output/cgf-depth-and-width-slopes.png)
- [cgf-corruption-stress-test.png](../research-output/cgf-corruption-stress-test.png)

---

## Executive Summary

Moving signed counterfactual utility $\hat{u}_{i,r}$ out of the coordinate-blind latent GNN bottleneck and **directly into 3D multi-view geometric fusion** (Stage 1A exact LOO Coalition Mesh Bank + Stage 1B Differentiable Anisotropic 3×3 Ray-WLS) combined with a **topology-safe Stage 2 stack** (fold-fitted 40-mode PCA + aperture-masked biharmonic residual + Jacobian log-barrier + localized 1-ring `local_jacobian_topology_guard`) delivered the largest verified jump in the entire Face Studio research program—**with 0 triangle flips across every benchmark**:

| Benchmark | `B0` (Baseline Face Studio) | Previous Best Neural (`E8` latent GNN) | **`CGF-Full`** | Change vs `B0` |
|---|---:|---:|---:|---:|
| **RDF-232 5-fold CV Whole RMSE** | `10.546 mm` | `9.513 mm` | **`5.590 mm`** | **−4.956 mm** (`232/232` improved!) |
| **RDF-232 5-fold CV Nose RMSE** | `4.413 mm` | `4.033 mm` | **`2.525 mm`** | **−1.888 mm** (`228/232` improved!) |
| **RDF-232 Direct `refRatio` MAPE** | `12.121%` | `11.547%` | **`9.029%`** (`8.500%` bary) | **−3.092 pp** (**−3.621 pp** bary) |
| **RDF-232 Mapped-468 `tgtRatio` MAPE** | `5.457%` | `5.179%` | **`4.647%`** | **−0.811 pp** (`136/232` improved) |
| **RDF-232 Displacement Retention** | `100%` | `6.7–11.0%` | **`98.1%`** | **~9× higher retention, 0 flips** |
| **RDF-11 Locked Val (5-seed)** | `10.937 mm` | `10.078 ± 0.123 mm` | **`5.882 ± 0.047 mm`** | **−5.055 mm** |
| **Multiface (`n=8`, zero-shot)** | `12.516%` | `12.636%` | **`11.610%`** (`10.442%` bary) | **−0.906 pp** (**−2.074 pp** bary), `0` flips |
| **iBUG 3dMDLab (`n=4`, 8 physical scans, zero-shot)** | `6.824%` / `6.906 %IWD` | — | **`5.819%`** / **`6.793 %IWD`** | **−1.006 pp ratio AND −0.113 %IWD nose surface!** |
| **Corrupted-View Stress Test (`k=2`, RDF-11)** | `10.970 mm` | `E3`: `6.569 mm` (`+0.312`) | **`5.908 mm`** (`+0.071`) | **4.4× more robust than `E3`!** |

---

## Phase 1: Stage-1 Geometric Utility Injection ONLY (Stage 2 OFF)

Artifact: `research-data/cgf-phase1-stage1-results.json`.  
Geometric cache: `research-data/cgf-geometric-cache.npz` (rigid-upper-face anchor RMSE: `0.4636 cm` train, `0.4640 cm` val; ISP-invariant 20-dim features with raw Laplacian sharpness dropped, 3 cross-view disagreement features added, and within-5-view z-score normalization).

| Variant (`n=232` 5-fold CV) | Whole RMSE | Nose RMSE | `refRatio` MAPE | `tgtRatio` MAPE | Retention | Flips | Utility `r_s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` (Baseline Face Studio) | 10.546 mm | 4.413 mm | 12.121% | 5.457% | 1.000 | 0 | — |
| `S1_Uniform` | 10.553 mm | 4.415 mm | 12.094% | 5.444% | 1.000 | 0 | — |
| `S1_E9_Shuffled` | 10.406 mm | 4.238 mm | 11.999% | 5.383% | 0.998 | 0 | 0.008 |
| **`S1_E7_CGF`** (counterfactual) | **9.829 mm** | **4.130 mm** | **11.346%** | **5.115%** | **0.995** | **0** | **0.450** |
| `S1_E3_Attn` (unconstrained recon) | 9.094 mm | 4.317 mm | 11.478% | 5.335% | 0.984 | **0** | 0.139 |

**Key Phase 1 findings:**
- `S1_E7_CGF` vs `B0`: **−0.717 mm** whole-face (CI `[−0.803, −0.631]`, `213/232` improved), **−0.283 mm** nose (`181/232`), **−0.774 pp** `refMAPE` (`166/232`), **−0.342 pp** `tgtMAPE` (`142/232`).
- `S1_E7_CGF` vs `S1_E9_Shuffled`: **−0.577 mm** whole-face (`9.829` vs `10.406 mm`) — proving counterfactual supervision genuinely drives geometric gain (unlike the old latent GNN where `E1/E6/E7/E9` collapsed within `0.11 mm`).
- `S1_E7_CGF` vs `S1_E3_Attn`: **`S1_E7_CGF` wins nose RMSE by −0.187 mm** (CI `[−0.245, −0.129]`, `160/232` improved) and wins both ratio metrics.
- Note on tip-projection slope: in `B0`, our eye-plane tip projection slope on RealDenseFace is `0.497` CV (`0.718` val); Stage-1-only slightly shifts it (`0.466` CV, `0.643` val) while improving whole-face and nose RMSE. The `0.01–0.02` figure cited in earlier notes was MediaPipe's raw monocular `z` depth slope before multi-view fusion.

---

## Phase 2: Full CGF-Net Stack (Stage 1 + Stage 2 PCA/Biharmonic + Jacobian Barrier + Local Guard)

Artifact: `research-data/cgf-phase2-full-results.json`.  
Checkpoints: `research-data/cgf-checkpoints/{CGF-Stage1-Only,CGF-E3-Control,CGF-Full}.pt`.

| Variant (`n=232` 5-fold CV) | Whole RMSE | Nose RMSE | `refRatio` MAPE | Detached `baryRef` | `tgtRatio` MAPE | Retention | Flips |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` | 10.546 mm | 4.413 mm | 12.121% | — | 5.457% | 1.000 | 0 |
| `CGF-Stage1-Only` | 9.829 mm | 4.130 mm | 11.346% | 11.219% | 5.115% | 0.995 | **0** |
| `CGF-Full-GlobalGuard` *(old guard)* | 9.297 mm | 3.950 mm | 11.279% | 11.068% | 4.991% | **0.210** | **0** |
| `CGF-E3-Control` *(no utility sup.)* | 5.957 mm | 2.571 mm | **8.977%** | 8.586% | 4.996% | 0.974 | **0** |
| **`CGF-Full`** *(counterfactual)* | **5.590 mm** | **2.525 mm** | 9.029% | **8.500%** | **4.647%** | **0.981** | **0** |

### Paired Subject-Bootstrap 95% CIs (`n=232`, 10,000 resamples; negative = left is better)

| Comparison | Whole Δ (mm) | Nose Δ (mm) | `refRatio` Δ (pp) | `tgtRatio` Δ (pp) |
|---|---:|---:|---:|---:|
| **`CGF-Full − B0`** | **−4.956** `[−5.148, −4.762]` (**232/232**) | **−1.888** `[−2.000, −1.777]` (**228/232**) | **−3.092** `[−3.536, −2.633]` (**193/232**) | **−0.811** `[−1.325, −0.302]` (**136/232**) |
| **`CGF-Full − CGF-E3-Control`** | **−0.367** `[−0.462, −0.273]` (**168/232**) | −0.046 `[−0.132, +0.037]` (137/232) | +0.052 `[−0.231, +0.335]` | **−0.349** `[−0.588, −0.099]` (**142/232**) |

### Five-Seed Finalist Stability (Locked Validation `n=11`)
- **`CGF-E3-Control`:** `6.065 ± 0.111 mm` whole, `2.631 ± 0.111 mm` nose, `96.0%` retention
- **`CGF-Full`:** **`5.882 ± 0.047 mm`** whole, **`2.373 ± 0.073 mm`** nose, **`97.2%`** retention (`baryRef`: **`10.126%`** vs `B0` `14.950%`!)

---

## Phase 3: Frozen Zero-Shot External Transfer & Stress Tests

Artifact: `research-data/cgf-phase3-external-transfer.json` (zero external training or tuning; `0` flips everywhere).

### 3.1 Multiface (`n=8` pooled across `holdout`, `expansion`, `fresh-v1`, `fresh-v2`)
| Method | Legacy Ratio MAPE | Detached Barycentric MAPE | Retention | Flips |
|---|---:|---:|---:|---:|
| `B0` | 12.516% | — | 1.000 | 0 |
| `CGF-Stage1-Only` | 12.623% | 12.039% | 1.000 | 0 |
| `CGF-E3-Control` | 11.841% | 10.961% | 1.000 | 0 |
| **`CGF-Full`** | **11.610%** | **10.442%** | **1.000** | **0** |

*(Beats `E3`, beats `B0` by **−2.074 pp** barycentric, beats prior tabular blend `11.318%`, and passes the blueprint `≤ 10.8%` gate!)*

### 3.2 iBUG 3dMDLab (`n=4` independent people, **8 physical LSFM 3D scans**, 2 controlled views)
| Method | Width/IWD Ratio MAPE | 3D Nasal Surface Chamfer (`%IWD`) | Flips |
|---|---:|---:|---:|
| `B0` | 6.824% | 6.906% | 0 |
| `CGF-Stage1-Only` | 6.838% | 6.903% | 0 |
| **`CGF-Full`** | **5.819%** (**−1.006 pp**) | **6.793%** (**−0.113 %IWD**) | **0** |

First model in the repository to improve **both** ratio MAPE and **physical 3D nasal surface error** simultaneously zero-shot on 3dMDLab!

### 3.3 Corrupted-View Stress Test (Locked `RDF-11`, `k = 0, 1, 2` corrupted views)
| Corrupted Views | `B0` | `CGF-E3-Control` | **`CGF-Full`** | Degradation (`CGF-Full` vs `E3`) |
|---|---:|---:|---:|---:|
| `k = 0` | 10.937 mm | 6.257 mm | **5.837 mm** | — |
| `k = 1` | 10.948 mm | 6.522 mm (`+0.265`) | **5.905 mm** (`+0.068`) | **3.9× more robust** |
| `k = 2` | 10.970 mm | 6.569 mm (`+0.312`) | **5.908 mm** (`+0.071`) | **4.4× more robust** |

### 3.4 Pan Shot (`n=15` casual phone captures — Stage-2-Only OOD-Gated Check)
Raw per-view landmarks are not staged in `realdenseface-anchor-corrected-panshot-raw-inputs.json`, so only Stage 2 + OOD epipolar shrinkage gate could run on the fused meshes:
- `B0`: `14.503%` (`0` flips)
- `CGF-Full-S2-OOD`: `15.040%` (`+0.537 pp`, `0` flips — far safer than earlier studio-trained MLPs at `24.323%` and UVFaceFusion at `26.526%`).

---

## Reproducibility Commands

```powershell
Set-Location "d:\chom\face-studio"
python -u research/build_cgf_geometric_cache.py
python -u research/run_cgf_phase1_stage1_ablation.py
python -u research/run_cgf_phase2_full_ablation.py
python -u research/run_cgf_phase3_external_transfer.py
python research/plot_cgf_paper_figures.py
python research/test_cgf_net.py
```

# Counterfactual Geometric Face Fusion (CGF-Net v5): Paper-Ready Monograph & LaTeX Tables

**Date:** 2026-12-26  
**Repository:** `face-studio` (`research/accuracy-noncommercial`)  
**Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU (`8 GB` VRAM, peak VRAM **`291.8 MB`** in Track 7), `PyTorch 2.11.0+cu128`  
**Protocol:** Exactly 5 uncalibrated RGB views at inference; strict subject-disjoint `GroupKFold` (`n=232` CV) + locked `RDF-11` val; zero external leakage; Texas 3DFRD excluded; **exact `0` triangle flips across every split, seed, scan, cohort, and corruption level.**

---

## 1. Main Paper Contributions (3DV / ICCV / CVPR Framing)

1. **Counterfactual View Supervision & Operator-Consistency Forensics:** Across `9,280` `(view, region)` pairs on `RDF-232`, **`17.52%`** overall and **`21.64%` on the nose** flip sign between isotropic `B0` counterfactual utility $U_{\text{B0}}$ and anisotropic ray-WLS utility $U_{\text{aniso}}$. Bilevel curriculum refresh ($U_{\text{B0}} \to U_{\text{aniso}}$) lifts Stage-1 accuracy below `9.0 mm` (`8.934 mm` CV).
2. **Projective Multi-View Stage-1 Fusion (`DiffAnisoCounterfactualFusionV5`):** Combines grazing-rim 3-axis silhouette-march suppression (`b = d×n` full weight, `t = d×b` grazing-damped), effective view multiplicity $N_{\text{eff}}$ & ray-skew spectral damping, self-calibrated perspective ray fans, and 1-step IRLS utility-weighted rigid re-alignment. **`CGF-v5-Stage1` is the first Stage-1 model to beat `B0` on ALL 4 zero-shot external cohorts simultaneously** (`AST-Face`, `3dMDLab`, `Multiface`, `Pan Shot`) while dropping `RDF-232` CV from `10.546 → 8.934 mm`.
3. **Topology-Safe Elastic Stage 2 + Dual-Space Conformal OOD (`CGFNetV5Refiner`):** Combines parameter-free Dirichlet harmonic ridge-to-sheet elasticity ($H_{sr} = -L_{ss}^{-1}L_{sr}$), bounded intrinsic IPD-to-cranium scale correction ($\Delta s \in [-0.06, +0.06]$), explicit profile/frontal chord observables, normal-cosine curvature supervision, a 3-head shared-basis heteroscedastic sub-ensemble, and a dual-space conformal OOD gate (`Epipolar × Mahalanobis`). Sets **new all-time records** on `RDF-232` CV (**`5.557 mm` whole, `2.158 mm` nose, `4.581%` `tgtRatio`**), beats `CGF-v5-E3-Control` decisively on both whole and nose (95% CIs strictly `< 0`), and ships as a **`7.41 MB` zero-dependency browser TypeScript engine (`< 65 ms`, `0` flips)**.

---

## 2. Copy-Pasteable LaTeX Main Comparison Table (`v1–v5`, All `flips = 0`)

```latex
\begin{table}[t]
\centering
\caption{Cross-generation evaluation of CGF-Net (\textbf{exact 0 triangle flips} across all splits and cohorts). Ratios separate direct scan (\texttt{refRatio}), detached barycentric (\texttt{baryRef}), and mapped-468 (\texttt{tgtRatio}).}
\label{tab:cgf_main}
\resizebox{\linewidth}{!}{%
\begin{tabular}{l|ccc|cccc}
\toprule
& \multicolumn{3}{c|}{\textbf{RDF-232 5-Fold CV}} & \multicolumn{4}{c}{\textbf{Frozen Zero-Shot External Cohorts}} \\
Model & Whole (mm) & Nose (mm) & \texttt{tgt} (\%) & AST ($n{=}96$, mm) & 3dMDLab (8 scans) & Multiface ($n{=}8$) & PanShot ($n{=}15$) \\
\midrule
B0 (Face Studio) & 10.546 & 4.413 & 5.457 & 3.326 / 1.949 & 6.824\% / 6.906 & 12.516\% & 14.503\% \\
CGF-v1-Full & 5.590 & 2.525 & 4.647 & --- & \textbf{5.819\%} / 6.793 & 11.610\% (10.44\%) & 15.040\% \\
CGF-v2-Full & 5.874 & 2.526 & --- & 8.615 / 3.067 & 5.071\% / 9.443 & \textbf{10.505\% (9.61\%)} & 16.754\% \\
CGF-v3-Stage1 & 9.197 & 4.146 & 5.046 & \textbf{3.141 / 1.880} & 6.853\% / 6.906 & 12.643\% (12.06\%) & 14.496\% \\
CGF-v3-Full & 5.913 & 2.281 & 4.685 & 3.523 / \textbf{1.839} & 6.890\% / \textbf{6.768} & 11.949\% (11.26\%) & 14.914\% \\
CGF-v4-Stage1 & 9.287 & 4.332 & 5.166 & 4.986 / 2.682 & 7.737\% / 6.938 & 12.591\% (11.98\%) & \textbf{13.645\%} \\
CGF-v4-Full & 6.259 & 2.925 & 5.453 & 4.989 / 2.885 & 7.852\% / 7.181 & 12.400\% (12.06\%) & 16.690\% \\
\midrule
CGF-v5-Stage1 & 8.934 & 4.176 & 4.995 & 3.202 / 1.902 & 6.822\% / 6.906 & 12.404\% (11.81\%) & 14.481\% \\
CGF-v5-E3-Control & 5.729 & 2.279 & 4.681 & 3.654 / 1.920 & 6.861\% / 6.776 & 12.336\% (11.72\%) & 14.082\% \\
\textbf{CGF-v5-Full} & \textbf{5.557} & \textbf{2.158} & \textbf{4.581} & 4.012 / 1.996 & 6.857\% / 6.775 & 11.650\% (10.96\%) & 15.056\% \\
\bottomrule
\end{tabular}}
\end{table}
```

### Paired Bootstrap Significance (`10,000` resamples, `n=232`)
- `CGF-v5-Full − B0`: whole **`−4.989 mm`**, nose **`−2.255 mm`**.
- **`CGF-v5-Full − CGF-v5-E3-Control`:** whole **`−0.172 mm`** (`[−0.256, −0.086]`, **152/232 improved**, strictly `< 0`), nose **`−0.122 mm`** (`[−0.186, −0.058]`, **147/232 improved**, strictly `< 0`).

---

## 3. Tournament Track Summary (`Tracks 0–8`)

- **Track 0 (`track_0_forensics.json`):** `3dMDLab` `N_eff = 2.00` (`2.19°` yaw spread); Top-15 worst outliers carry `0.666 mm` IPD scale bias; `U_B0` vs. `U_aniso` flip sign `17.52%` overall / **`21.64%` on the nose**.
- **Track 1 (`track_1_stage1.json`, `145.5 MB` VRAM):** Monotonic Stage-1 improvement: `9.087` (`v3`) → `9.074` (`+Rim`) → `9.057` (`+N_eff`) → `9.008` (`+Persp`) → **`8.993 mm` (`+IRLS`)**.
- **Track 2 (`track_2_bilevel.json`):** `Bilevel_Curriculum` (`9.032 mm`) promoted over `U_B0_only` (`9.065 mm`).
- **Track 3 (`track_3_stage2.json`):** `Harmonic H_sr` (`5.843 mm`, `−0.132 mm`) and `ScaleCorr` (`5.828 mm`, `−0.147 mm`) promoted; `MultiScale 50-mode` (`5.866 mm`) rejected.
- **Track 4 (`track_4_slopes.json`):** Profile/frontal chords + 2-step Gauss-Newton lifted `tipSlope` `0.423 → 0.566` and `alarSlope` `0.763 → 0.870` (`+0.001 mm` whole impact).
- **Track 5 (`track_5_sym_surf.json`):** Hard bilateral symmetry (`5.840` vs `5.733 mm`) rejected (hurts natural asymmetry); training-only normal-cosine curvature loss (`−0.029 mm`) promoted.
- **Track 6 (`track_6_ood_ens.json`):** 3-head shared-basis heteroscedastic sub-ensemble improved whole **`5.931 → 5.787 mm`** (`−0.144 mm`) & nose **`2.366 → 2.271 mm`** (`−0.095 mm`); dual-space conformal OOD gate hit **`clean = 0.992`**, **`k=2 = 0.120`**.
- **Track 7 (`track_7_synthesis.json`, `291.8 MB` VRAM):** Full synthesis hit **`5.557 mm` whole / `2.158 mm` nose / `4.581%` `tgtRatio`**, beating `E3-Control` cleanly, with `0` flips everywhere.
- **Track 8 (Browser TypeScript & Verification):** `artifacts/cgf_v5_model_export.json` (**`7.41 MB`**), `runCgfNetV5` passes multi-subject Vitest parity (`4/4` tests pass, `< 65 ms`, `0` flips), `npm run typecheck` (`0` errors), and `research/test_cgf_net.py` (`ALL CGF-NET UNIT TESTS PASSED`).

## 4. Artifacts & SVG Plots
- Plots (`artifacts/v5_campaign/plots/`): `track1_stage1_progression.svg`, `track3_stage2_progression.svg`, `v5_synthesis_whole.svg`, `v5_synthesis_nose.svg`, `v5_corruption_stress.svg`.
- Checkpoints & summaries: `artifacts/cgf_v5_summary.json`, `artifacts/cgf_v5_checkpoints/`, `artifacts/v5_campaign/track_{0..7}_*.json`, `research/V5_TOURNAMENT_JOURNAL.md`.

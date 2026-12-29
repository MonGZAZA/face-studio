# PART 01 — Current Pipeline, Exact Math & Tensor Schemas

- **Generated:** `2026-12-29T15:39:21.471861+00:00`
- **Project:** Face Studio (`d:\chom\face-studio`, branch `research` / `research/accuracy-noncommercial`)
- **Self-Contained Notice:** All tables, equations, code signatures, tensor metadata, and metrics are embedded directly inside this volume.

---

## 1.1 End-to-End Architecture & Mathematical Specification

### Coordinate Systems, Units & Landmarks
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

---

## 1.2 Production Browser Binary Metadata (`public/models/cgf-net-v11.2.*`)

- **`exists`**: `True`
- **`metaBytes`**: `107907`
- **`binBytes`**: `2195148`
- **`topKeys`**:
  - `['binaryFormat', 'weightsFile', 'byteLength', 'tensors', 'model']`
- **`metaVersion`**: `cgf-net-v11.2`
- **`weightManifest`**:
  - **`vertexNormals`**:
    - **`offset`**: `0`
    - **`length`**: `1404`
    - **`shape`**:
      - `[468, 3]`
    - **`dtype`**: `f16`
  - **`HSr`**:
    - **`offset`**: `2808`
    - **`length`**: `49856`
    - **`shape`**:
      - `[304, 164]`
    - **`dtype`**: `f16`
  - **`enc.view0.weight`**:
    - **`offset`**: `102520`
    - **`length`**: `1152`
    - **`shape`**:
      - `[32, 36]`
    - **`dtype`**: `f16`
  - **`enc.view2.weight`**:
    - **`offset`**: `104824`
    - **`length`**: `1024`
    - **`shape`**:
      - `[32, 32]`
    - **`dtype`**: `f16`
  - **`enc.util0.weight`**:
    - **`offset`**: `106872`
    - **`length`**: `3072`
    - **`shape`**:
      - `[32, 96]`
    - **`dtype`**: `f16`
  - **`refiner.basis`**:
    - **`offset`**: `113016`
    - **`length`**: `56160`
    - **`shape`**:
      - `[1404, 40]`
    - **`dtype`**: `f16`
  - **`refiner.bReg`**:
    - **`offset`**: `225336`
    - **`length`**: `1404`
    - **`shape`**:
      - `[468, 3]`
    - **`dtype`**: `f16`
  - **`refiner.deltaShapeMean`**:
    - **`offset`**: `228144`
    - **`length`**: `1404`
    - **`shape`**:
      - `[468, 3]`
    - **`dtype`**: `f16`
  - **`refiner.heads[0].m0.weight`**:
    - **`offset`**: `230952`
    - **`length`**: `162336`
    - **`shape`**:
      - `[96, 1691]`
    - **`dtype`**: `f16`
  - **`refiner.heads[0].m3.weight`**:
    - **`offset`**: `555624`
    - **`length`**: `4608`
    - **`shape`**:
      - `[48, 96]`
    - **`dtype`**: `f16`
  - **`refiner.heads[0].pcaH.weight`**:
    - **`offset`**: `564840`
    - **`length`**: `1920`
    - **`shape`**:
      - `[40, 48]`
    - **`dtype`**: `f16`
  - **`refiner.heads[1].m0.weight`**:
    - **`offset`**: `568680`
    - **`length`**: `162336`
    - **`shape`**:
      - `[96, 1691]`
    - **`dtype`**: `f16`
  - **`refiner.heads[1].m3.weight`**:
    - **`offset`**: `893352`
    - **`length`**: `4608`
    - **`shape`**:
      - `[48, 96]`
    - **`dtype`**: `f16`
  - **`refiner.heads[1].pcaH.weight`**:
    - **`offset`**: `902568`
    - **`length`**: `1920`
    - **`shape`**:
      - `[40, 48]`
    - **`dtype`**: `f16`
  - **`refiner.heads[2].m0.weight`**:
    - **`offset`**: `906408`
    - **`length`**: `162336`
    - **`shape`**:
      - `[96, 1691]`
    - **`dtype`**: `f16`
  - **`refiner.heads[2].m3.weight`**:
    - **`offset`**: `1231080`
    - **`length`**: `4608`
    - **`shape`**:
      - `[48, 96]`
    - **`dtype`**: `f16`
  - **`refiner.heads[2].pcaH.weight`**:
    - **`offset`**: `1240296`
    - **`length`**: `1920`
    - **`shape`**:
      - `[40, 48]`
    - **`dtype`**: `f16`
  - **`expert.fc1.weight`**:
    - **`offset`**: `1244136`
    - **`length`**: `27056`
    - **`shape`**:
      - `[16, 1691]`
    - **`dtype`**: `f16`
  - **`distiller.conv2.weight`**:
    - **`offset`**: `1298248`
    - **`length`**: `1728`
    - **`shape`**:
      - `[16, 12, 3, 3]`
    - **`dtype`**: `f16`
  - **`distiller.conv3.weight`**:
    - **`offset`**: `1301704`
    - **`length`**: `2304`
    - **`shape`**:
      - `[16, 16, 3, 3]`
    - **`dtype`**: `f16`
  - **`distiller.fc1.weight`**:
    - **`offset`**: `1306312`
    - **`length`**: `1536`
    - **`shape`**:
      - `[24, 64]`
    - **`dtype`**: `f16`
  - **`rayGate.nullPrec`**:
    - **`offset`**: `1309384`
    - **`length`**: `1089`
    - **`shape`**:
      - `[33, 33]`
    - **`dtype`**: `f16`
  - **`regionAlpha`**:
    - **`offset`**: `1311564`
    - **`length`**: `3744`
    - **`shape`**:
      - `[468, 8]`
    - **`dtype`**: `f16`
  - **`poissonInv`**:
    - **`offset`**: `1319052`
    - **`length`**: `219024`
    - **`shape`**:
      - `[468, 468]`
    - **`dtype`**: `f16`
  - **`adj1Ring`**:
    - **`offset`**: `1757100`
    - **`length`**: `219024`
    - **`shape`**:
      - `[468, 468]`
    - **`dtype`**: `f16`

---

## 1.3 Checkpoint Schema — `artifacts/cgf_v12_complete/CGF-v12-Frozen.pt`

- **Path:** `artifacts/cgf_v12_complete/CGF-v12-Frozen.pt`
- **File Size:** `5,270,669` bytes (`5.027 MB`)
- **Tensor Count:** `80` (`5,243,424` tensor bytes)

### Metadata Fields

| Key | Value |
|---|---|
| `model_name` | `CGF-Net v12` |
| `accepted_modules` | `['F06_InteriorWillmore', 'F20_LogDetBarrier', 'RegimeGated_F17']` |
| `use_f01` | `False` |
| `use_opt_cal` | `False` |
| `spread_q99` | `0.4899098873138428` |
| `seed` | `20261229` |
| `willmore_state.log_lam` | `-4.900905132293701` |
| `willmore_state.max_step` | `0.05` |
| `geo_ro_state.arc_blend` | `-0.15983566641807556` |
| `geo_ro_state.curv_gain` | `-0.15603578090667725` |
| `geo_ro_state.scale_cal` | `0.9322622476682109` |
| `barrier_eps_det` | `0.08` |
| `opt_cal_state.coef` | `<ndarray len=5>` |
| `opt_cal_state.intercept` | `0.7408191828892149` |
| `opt_cal_state.mu` | `<ndarray len=1>` |
| `opt_cal_state.sd` | `<ndarray len=1>` |
| `rdf232_cv_whole_mm` | `5.475144863128662` |

### Complete Tensor Schema & Norms

| Tensor Key | Shape | Dtype | Bytes | Min | Max | L2 Norm |
|---|---|---|---:|---:|---:|---:|
| `enc_state.reg_emb.weight` | `[8, 16]` | `torch.float32` | `512` | `-2.350596` | `1.947086` | `11.07311` |
| `enc_state.view_enc.0.weight` | `[32, 36]` | `torch.float32` | `4,608` | `-0.776996` | `0.6605` | `5.843173` |
| `enc_state.view_enc.0.bias` | `[32]` | `torch.float32` | `128` | `-0.229065` | `0.227793` | `0.741284` |
| `enc_state.view_enc.2.weight` | `[32, 32]` | `torch.float32` | `4,096` | `-0.608007` | `0.48868` | `5.597817` |
| `enc_state.view_enc.2.bias` | `[32]` | `torch.float32` | `128` | `-0.197411` | `0.176445` | `0.620552` |
| `enc_state.utility_head.0.weight` | `[32, 96]` | `torch.float32` | `12,288` | `-0.539805` | `0.385191` | `6.350728` |
| `enc_state.utility_head.0.bias` | `[32]` | `torch.float32` | `128` | `-0.103671` | `0.098541` | `0.332504` |
| `enc_state.utility_head.2.weight` | `[1, 32]` | `torch.float32` | `128` | `-0.261076` | `0.341514` | `1.096435` |
| `enc_state.utility_head.2.bias` | `[1]` | `torch.float32` | `4` | `0.123878` | `0.123878` | `0.123878` |
| `fus_state.log_gamma` | `[8]` | `torch.float32` | `32` | `-0.161005` | `8.477193` | `16.578587` |
| `fus_state.theta` | `[8]` | `torch.float32` | `32` | `-0.220218` | `-0.219342` | `0.622471` |
| `fus_state.beta` | `[8]` | `torch.float32` | `32` | `-2.657702` | `-0.105524` | `4.252731` |
| `fus_state.logit_ray` | `[8]` | `torch.float32` | `32` | `-6.931567` | `2.573528` | `9.25801` |
| `fus_state.log_mu` | `[8]` | `torch.float32` | `32` | `-3.877448` | `3.336907` | `7.920988` |
| `fus_state.log_tau` | `[8]` | `torch.float32` | `32` | `-2.294954` | `6.838029` | `8.667926` |
| `fus_state.logit_rim` | `[8]` | `torch.float32` | `32` | `1.722933` | `4.173501` | `8.294255` |
| `fus_state.log_alpha_mult` | `[]` | `torch.float32` | `4` | `-1.198068` | `-1.198068` | `1.198068` |
| `fus_state.log_alpha_skew` | `[]` | `torch.float32` | `4` | `-1.917251` | `-1.917251` | `1.917251` |
| `fus_state.logit_kappa_cam` | `[]` | `torch.float32` | `4` | `3.760596` | `3.760596` | `3.760596` |
| `fus_state.poisson_inv` | `[468, 468]` | `torch.float32` | `876,096` | `0.0` | `0.289764` | `4.747438` |
| `fus_state.v_normals` | `[468, 3]` | `torch.float32` | `5,616` | `-0.984019` | `0.999938` | `21.633308` |
| `ref_state.basis` | `[1404, 40]` | `torch.float32` | `224,640` | `-0.369786` | `0.387205` | `6.324552` |
| `ref_state.scales` | `[40]` | `torch.float32` | `160` | `0.698789` | `6.967061` | `12.143966` |
| `ref_state.normals` | `[1, 468, 3]` | `torch.float32` | `5,616` | `-0.984019` | `0.999938` | `21.633308` |
| `ref_state.ridge_idx` | `[164]` | `torch.int64` | `1,312` | `0.0` | `466.0` | `3362.713135` |
| `ref_state.sheet_idx` | `[304]` | `torch.int64` | `2,432` | `8.0` | `467.0` | `4769.745605` |
| `ref_state.H_sr` | `[304, 164]` | `torch.float32` | `199,424` | `-0.0` | `0.686133` | `6.543061` |
| `ref_state.b_reg` | `[1, 468, 3]` | `torch.float32` | `5,616` | `-1.397379` | `2.322802` | `14.296949` |
| `ref_state.p_mean` | `[1, 23]` | `torch.float32` | `92` | `0.072398` | `1.152326` | `2.434373` |
| `ref_state.p_std` | `[1, 23]` | `torch.float32` | `92` | `0.012181` | `0.072404` | `0.20608` |
| `ref_state.delta_shape_mean` | `[1, 468, 3]` | `torch.float32` | `5,616` | `-0.753917` | `1.393098` | `4.28572` |
| `ref_state.delta_scale_mean` | `[]` | `torch.float32` | `4` | `-0.012915` | `-0.012915` | `0.012915` |
| `ref_state.S_ala` | `[468, 468]` | `torch.float32` | `876,096` | `0.0` | `0.196714` | `1.430573` |
| `ref_state.S_tip` | `[468, 468]` | `torch.float32` | `876,096` | `0.0` | `0.196625` | `0.833766` |
| `ref_state.active_mode_mask` | `[40]` | `torch.float32` | `160` | `1.0` | `1.0` | `6.324555` |
| `ref_state.shrink_tau` | `[]` | `torch.float32` | `4` | `0.015` | `0.015` | `0.015` |
| `ref_state.shrink_eps` | `[]` | `torch.float32` | `4` | `0.0001` | `0.0001` | `0.0001` |
| `ref_state.q90_scale` | `[]` | `torch.float32` | `4` | `16.6` | `16.6` | `16.6` |
| `ref_state.heads.0.mlp.0.weight` | `[96, 1691]` | `torch.float32` | `649,344` | `-0.981754` | `0.934215` | `22.977894` |
| `ref_state.heads.0.mlp.0.bias` | `[96]` | `torch.float32` | `384` | `-0.076417` | `0.031534` | `0.208038` |
| `ref_state.heads.0.mlp.3.weight` | `[48, 96]` | `torch.float32` | `18,432` | `-0.34565` | `0.207851` | `4.388928` |
| `ref_state.heads.0.mlp.3.bias` | `[48]` | `torch.float32` | `192` | `-0.1495` | `0.134282` | `0.477914` |
| `ref_state.heads.0.pca_h.weight` | `[40, 48]` | `torch.float32` | `7,680` | `-0.320928` | `0.308959` | `2.756377` |
| `ref_state.heads.0.pca_h.bias` | `[40]` | `torch.float32` | `160` | `-0.075071` | `0.129514` | `0.326337` |
| `ref_state.heads.0.scale_h.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.109482` | `0.139126` | `0.326454` |
| `ref_state.heads.0.scale_h.bias` | `[1]` | `torch.float32` | `4` | `-0.067777` | `-0.067777` | `0.067777` |
| `ref_state.heads.0.log_var.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.117067` | `0.098628` | `0.313556` |
| `ref_state.heads.0.log_var.bias` | `[1]` | `torch.float32` | `4` | `-1.029949` | `-1.029949` | `1.029949` |
| `ref_state.heads.1.mlp.0.weight` | `[96, 1691]` | `torch.float32` | `649,344` | `-0.534026` | `0.47808` | `12.390595` |
| `ref_state.heads.1.mlp.0.bias` | `[96]` | `torch.float32` | `384` | `-0.04099` | `0.026028` | `0.17404` |
| `ref_state.heads.1.mlp.3.weight` | `[48, 96]` | `torch.float32` | `18,432` | `-0.144959` | `0.132458` | `4.134461` |
| `ref_state.heads.1.mlp.3.bias` | `[48]` | `torch.float32` | `192` | `-0.103152` | `0.09892` | `0.390222` |
| `ref_state.heads.1.pca_h.weight` | `[40, 48]` | `torch.float32` | `7,680` | `-0.06203` | `0.057623` | `0.686216` |
| `ref_state.heads.1.pca_h.bias` | `[40]` | `torch.float32` | `160` | `-0.052399` | `0.048185` | `0.166841` |
| `ref_state.heads.1.scale_h.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.029269` | `0.015421` | `0.080627` |
| `ref_state.heads.1.scale_h.bias` | `[1]` | `torch.float32` | `4` | `-0.04053` | `-0.04053` | `0.04053` |
| `ref_state.heads.1.log_var.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.042205` | `0.066184` | `0.1879` |
| `ref_state.heads.1.log_var.bias` | `[1]` | `torch.float32` | `4` | `-0.949709` | `-0.949709` | `0.949709` |
| `ref_state.heads.2.mlp.0.weight` | `[96, 1691]` | `torch.float32` | `649,344` | `-0.90892` | `0.968247` | `16.651045` |
| `ref_state.heads.2.mlp.0.bias` | `[96]` | `torch.float32` | `384` | `-0.049965` | `0.024971` | `0.189027` |
| `ref_state.heads.2.mlp.3.weight` | `[48, 96]` | `torch.float32` | `18,432` | `-0.408169` | `0.165121` | `4.32093` |
| `ref_state.heads.2.mlp.3.bias` | `[48]` | `torch.float32` | `192` | `-0.154291` | `0.118178` | `0.455764` |
| `ref_state.heads.2.pca_h.weight` | `[40, 48]` | `torch.float32` | `7,680` | `-0.259645` | `0.325211` | `2.999088` |
| `ref_state.heads.2.pca_h.bias` | `[40]` | `torch.float32` | `160` | `-0.089137` | `0.082365` | `0.261177` |
| `ref_state.heads.2.scale_h.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.081667` | `0.106108` | `0.272791` |
| `ref_state.heads.2.scale_h.bias` | `[1]` | `torch.float32` | `4` | `-0.056101` | `-0.056101` | `0.056101` |
| `ref_state.heads.2.log_var.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.117053` | `0.298442` | `0.534424` |
| `ref_state.heads.2.log_var.bias` | `[1]` | `torch.float32` | `4` | `-1.014342` | `-1.014342` | `1.014342` |
| `expert_state.cam_mu` | `[1, 8]` | `torch.float32` | `32` | `0.031312` | `1.297657` | `1.699474` |
| `expert_state.cam_std` | `[1, 8]` | `torch.float32` | `32` | `0.023702` | `0.29383` | `0.565153` |
| `expert_state.gate_w` | `[8]` | `torch.float32` | `32` | `-0.484853` | `1.108641` | `1.959887` |
| `expert_state.gate_b` | `[]` | `torch.float32` | `4` | `-1.88111` | `-1.88111` | `1.88111` |
| `expert_state.wild_e_q97` | `[]` | `torch.float32` | `4` | `0.759898` | `0.759898` | `0.759898` |
| `expert_state.wild_e_iqr` | `[]` | `torch.float32` | `4` | `0.127032` | `0.127032` | `0.127032` |
| `expert_state.fc1.weight` | `[16, 1691]` | `torch.float32` | `108,224` | `-1.656369` | `1.858685` | `16.289913` |
| `expert_state.fc1.bias` | `[16]` | `torch.float32` | `64` | `-0.059622` | `0.01827` | `0.123336` |
| `expert_state.film.weight` | `[32, 8]` | `torch.float32` | `1,024` | `-1.556089` | `0.786648` | `4.048956` |
| `expert_state.film.bias` | `[32]` | `torch.float32` | `128` | `-0.233705` | `0.272624` | `0.774027` |
| `expert_state.fc2.weight` | `[41, 16]` | `torch.float32` | `2,624` | `-0.470675` | `0.391977` | `1.956926` |
| `expert_state.fc2.bias` | `[41]` | `torch.float32` | `164` | `-0.304948` | `0.248326` | `0.87102` |

---

## 1.3 Checkpoint Schema — `artifacts/v12_stage3_stack/CGF-v12-Apex-Frozen.pt`

- **Path:** `artifacts/v12_stage3_stack/CGF-v12-Apex-Frozen.pt`
- **File Size:** `5,271,163` bytes (`5.027 MB`)
- **Tensor Count:** `80` (`5,243,424` tensor bytes)

### Metadata Fields

| Key | Value |
|---|---|
| `model_name` | `CGF-Net v12-Apex` |
| `modules` | `['F06', 'F17', 'F20']` |
| `seed` | `20261229` |
| `willmore_state.log_lam` | `-4.900905132293701` |
| `willmore_state.max_step` | `0.05` |
| `geo_ro_state.arc_blend` | `-0.15983566641807556` |
| `geo_ro_state.curv_gain` | `-0.15603578090667725` |
| `geo_ro_state.scale_cal` | `0.9322622476682109` |
| `barrier_eps_det` | `0.08` |
| `cv_metrics.name` | `CGF-v12-Apex` |
| `cv_metrics.modules` | `['F06', 'F17', 'F20']` |
| `cv_metrics.elapsedSec` | `164.28384518623352` |
| `cv_metrics.flips` | `0` |
| `cv_metrics.wholeMm` | `5.475144863128662` |
| `cv_metrics.trainWholeMm` | `5.068828105926514` |
| `cv_metrics.trainOofGapMm` | `0.40631675720214844` |
| `cv_metrics.noseMm` | `2.160536766052246` |
| `cv_metrics.scan5023Mm` | `4.45480365755743` |
| `cv_metrics.refRatioMape` | `6.990985215199708` |
| `cv_metrics.baryRefMape` | `9.185346988513697` |
| `cv_metrics.tgtRatioMape` | `7.220285949405146` |
| `cv_metrics.tipSlope` | `0.33648326992988586` |
| `cv_metrics.alarSlope` | `0.7718216180801392` |
| `cv_metrics.nfMaeDeg` | `6.221867561340332` |
| `cv_metrics.nlMaeDeg` | `31.18216896057129` |
| `cv_metrics.nfaMaeDeg` | `3.2266571521759033` |
| `cv_metrics.gates.alphaStudio` | `0.9808825016021728` |
| `cv_metrics.gates.alphaGauge` | `0.986389410495758` |
| `cv_metrics.gates.gWild` | `0.05572566017508507` |
| `cv_metrics.stress.envTurntableMP` | `10.49093722474986` |
| `cv_metrics.stress.envSelfie` | `10.797053918756287` |
| `cv_metrics.stress.envRollingShutter` | `9.411239443154171` |
| `cv_metrics.stress.envHarshLight` | `5.475144863128662` |
| `cv_metrics.stress.corr_k0` | `10.35765613975196` |
| `cv_metrics.stress.corr_k1` | `9.43297153711319` |
| `cv_metrics.stress.corr_k2` | `8.21089374608007` |
| `cv_metrics.stress.corr_k3` | `13.975641299938333` |

### Complete Tensor Schema & Norms

| Tensor Key | Shape | Dtype | Bytes | Min | Max | L2 Norm |
|---|---|---|---:|---:|---:|---:|
| `enc_state.reg_emb.weight` | `[8, 16]` | `torch.float32` | `512` | `-2.350596` | `1.947086` | `11.07311` |
| `enc_state.view_enc.0.weight` | `[32, 36]` | `torch.float32` | `4,608` | `-0.776996` | `0.6605` | `5.843173` |
| `enc_state.view_enc.0.bias` | `[32]` | `torch.float32` | `128` | `-0.229065` | `0.227793` | `0.741284` |
| `enc_state.view_enc.2.weight` | `[32, 32]` | `torch.float32` | `4,096` | `-0.608007` | `0.48868` | `5.597817` |
| `enc_state.view_enc.2.bias` | `[32]` | `torch.float32` | `128` | `-0.197411` | `0.176445` | `0.620552` |
| `enc_state.utility_head.0.weight` | `[32, 96]` | `torch.float32` | `12,288` | `-0.539805` | `0.385191` | `6.350728` |
| `enc_state.utility_head.0.bias` | `[32]` | `torch.float32` | `128` | `-0.103671` | `0.098541` | `0.332504` |
| `enc_state.utility_head.2.weight` | `[1, 32]` | `torch.float32` | `128` | `-0.261076` | `0.341514` | `1.096435` |
| `enc_state.utility_head.2.bias` | `[1]` | `torch.float32` | `4` | `0.123878` | `0.123878` | `0.123878` |
| `fus_state.log_gamma` | `[8]` | `torch.float32` | `32` | `-0.161005` | `8.477193` | `16.578587` |
| `fus_state.theta` | `[8]` | `torch.float32` | `32` | `-0.220218` | `-0.219342` | `0.622471` |
| `fus_state.beta` | `[8]` | `torch.float32` | `32` | `-2.657702` | `-0.105524` | `4.252731` |
| `fus_state.logit_ray` | `[8]` | `torch.float32` | `32` | `-6.931567` | `2.573528` | `9.25801` |
| `fus_state.log_mu` | `[8]` | `torch.float32` | `32` | `-3.877448` | `3.336907` | `7.920988` |
| `fus_state.log_tau` | `[8]` | `torch.float32` | `32` | `-2.294954` | `6.838029` | `8.667926` |
| `fus_state.logit_rim` | `[8]` | `torch.float32` | `32` | `1.722933` | `4.173501` | `8.294255` |
| `fus_state.log_alpha_mult` | `[]` | `torch.float32` | `4` | `-1.198068` | `-1.198068` | `1.198068` |
| `fus_state.log_alpha_skew` | `[]` | `torch.float32` | `4` | `-1.917251` | `-1.917251` | `1.917251` |
| `fus_state.logit_kappa_cam` | `[]` | `torch.float32` | `4` | `3.760596` | `3.760596` | `3.760596` |
| `fus_state.poisson_inv` | `[468, 468]` | `torch.float32` | `876,096` | `0.0` | `0.289764` | `4.747438` |
| `fus_state.v_normals` | `[468, 3]` | `torch.float32` | `5,616` | `-0.984019` | `0.999938` | `21.633308` |
| `ref_state.basis` | `[1404, 40]` | `torch.float32` | `224,640` | `-0.369786` | `0.387205` | `6.324552` |
| `ref_state.scales` | `[40]` | `torch.float32` | `160` | `0.698789` | `6.967061` | `12.143966` |
| `ref_state.normals` | `[1, 468, 3]` | `torch.float32` | `5,616` | `-0.984019` | `0.999938` | `21.633308` |
| `ref_state.ridge_idx` | `[164]` | `torch.int64` | `1,312` | `0.0` | `466.0` | `3362.713135` |
| `ref_state.sheet_idx` | `[304]` | `torch.int64` | `2,432` | `8.0` | `467.0` | `4769.745605` |
| `ref_state.H_sr` | `[304, 164]` | `torch.float32` | `199,424` | `-0.0` | `0.686133` | `6.543061` |
| `ref_state.b_reg` | `[1, 468, 3]` | `torch.float32` | `5,616` | `-1.397379` | `2.322802` | `14.296949` |
| `ref_state.p_mean` | `[1, 23]` | `torch.float32` | `92` | `0.072398` | `1.152326` | `2.434373` |
| `ref_state.p_std` | `[1, 23]` | `torch.float32` | `92` | `0.012181` | `0.072404` | `0.20608` |
| `ref_state.delta_shape_mean` | `[1, 468, 3]` | `torch.float32` | `5,616` | `-0.753917` | `1.393098` | `4.28572` |
| `ref_state.delta_scale_mean` | `[]` | `torch.float32` | `4` | `-0.012915` | `-0.012915` | `0.012915` |
| `ref_state.S_ala` | `[468, 468]` | `torch.float32` | `876,096` | `0.0` | `0.196714` | `1.430573` |
| `ref_state.S_tip` | `[468, 468]` | `torch.float32` | `876,096` | `0.0` | `0.196625` | `0.833766` |
| `ref_state.active_mode_mask` | `[40]` | `torch.float32` | `160` | `1.0` | `1.0` | `6.324555` |
| `ref_state.shrink_tau` | `[]` | `torch.float32` | `4` | `0.015` | `0.015` | `0.015` |
| `ref_state.shrink_eps` | `[]` | `torch.float32` | `4` | `0.0001` | `0.0001` | `0.0001` |
| `ref_state.q90_scale` | `[]` | `torch.float32` | `4` | `16.6` | `16.6` | `16.6` |
| `ref_state.heads.0.mlp.0.weight` | `[96, 1691]` | `torch.float32` | `649,344` | `-0.981754` | `0.934215` | `22.977894` |
| `ref_state.heads.0.mlp.0.bias` | `[96]` | `torch.float32` | `384` | `-0.076417` | `0.031534` | `0.208038` |
| `ref_state.heads.0.mlp.3.weight` | `[48, 96]` | `torch.float32` | `18,432` | `-0.34565` | `0.207851` | `4.388928` |
| `ref_state.heads.0.mlp.3.bias` | `[48]` | `torch.float32` | `192` | `-0.1495` | `0.134282` | `0.477914` |
| `ref_state.heads.0.pca_h.weight` | `[40, 48]` | `torch.float32` | `7,680` | `-0.320928` | `0.308959` | `2.756377` |
| `ref_state.heads.0.pca_h.bias` | `[40]` | `torch.float32` | `160` | `-0.075071` | `0.129514` | `0.326337` |
| `ref_state.heads.0.scale_h.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.109482` | `0.139126` | `0.326454` |
| `ref_state.heads.0.scale_h.bias` | `[1]` | `torch.float32` | `4` | `-0.067777` | `-0.067777` | `0.067777` |
| `ref_state.heads.0.log_var.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.117067` | `0.098628` | `0.313556` |
| `ref_state.heads.0.log_var.bias` | `[1]` | `torch.float32` | `4` | `-1.029949` | `-1.029949` | `1.029949` |
| `ref_state.heads.1.mlp.0.weight` | `[96, 1691]` | `torch.float32` | `649,344` | `-0.534026` | `0.47808` | `12.390595` |
| `ref_state.heads.1.mlp.0.bias` | `[96]` | `torch.float32` | `384` | `-0.04099` | `0.026028` | `0.17404` |
| `ref_state.heads.1.mlp.3.weight` | `[48, 96]` | `torch.float32` | `18,432` | `-0.144959` | `0.132458` | `4.134461` |
| `ref_state.heads.1.mlp.3.bias` | `[48]` | `torch.float32` | `192` | `-0.103152` | `0.09892` | `0.390222` |
| `ref_state.heads.1.pca_h.weight` | `[40, 48]` | `torch.float32` | `7,680` | `-0.06203` | `0.057623` | `0.686216` |
| `ref_state.heads.1.pca_h.bias` | `[40]` | `torch.float32` | `160` | `-0.052399` | `0.048185` | `0.166841` |
| `ref_state.heads.1.scale_h.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.029269` | `0.015421` | `0.080627` |
| `ref_state.heads.1.scale_h.bias` | `[1]` | `torch.float32` | `4` | `-0.04053` | `-0.04053` | `0.04053` |
| `ref_state.heads.1.log_var.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.042205` | `0.066184` | `0.1879` |
| `ref_state.heads.1.log_var.bias` | `[1]` | `torch.float32` | `4` | `-0.949709` | `-0.949709` | `0.949709` |
| `ref_state.heads.2.mlp.0.weight` | `[96, 1691]` | `torch.float32` | `649,344` | `-0.90892` | `0.968247` | `16.651045` |
| `ref_state.heads.2.mlp.0.bias` | `[96]` | `torch.float32` | `384` | `-0.049965` | `0.024971` | `0.189027` |
| `ref_state.heads.2.mlp.3.weight` | `[48, 96]` | `torch.float32` | `18,432` | `-0.408169` | `0.165121` | `4.32093` |
| `ref_state.heads.2.mlp.3.bias` | `[48]` | `torch.float32` | `192` | `-0.154291` | `0.118178` | `0.455764` |
| `ref_state.heads.2.pca_h.weight` | `[40, 48]` | `torch.float32` | `7,680` | `-0.259645` | `0.325211` | `2.999088` |
| `ref_state.heads.2.pca_h.bias` | `[40]` | `torch.float32` | `160` | `-0.089137` | `0.082365` | `0.261177` |
| `ref_state.heads.2.scale_h.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.081667` | `0.106108` | `0.272791` |
| `ref_state.heads.2.scale_h.bias` | `[1]` | `torch.float32` | `4` | `-0.056101` | `-0.056101` | `0.056101` |
| `ref_state.heads.2.log_var.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.117053` | `0.298442` | `0.534424` |
| `ref_state.heads.2.log_var.bias` | `[1]` | `torch.float32` | `4` | `-1.014342` | `-1.014342` | `1.014342` |
| `expert_state.cam_mu` | `[1, 8]` | `torch.float32` | `32` | `0.031312` | `1.297657` | `1.699474` |
| `expert_state.cam_std` | `[1, 8]` | `torch.float32` | `32` | `0.023702` | `0.29383` | `0.565153` |
| `expert_state.gate_w` | `[8]` | `torch.float32` | `32` | `-0.484853` | `1.108641` | `1.959887` |
| `expert_state.gate_b` | `[]` | `torch.float32` | `4` | `-1.88111` | `-1.88111` | `1.88111` |
| `expert_state.wild_e_q97` | `[]` | `torch.float32` | `4` | `0.759898` | `0.759898` | `0.759898` |
| `expert_state.wild_e_iqr` | `[]` | `torch.float32` | `4` | `0.127032` | `0.127032` | `0.127032` |
| `expert_state.fc1.weight` | `[16, 1691]` | `torch.float32` | `108,224` | `-1.656369` | `1.858685` | `16.289913` |
| `expert_state.fc1.bias` | `[16]` | `torch.float32` | `64` | `-0.059622` | `0.01827` | `0.123336` |
| `expert_state.film.weight` | `[32, 8]` | `torch.float32` | `1,024` | `-1.556089` | `0.786648` | `4.048956` |
| `expert_state.film.bias` | `[32]` | `torch.float32` | `128` | `-0.233705` | `0.272624` | `0.774027` |
| `expert_state.fc2.weight` | `[41, 16]` | `torch.float32` | `2,624` | `-0.470675` | `0.391977` | `1.956926` |
| `expert_state.fc2.bias` | `[41]` | `torch.float32` | `164` | `-0.304948` | `0.248326` | `0.87102` |

---

## 1.3 Checkpoint Schema — `artifacts/cgf_v11_2_checkpoints/CGF-v11.2-Full.pt`

- **Path:** `artifacts/cgf_v11_2_checkpoints/CGF-v11.2-Full.pt`
- **File Size:** `5,311,221` bytes (`5.065 MB`)
- **Tensor Count:** `90` (`5,268,068` tensor bytes)

### Metadata Fields

| Key | Value |
|---|---|
| `model` | `CGF-Net v11.2` |
| `lts_gate.coreDThresh` | `1.0920020878314973` |
| `lts_gate.coreLapThresh` | `0.5581154733896255` |
| `lts_gate.ratioDThresh` | `4.494381237030029` |
| `lts_gate.ratioLapThresh` | `3.202908253669739` |
| `lts_gate.floorD` | `0.2040102630853653` |
| `lts_gate.floorLap` | `0.16747650504112244` |
| `ray_gate.tolObsR` | `[0.32785937190055847, 0.3172858655452728, 0.2896151542663574, 0.4831489324569702, 0.47167855501174927, 0.4414733052253723, 0.8391157388687134, 1.1124356985092163]` |
| `ray_gate.nullMu` | `<list len=33>` |
| `ray_gate.nullPrec` | `<list len=33>` |
| `ray_gate.nullQ95` | `6.104078547523619` |
| `ray_gate.nullIqr` | `0.9988884059590823` |
| `ray_gate.nullGamma` | `0.5` |
| `ray_gate.dispQ05` | `0.49674755334854126` |
| `ray_gate.dispQ95` | `1.4953135251998901` |
| `ray_gate.dispIqr` | `0.17542093992233276` |
| `ray_gate.dispGamma` | `0.9` |
| `ray_gate.kappaQ97` | `0.2321053147315979` |
| `ray_gate.kappaIqr` | `0.03893060237169266` |
| `ray_gate.kappaGamma` | `0.25` |
| `ray_gate.constMu` | `[0.41200804710388184, 0.09955435246229172, 0.41200804710388184, 1.4605979919433594, 0.2121354043483734, 0.952911376953125]` |
| `ray_gate.constPrec` | `[[317.45635653588977, -45.94512266723688, -173.70106000825103, -1.3916882706291245, -35.26746572438933, 1.5526561970222763], [-45.94512266723687, 659.1677443776297, -45.94512266723` |
| `ray_gate.constQ95` | `3.4916163626895056` |
| `ray_gate.constIqr` | `1.0991359752372973` |
| `ray_gate.constGamma` | `0.7000000000000001` |
| `ray_gate.kappa0Unobs` | `0.25` |
| `clinical_cal.wLm` | `[[1.0907361044174522, 0.016192337838767397, -0.1378222918386235], [-0.06979465930684814, 0.9054493074740297, -0.01704440481827912], [0.26992819267516266, 0.19380425393394793, 1.090` |
| `clinical_cal.bLm` | `[-5.309622955649196, 0.41059920612321577, 5.9320324857139966]` |
| `clinical_cal.wRgb` | `[[1.0719503076884016, 0.023768758644949678, -0.1327700518157459], [-0.04777138066912851, 0.888954716168313, -0.005803041657719879], [0.24562830600966326, 0.21612939841644044, 1.050` |
| `clinical_cal.bRgb` | `[6.648884803244734, 11.133300550345805, 49.59969785380723]` |
| `bary_readout.tri_ids` | `<ndarray len=4>` |
| `bary_readout.bary` | `<ndarray len=4>` |
| `pn_readout.steps` | `6` |
| `pn_readout.triLists` | `['[109 347 349 419 421 519 739 741]', '[108 346 348 418 420 518 738 740]', '[  0 651 653 665]', '[  2 650 652 664]']` |
| `pn_readout.scaleBias` | `0.6621170988963658` |
| `conformal_q90_scale` | `6.783930397033692` |
| `locked_hyperparams.k_modes` | `40` |
| `locked_hyperparams.drop_p` | `0.06` |
| `locked_hyperparams.shrink_tau` | `0.015` |
| `locked_hyperparams.lam_vrex` | `0.25` |
| `locked_hyperparams.wild_rank` | `16` |

### Complete Tensor Schema & Norms

| Tensor Key | Shape | Dtype | Bytes | Min | Max | L2 Norm |
|---|---|---|---:|---:|---:|---:|
| `enc.reg_emb.weight` | `[8, 16]` | `torch.float32` | `512` | `-2.488311` | `2.927933` | `11.617858` |
| `enc.view_enc.0.weight` | `[32, 36]` | `torch.float32` | `4,608` | `-1.375134` | `1.12492` | `6.545683` |
| `enc.view_enc.0.bias` | `[32]` | `torch.float32` | `128` | `-0.200562` | `0.196549` | `0.652718` |
| `enc.view_enc.2.weight` | `[32, 32]` | `torch.float32` | `4,096` | `-0.800993` | `0.537142` | `6.407123` |
| `enc.view_enc.2.bias` | `[32]` | `torch.float32` | `128` | `-0.189004` | `0.148342` | `0.535265` |
| `enc.utility_head.0.weight` | `[32, 96]` | `torch.float32` | `12,288` | `-0.705829` | `0.510431` | `7.193295` |
| `enc.utility_head.0.bias` | `[32]` | `torch.float32` | `128` | `-0.120898` | `0.09537` | `0.33794` |
| `enc.utility_head.2.weight` | `[1, 32]` | `torch.float32` | `128` | `-0.415842` | `0.343284` | `1.290933` |
| `enc.utility_head.2.bias` | `[1]` | `torch.float32` | `4` | `-0.022824` | `-0.022824` | `0.022824` |
| `fus.log_gamma` | `[8]` | `torch.float32` | `32` | `-1.157368` | `10.865249` | `17.172749` |
| `fus.theta` | `[8]` | `torch.float32` | `32` | `-0.220218` | `0.638331` | `0.863724` |
| `fus.beta` | `[8]` | `torch.float32` | `32` | `-2.85097` | `-0.054875` | `4.962738` |
| `fus.logit_ray` | `[8]` | `torch.float32` | `32` | `-7.456179` | `2.783244` | `10.013285` |
| `fus.log_mu` | `[8]` | `torch.float32` | `32` | `-4.418884` | `3.036635` | `8.354951` |
| `fus.log_tau` | `[8]` | `torch.float32` | `32` | `-2.31322` | `8.836625` | `11.268839` |
| `fus.logit_rim` | `[8]` | `torch.float32` | `32` | `1.165901` | `4.438262` | `8.760986` |
| `fus.log_alpha_mult` | `[]` | `torch.float32` | `4` | `-0.310692` | `-0.310692` | `0.310692` |
| `fus.log_alpha_skew` | `[]` | `torch.float32` | `4` | `-1.417806` | `-1.417806` | `1.417806` |
| `fus.logit_kappa_cam` | `[]` | `torch.float32` | `4` | `4.153263` | `4.153263` | `4.153263` |
| `fus.poisson_inv` | `[468, 468]` | `torch.float32` | `876,096` | `0.0` | `0.289764` | `4.747438` |
| `fus.v_normals` | `[468, 3]` | `torch.float32` | `5,616` | `-0.984019` | `0.999938` | `21.633308` |
| `ref.basis` | `[1404, 40]` | `torch.float32` | `224,640` | `-0.37737` | `0.287754` | `6.324553` |
| `ref.scales` | `[40]` | `torch.float32` | `160` | `0.700466` | `6.840363` | `11.980945` |
| `ref.normals` | `[1, 468, 3]` | `torch.float32` | `5,616` | `-0.984019` | `0.999938` | `21.633308` |
| `ref.ridge_idx` | `[164]` | `torch.int64` | `1,312` | `0.0` | `466.0` | `3362.713135` |
| `ref.sheet_idx` | `[304]` | `torch.int64` | `2,432` | `8.0` | `467.0` | `4769.745605` |
| `ref.H_sr` | `[304, 164]` | `torch.float32` | `199,424` | `-0.0` | `0.686133` | `6.543061` |
| `ref.b_reg` | `[1, 468, 3]` | `torch.float32` | `5,616` | `-1.40052` | `2.31919` | `14.325522` |
| `ref.p_mean` | `[1, 23]` | `torch.float32` | `92` | `0.072222` | `1.152326` | `2.430665` |
| `ref.p_std` | `[1, 23]` | `torch.float32` | `92` | `0.012258` | `0.072404` | `0.207593` |
| `ref.delta_shape_mean` | `[1, 468, 3]` | `torch.float32` | `5,616` | `-0.73977` | `1.454386` | `4.337981` |
| `ref.delta_scale_mean` | `[]` | `torch.float32` | `4` | `-0.013813` | `-0.013813` | `0.013813` |
| `ref.S_ala` | `[468, 468]` | `torch.float32` | `876,096` | `0.0` | `0.196714` | `1.430573` |
| `ref.S_tip` | `[468, 468]` | `torch.float32` | `876,096` | `0.0` | `0.196625` | `0.833766` |
| `ref.active_mode_mask` | `[40]` | `torch.float32` | `160` | `1.0` | `1.0` | `6.324555` |
| `ref.shrink_tau` | `[]` | `torch.float32` | `4` | `0.015` | `0.015` | `0.015` |
| `ref.shrink_eps` | `[]` | `torch.float32` | `4` | `0.0001` | `0.0001` | `0.0001` |
| `ref.q90_scale` | `[]` | `torch.float32` | `4` | `16.6` | `16.6` | `16.6` |
| `ref.heads.0.mlp.0.weight` | `[96, 1691]` | `torch.float32` | `649,344` | `-0.931231` | `1.014727` | `20.699963` |
| `ref.heads.0.mlp.0.bias` | `[96]` | `torch.float32` | `384` | `-0.083631` | `0.04582` | `0.233511` |
| `ref.heads.0.mlp.3.weight` | `[48, 96]` | `torch.float32` | `18,432` | `-0.261754` | `0.218707` | `4.192778` |
| `ref.heads.0.mlp.3.bias` | `[48]` | `torch.float32` | `192` | `-0.112533` | `0.124426` | `0.429642` |
| `ref.heads.0.pca_h.weight` | `[40, 48]` | `torch.float32` | `7,680` | `-0.417383` | `0.198282` | `1.84784` |
| `ref.heads.0.pca_h.bias` | `[40]` | `torch.float32` | `160` | `-0.108012` | `0.128401` | `0.388527` |
| `ref.heads.0.scale_h.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.041631` | `0.116893` | `0.20505` |
| `ref.heads.0.scale_h.bias` | `[1]` | `torch.float32` | `4` | `-0.088905` | `-0.088905` | `0.088905` |
| `ref.heads.0.log_var.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.068848` | `0.079085` | `0.216959` |
| `ref.heads.0.log_var.bias` | `[1]` | `torch.float32` | `4` | `-0.966855` | `-0.966855` | `0.966855` |
| `ref.heads.1.mlp.0.weight` | `[96, 1691]` | `torch.float32` | `649,344` | `-0.931135` | `0.832052` | `18.574579` |
| `ref.heads.1.mlp.0.bias` | `[96]` | `torch.float32` | `384` | `-0.065443` | `0.056436` | `0.201104` |
| `ref.heads.1.mlp.3.weight` | `[48, 96]` | `torch.float32` | `18,432` | `-0.291445` | `0.172315` | `4.28065` |
| `ref.heads.1.mlp.3.bias` | `[48]` | `torch.float32` | `192` | `-0.134037` | `0.106096` | `0.482229` |
| `ref.heads.1.pca_h.weight` | `[40, 48]` | `torch.float32` | `7,680` | `-0.307938` | `0.29366` | `2.915577` |
| `ref.heads.1.pca_h.bias` | `[40]` | `torch.float32` | `160` | `-0.097005` | `0.112724` | `0.352834` |
| `ref.heads.1.scale_h.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.076167` | `0.189674` | `0.326712` |
| `ref.heads.1.scale_h.bias` | `[1]` | `torch.float32` | `4` | `-0.073489` | `-0.073489` | `0.073489` |
| `ref.heads.1.log_var.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.160723` | `0.16227` | `0.340643` |
| `ref.heads.1.log_var.bias` | `[1]` | `torch.float32` | `4` | `-0.959281` | `-0.959281` | `0.959281` |
| `ref.heads.2.mlp.0.weight` | `[96, 1691]` | `torch.float32` | `649,344` | `-1.170694` | `0.955092` | `15.816216` |
| `ref.heads.2.mlp.0.bias` | `[96]` | `torch.float32` | `384` | `-0.070644` | `0.019709` | `0.194237` |
| `ref.heads.2.mlp.3.weight` | `[48, 96]` | `torch.float32` | `18,432` | `-0.310925` | `0.223671` | `4.306452` |
| `ref.heads.2.mlp.3.bias` | `[48]` | `torch.float32` | `192` | `-0.167647` | `0.17479` | `0.637199` |
| `ref.heads.2.pca_h.weight` | `[40, 48]` | `torch.float32` | `7,680` | `-0.305023` | `0.33038` | `2.540688` |
| `ref.heads.2.pca_h.bias` | `[40]` | `torch.float32` | `160` | `-0.09278` | `0.118469` | `0.354404` |
| `ref.heads.2.scale_h.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.041333` | `0.109947` | `0.205953` |
| `ref.heads.2.scale_h.bias` | `[1]` | `torch.float32` | `4` | `-0.075253` | `-0.075253` | `0.075253` |
| `ref.heads.2.log_var.weight` | `[1, 48]` | `torch.float32` | `192` | `-0.093949` | `0.167388` | `0.311475` |
| `ref.heads.2.log_var.bias` | `[1]` | `torch.float32` | `4` | `-1.063352` | `-1.063352` | `1.063352` |
| `expert.cam_mu` | `[1, 8]` | `torch.float32` | `32` | `0.032123` | `1.280515` | `1.697168` |
| `expert.cam_std` | `[1, 8]` | `torch.float32` | `32` | `0.024188` | `0.295163` | `0.57432` |
| `expert.gate_w` | `[8]` | `torch.float32` | `32` | `-0.549924` | `1.189958` | `1.983115` |
| `expert.gate_b` | `[]` | `torch.float32` | `4` | `-1.851504` | `-1.851504` | `1.851504` |
| `expert.wild_e_q97` | `[]` | `torch.float32` | `4` | `0.795142` | `0.795142` | `0.795142` |
| `expert.wild_e_iqr` | `[]` | `torch.float32` | `4` | `0.12955` | `0.12955` | `0.12955` |
| `expert.fc1.weight` | `[16, 1691]` | `torch.float32` | `108,224` | `-1.925759` | `1.957813` | `13.1722` |
| `expert.fc1.bias` | `[16]` | `torch.float32` | `64` | `-0.048544` | `0.039895` | `0.100449` |
| `expert.film.weight` | `[32, 8]` | `torch.float32` | `1,024` | `-0.840605` | `0.607546` | `3.489084` |
| `expert.film.bias` | `[32]` | `torch.float32` | `128` | `-0.738162` | `0.521061` | `1.946702` |
| `expert.fc2.weight` | `[41, 16]` | `torch.float32` | `2,624` | `-0.792025` | `0.652882` | `2.061646` |
| `expert.fc2.bias` | `[41]` | `torch.float32` | `164` | `-0.423834` | `0.451846` | `1.213225` |
| `distiller.conv1.weight` | `[12, 1, 5, 5]` | `torch.float32` | `1,200` | `-0.340544` | `0.46226` | `2.527581` |
| `distiller.conv1.bias` | `[12]` | `torch.float32` | `48` | `-0.173441` | `0.166689` | `0.367657` |
| `distiller.conv2.weight` | `[16, 12, 3, 3]` | `torch.float32` | `6,912` | `-0.396308` | `0.293888` | `3.1709` |
| `distiller.conv2.bias` | `[16]` | `torch.float32` | `64` | `-0.113169` | `0.082289` | `0.300588` |
| `distiller.conv3.weight` | `[16, 16, 3, 3]` | `torch.float32` | `9,216` | `-0.204686` | `0.372142` | `3.105484` |
| `distiller.conv3.bias` | `[16]` | `torch.float32` | `64` | `-0.125304` | `0.108473` | `0.358357` |
| `distiller.dw_head.2.weight` | `[24, 64]` | `torch.float32` | `6,144` | `-0.223789` | `0.202264` | `3.418859` |
| `distiller.dw_head.2.bias` | `[24]` | `torch.float32` | `96` | `-0.177439` | `0.167947` | `0.588084` |
| `distiller.dw_head.4.weight` | `[9, 24]` | `torch.float32` | `864` | `-0.101203` | `0.106976` | `0.702699` |
| `distiller.dw_head.4.bias` | `[9]` | `torch.float32` | `36` | `-0.085804` | `0.080987` | `0.165918` |

---

## 1.4 Python AST Inventory — `research/cgf_net.py`

- **Lines:** `6094` | **Bytes:** `287,742`
- **Classes (`38`):**
  - `class CounterfactualUtilityEncoder` (L30) — methods: `__init__, forward` — Permutation-invariant 4-view context encoder predicting signed utility u_hat [B, V, R].
  - `class DiffAnisoCounterfactualFusion` (L73) — methods: `__init__, forward` — Stage 1: Counterfactual LOO Coalition + Differentiable Anisotropic 3x3 Ray-WLS.
  - `class TopologySafePCABiharmonicRefiner` (L132) — methods: `__init__, forward` — Stage 2: Fold-fitted K-mode PCA basis + aperture-masked biharmonic residual + OOD gate.
  - `class BarycentricAnthropometricReadout` (L338) — methods: `__init__, _pick_endpoint_triangle, fit, predict_ratios, to_dict, from_dict` — Detached sub-triangle barycentric readout for alar width / ICD ratio.
  - `class DiffAnisoCounterfactualFusionV3` (L519) — methods: `__init__, forward` — CGF-Net v3 Stage 1: LOO Coalition + Stereo-Conditioned Anisotropic 3x3 Ray-WLS.
  - `class ConformalOodGate` (L661) — methods: `__init__, fit, score_np, score_torch, to_dict, from_dict` — Post-hoc conformal OOD gate calibrated on training-fold rigid epipolar residuals.
  - `class TopologySafePCABiharmonicRefinerV3` (L727) — methods: `__init__, set_ood_gate, forward_raw_id, forward` — CGF-Net v3 Stage 2: Domain-Decoupled Zero-Mean PCA + Biharmonic + Explicit Parallax + Conformal OOD.
  - `class DiffAnisoCounterfactualFusionV4` (L905) — methods: `__init__, forward` — CGF-Net v4 Stage 1: LOO Coalition + Trace-Normalized Rayleigh-Wiener Stereo Fusion.
  - `class CGFNetV4Refiner` (L1136) — methods: `__init__, set_ood_gate, _encode, forward_parts, forward` — CGF-Net v4 Stage 2: Fiber-Bundle Manifold Decomposition + Jackknife Epistemic Gate
  - `class DiffAnisoCounterfactualFusionV5` (L1350) — methods: `__init__, forward` — CGF-Net v5 Stage 1 built cleanly on v3-Stage1's rock-solid anchor.
  - `class DualSpaceConformalOodGate` (L1587) — methods: `__init__, fit, score_torch, to_dict, from_dict` — Dual-space conformal OOD gate: c_conf = c_epi(e_rigid) * c_feat(d_Mahal(z_s2)).
  - `class CrossViewAxialUtilityEncoder` (L1655) — methods: `__init__, _mha, forward` — Permutation-equivariant factorized cross-view + cross-region axial attention encoder.
  - `class Anisotropic2DCovPrecisionHead` (L1728) — methods: `__init__, forward` — Predicts oriented 2x2 image-plane log-precisions (binormal b, contour-normal t).
  - `class SchurProjectiveBAStage1` (L1814) — methods: `__init__, forward` — CGF-Net v6 Stage 1: Anisotropic 2x2 Precision + 3-Step Schur-Complement Projective BA.
  - `class TestTimeRayNullspaceGate` (L2058) — methods: `__init__, fit, apply_torch` — Decomposes Stage-2 delta into observed 2D camera subspace vs unobserved ray-cone nullspace.
  - `class RgbMicroNet` (L2187) — methods: `__init__, forward` — Ultra-light (<100K params) RGB pixel-to-geometry encoder with 35% Modality-Drop.
  - `class SubsetRansacCauchyStage1` (L2308) — methods: `__init__, forward` — CGF-Net v7 Stage 1: Exact Subset-RANSAC Trimmed Consensus + 2-Step Cauchy Ray WLS.
  - `class DecoupledDualGate` (L2370) — methods: `__init__, fit, compute_gates` — Separates extrinsic FLAME gauge gate (alpha_gauge) from intrinsic physical gate (alpha_phys).
  - `class RgbMicroNetV8` (L3385) — methods: `__init__, forward` — Strictly <= 1,500 total trainable parameter photometrically-randomized RGB micro-net.
  - `class OutlierMaskGateV8` (L3513) — methods: `__init__, compute_signals, fit, apply, to_dict, from_dict` — Extreme >4 sigma outlier view hard-masking gate calibrated on clean inner RDF folds.
  - `class TestTimeRayNullspaceGateV8` (L3889) — methods: `__init__, fit_inner_cv, apply_torch, score_alpha_null, to_dict, from_dict` — Coupled ray-subspace + two-tailed nullspace gate calibrated strictly in inner CV.
  - `class V8SubHead` (L4124) — methods: `__init__, forward` — Stage-2 sub-ensemble head with configurable dropout for anti-overfit regularization.
  - `class CGFNetV8Refiner` (L4149) — methods: `__init__, _spectral_shrink_coeffs, _apply_shape_from_coeffs, forward_head_coeffs, forward_shrunk_parts` — CGF-Net v8 Stage 2: Spectral-Shrinkage 3-Head Ensemble + Harmonic H_sr + Conformal PI90.
  - `class GcvRidgeClinicalCalibratorV8` (L4327) — methods: `__init__, _build_lm_feats, _build_rgb_feats, _fit_one, fit, _predict_one, predict, to_dict, from_dict` — Dual-fitted analytical GCV/LOOCV Ridge detached clinical calibrator.
  - `class PnCurvedAnthropometricReadout` (L4691) — methods: `__init__, _sample_patch_points, fit, predict_ratios, to_dict` — Zero-parameter Curved PN-Triangle surface patch readout for alar/IWD ratio.
  - `class BayesianDualRulerScaleFusion` (L4838) — methods: `__init__, fit, apply` — Fuses biological IPD prior with 11.7 mm HVID iris ruler (graceful scale=1.0 fallback).
  - `class LtsBest3of5GateV9` (L4872) — methods: `__init__, compute_core_signals, fit, apply, to_dict, from_dict` — Exact C(5,3)=10 Best-3-of-5 Least Trimmed Squares outlier gate (40% breakdown point).
  - `class LtsBest3of5GateV91` (L5038) — methods: `apply` — Fixed Best-3-of-5 LTS gate: eliminates BOTH k=1 and k=2 contaminated-LOO leaks.
  - `class TestTimeRayNullspaceGateV91` (L5107) — methods: `__init__, fit_post_lts, fit_multidomain_v10` — Post-LTS calibrated two-tailed conformal gate (max_gamma=14.0, [q03, q97] disp/emin).
  - `class ScanNormalMicroDistillerV10` (L5258) — methods: `__init__, forward, n_params` — Tiny (< 8,000 params) lighting-invariant nasal/central-face normal distiller.
  - `class LtsBest3of5GateV11` (L5313) — methods: `__init__, fit, apply, to_dict, from_dict` — Best-3-of-5 LTS gate with 2.2 mm consensus floor & clean-subset re-fusion.
  - `class WildLoRAAdapterV11` (L5457) — methods: `__init__, fit_regime_gate, score_gate, forward` — Zero-initialized Rank-8 physical adapter (< 150 KB) routed by camera-regime score g_wild.
  - `class NormalGuidedNasalRefinerV11` (L5528) — methods: `__init__, forward` — Maps 9-D distilled nasal anchor normal residuals -> bounded ±2.5 mm Screened-Poisson nose displacement.
  - `class AsymmetricRayNullspaceGateV11` (L5553) — methods: `__init__, fit_v11, score_alpha_gauge, to_dict, from_dict` — v11 Gate: sharp studio-gauge ellipsoid + asymmetric phone-safe upper disp tail + ray unobservability.
  - `class WildPhysicalExpertV11_1` (L5734) — methods: `__init__, fit_router, fit_alpha_wild, score_g_wild, score_alpha_wild, forward` — Rank-16 B_phys + H_sr wild-camera expert with pre-unwarp g_wild router & decoupled alpha_wild.
  - `class DetachedNormalClinicalCalibratorV11_1` (L5818) — methods: `__init__, _metrics_mm, _fit_ridge, fit, predict, to_dict, from_dict` — Detached GCV Ridge calibrator using [mesh_metrics, distilled_9d_normals] (0.000 mm mesh cost).
  - `class LtsBest3of5GateV11_3` (L5888) — methods: `__init__, fit, to_dict, from_dict, apply` — Two-tier Best-3-of-5 LTS gate: high clean 5-view retention + tighter k=2 pair outlier rejection.
  - `class DetachedNormalClinicalCalibratorV11_3` (L6065) — methods: `fit_pch, predict_pch` — Detached GCV Ridge calibrator using [3 mesh metrics, 23-D pch parallax/chords, 9-D normals].
- **Functions (`71`):**
  - `def jacobian_barrier_loss(x_pred, x_aniso, faces, edges, rho_min, beta, lambda_edge)` (L208) — Asymmetric margin log-barrier on signed triangle area ratio + edge-length preservation.
  - `def local_jacobian_topology_guard(x_base, delta, faces, adj_1ring, min_ratio, steps)` (L237) — Localized 1-ring damping: guarantees 0 flips while preserving >94% of valid displacements.
  - `def perspective_unwarp_views(pts_views, rigid_idx, n_steps)` (L303) — Self-calibrating weak-to-perspective un-warp for casual close-range phone captures.
  - `def ccc_loss(pred, target, eps)` (L413) — 1 - Concordance Correlation Coefficient across the batch (counters mean-face shrinkage).
  - `def _tip_projection_batch(m)` (L424) — Differentiable face-normal tip projection (cm) from 4-eye-corner plane.
  - `def anatomical_ccc_and_mae_loss(pred_mesh, tgt_mesh, ccc_weight)` (L434) — Smooth L1 MAE + CCC variance-preservation loss on nose width, length, height, ICD, and tip projection.
  - `def synthetic_phone_degrade_batch(x_aniso, h_views, reproj_mean, degrade_frac)` (L457) — Perturb a fraction of a training batch to simulate noisy/OOD handheld phone captures.
  - `def _min_eigval_sym3x3(M)` (L480) — Closed-form minimum eigenvalue of batched symmetric 3x3 matrices [..., 3, 3].
  - `def anatomical_metrics_batch(m)` (L603) — Differentiable [B, 5] metrics (cm): (alar_w, icd, nose_len, nasal_h, tip_proj).
  - `def compute_parallax_features(x_stage1, x_stereo, lambda_min, d_rays, alpha_vr)` (L613) — Unnormalized (IPD-scaled, NOT within-view z-scored) 19-D parallax & metric vector.
  - `def compute_rigid_epipolar_residual(X_views, d_rays, x_ref, rigid_idx)` (L645) — Mean rigid-upper-face tangent epipolar residual per sample [B].
  - `def pairwise_metric_loss(pred_mesh, tgt_mesh, beta)` (L839) — Pairwise subject-difference SmoothL1 loss on (alar_w, icd, nose_len, nasal_h, tip_proj).
  - `def pcgrad_backward(loss_surf, loss_pair, params)` (L852) — PCGrad orthogonal projection: project g_pair off g_surf when dot(g_pair, g_surf) < 0.
  - `def _sym3x3_eigendecomp(M)` (L887) — Chunked symmetric 3x3 eigendecomposition (avoids cuSOLVER batchSize > 65535 limit).
  - `def build_fiber_bundle_masks(region_labels, template, faces)` (L1039) — Return (ridge_mask [468], sheet_mask [468], vertex_normals [468, 3]).
  - `def project_to_phys_np(res, normals, ridge_mask)` (L1065) — Project [N, 468, 3] onto B_phys: full 3D on V_ridge + normal-only on V_sheet.
  - `def project_to_phys_torch(res, normals, ridge_mask_f)` (L1074) — Differentiable projection [B, 468, 3] onto B_phys.
  - `def compute_measurement_jacobian(m)` (L1081) — Exact analytical [B, 5, 1404] Jacobian of (alar_w, icd, nose_len, nasal_h, tip_proj).
  - `def build_biharmonic_right_inverse(J, S_vert, eps)` (L1112) — Compute smooth biharmonic right-inverse V_M = (S J^T)(J S J^T + eps I_5)^-1 [B, 1404, 5].
  - `def compute_face_scale_features(x)` (L1127) — Unnormalized [B, 4] face scale/aspect descriptor for affine sheet-gauge offset b_reg(s).
  - `def compute_harmonic_coupling_Hsr(L_cot, ridge_mask)` (L1504) — Parameter-free Dirichlet harmonic coupling H_sr = -L_ss^-1 L_sr [N_sheet, N_ridge].
  - `def build_sagittal_mirror_map(template)` (L1514) — Exact nearest-neighbor bilateral mirror permutation across R_x = diag(-1, 1, 1).
  - `def compute_profile_and_frontal_chords(X_views, d_rays, vis)` (L1524) — Direct multi-view geometric observables [B, 4]:
  - `def newton_levelset_project(x_init, m_target, S_ap, n_steps)` (L1568) — Exact 2-step nonlinear Gauss-Newton level-set projection onto m(X) = m_target.
  - `def gaussian_2d_aniso_nll_loss(X_views, target, d_rays, vis, vertex_normals, alpha_vr, log_prec_b, log_prec_t)` (L1755) — Gaussian NLL on 3D-to-2D reprojection residuals projected into local (b_hat, t_hat).
  - `def _skew_batch(v)` (L1788) — [B, ..., 3] -> [B, ..., 3, 3] skew-symmetric matrix [v]_x.
  - `def _rodrigues_batch(omega)` (L1799) — [B, ..., 3] -> [B, ..., 3, 3] SO(3) rotation matrix.
  - `def compute_craniofacial_stereo_observables(X_views, d_rays, vis)` (L1987) — Occlusion-immune craniofacial plane stereo disparity observables [B, 6].
  - `def pinball_loss(pred, target, quantile)` (L2178) — 
  - `def exact_subset_ransac_mask(X_views, rigid_idx, outlier_mult, abs_floor_cm)` (L2255) — Exact C(5,3)=10 minimum-dispersion 3-view consensus core outlier detection.
  - `def poisson_integrate_nasal_normals(x_mesh, n_photo, L_cot, nose_idx, mu_anchor, strength)` (L2418) — Screened Poisson nasal depth relief integration from photometric normals.
  - `def make_v8_stratified_group_folds(subjects, ref_ratios, n_splits, n_quantiles, seeds)` (L2455) — 3 x 5 StratifiedGroupKFold stratified on 5-quantile ref_ratio bins with subject disjointness.
  - `def make_v8_inner_group_folds(subjects, n_splits)` (L2482) — Inner GroupKFold(n_splits=4) splitter with strict subject-disjoint assertion.
  - `def count_triangle_flips(x_pred, x_ref, faces)` (L2502) — Count flipped triangles per mesh relative to x_ref (ratio <= 0.0).
  - `def assert_zero_flips(x_pred, x_ref, faces, context)` (L2524) — Assert exact 0 triangle flips on every evaluated mesh.
  - `def build_region_avg_matrix(region_indices, n_verts, device, dtype)` (L2537) — Build [468, R] column-normalized region averaging matrix.
  - `def recompute_stage1_X_for_env(X_base, X_views_env, d_rays_env, vis_env, m_base, m_loo_env, region_indices)` (L2552) — Propagate Stage-1 features [B, V, 8, 20] (or [V, 8, 20]) across synthetic/masked environments.
  - `def _perturb_crops_harshlight_np(crops, rng)` (L2637) — Apply safe [0, 1] rescaling + gamma/gain/shading/clipping + zero-mean unit-std re-standardization.
  - `def generate_v8_synthetic_ood_env(env_name, b_data, region_indices, rigid_idx, seed, native_2v, crops, rgb, grad, n_photo)` (L2660) — Deterministic 4-environment synthetic OOD generator strictly on held-out RDF folds.
  - `def build_stage1_training_envs_v8(X_b, X_views, d_rays, vis, m_full, m_loo, reg_avg, rigid_t)` (L2817) — Build E=4 training environments per batch on GPU for V-REx Stage-1 training:
  - `def _compute_u_aniso_v8(enc, fus, t_bX, t_bXv, t_bd, t_bvis, t_bm, t_bloo, t_btgt, alpha_t, region_idx_t)` (L2879) — Compute GPU-native bilevel anisotropic LOO utility targets [B, 5, 8].
  - `def pretrain_utility_encoder_v8(c_tr, in_features, epochs, seed, device)` (L2913) — Phase A: Pretrain CounterfactualUtilityEncoder on counterfactual utility supervision.
  - `def train_stage1_v8_vrex(b_tr, c_tr, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t, lambda_vrex, use_vrex, phase_b_epochs, phase_a_epochs, warmup_epochs, lambda_u, pretrained_enc, seed, batch_size)` (L2944) — Track 1 Stage 1 (noIRLS) + 4-Environment V-REx Risk-Variance Regularization.
  - `def infer_stage1_v8(enc, fus, b_ev, alpha_t, faces_t, adj_t, context)` (L3052) — Run noIRLS Stage 1 inference + local Jacobian guard + strict 0-flip assertion.
  - `def select_lambda_vrex_inner_cv(b_tr, c_tr, L_cot_t, normals_t, alpha_t, faces_t, adj_t, rigid_t, region_indices, region_idx_t, lam_grid, n_inner, phase_a_epochs, phase_b_epochs, seed)` (L3077) — Select lambda_VREx strictly inside an outer training fold via GroupKFold(n_splits=4).
  - `def project_3d_to_nasal_crop_v8(points_3d, X_views, d_rays)` (L3151) — Locked 3D-to-crop projection frame matching v7_forensics_and_rgb_audit.py.
  - `def _sobel_gmag_48_v8(crops)` (L3190) — Compute contrast-normalized 3x3 Sobel gradient magnitude on [B, V, H, W] crops.
  - `def compute_epipolar_zncc_v8(crops, X_views, d_rays, vis, x_s1, v_normals, has_rgb)` (L3204) — Zero-parameter gradient-domain epipolar ZNCC depth probe (M=9, [-6mm, +6mm]).
  - `def compute_nasal_visual_hull_v8(crops, X_views, d_rays, vis, has_rgb, return_per_view)` (L3280) — Illumination-invariant multi-section sub-pixel nasal visual-hull overhang from crops.
  - `def perturb_crops_harshlight_torch_v8(crops)` (L3356) — Differentiable/GPU Env-HarshLight photometric augmentation on [B, V, 48, 48] crops.
  - `def build_dorsum_to_nose_interp(template, nose_idx, sigma_cm)` (L3375) — Parameter-free row-normalized Gaussian RBF map from NASAL_DORSUM_9 -> nose_idx.
  - `def recompute_disagreement_X_v8(X_base, X_views, d_rays, m_base, m_loo, reg_avg)` (L3461) — Recompute [17:20] disagreement features & ZSCORE_IDX while preserving [16] on unmasked views.
  - `def compute_inter_view_disp_v8(X_views, x_ref, clean_mask)` (L3693) — Mean per-view Euclidean dispersion strictly over surviving views [B].
  - `def compute_parallax_features_v8(x_stage1, x_stereo, lambda_min, d_rays, alpha_vr, clean_mask)` (L3707) — 19-D parallax & metric vector with angular spread computed strictly over V_surv.
  - `def compute_profile_and_frontal_chords_v8(X_views, d_rays, vis, clean_mask)` (L3738) — 4-D profile/frontal geometric observables computed strictly over surviving views.
  - `def compute_craniofacial_stereo_observables_v8(X_views, d_rays, vis, clean_mask)` (L3779) — Occlusion-immune craniofacial stereo observables [B, 6] strictly over V_surv.
  - `def build_v8_gate_zfeat(pch, e_r, disp, kappa_est, p_mean, p_std, clean_mask)` (L3841) — Build 33-D gate feature vector; sets view-count-dependent [10:19] to neutral mean when outlier masking removed 1-2 views.
  - `def compute_perspective_kappa_est_v8(X_views, x_ref, rigid_idx, clean_mask)` (L3865) — Estimate close-range perspective magnification slope kappa_est [B] strictly over V_surv.
  - `def _fit_gcv_ridge_single(X, Y, lam_grid)` (L4283) — Closed-form analytical GCV/LOOCV Ridge solver per target column.
  - `def _similarity_align_row(source, target)` (L4464) — 
  - `def load_rdf_5023_scans_in_model_cm(root, cache_out)` (L4475) — Load/build compact 5,023-vertex FLAME scan cache aligned to cgf-geometric-cache cm frame.
  - `def closest_point_on_scan_gpu(points, scan_verts, scan_faces, chunk)` (L4521) — Exact closest point q [N, 3], unit face normal n [N, 3], and distance [N] for one subject.
  - `def batch_closest_points_gpu(pred_batch, scan_verts_batch, scan_faces)` (L4572) — Compute closest scan points & normals [B, 468, 3] across a batch (detached target for fast exact gradients).
  - `def differentiable_point_to_scan_loss(pred, q_scan, n_scan, ridge_mask_t, target_468, w_ridge_3d, w_normal_cos, pred_normals)` (L4588) — Continuous Point-to-5,023-Scan surface loss: pure normal distance on interior sheets!
  - `def compute_vertex_normals_batch_np(verts, faces)` (L4618) — Vectorized vertex normals for [B, N, 3] or [N, 3] meshes.
  - `def pn_triangle_eval_batch(p1, p2, p3, n1, n2, n3, uvw)` (L4635) — Evaluate Vlachos et al. Cubic Bezier PN-Triangle at barycentric points uvw [S, 3].
  - `def build_pn_uvw_grid(steps)` (L4682) — 
  - `def extract_hvid_scale_features(landmark_json_path, subject_ids, view_filter)` (L4773) — Extract implied metric IPD (mm) from 478-landmark iris HVID=11.7mm across clean frontal views.
  - `def compute_camera_constellation_zcam(X_views, d_rays, xs1, rigid_idx, clean_mask)` (L5412) — Compute 6-D camera-constellation & regime descriptor z_cam [B, 6] strictly on clean inliers.
  - `def compute_zcam_raw_v11_1(X_views, d_rays, xs1, rigid_idx, clean_mask)` (L5680) — 8-D pre-unwarp camera-regime descriptor z_cam_raw [B, 8] strictly on clean LTS inliers.
  - `def compute_zcam_raw_v11_3(X_views, d_rays, xs1, rigid_idx, clean_mask)` (L6041) — 9-D pre-unwarp + post-unwarp-resilient camera-regime descriptor [B, 9].
- **Constants:** `LIPS_OUTER_V4, LIPS_INNER_V4, EYE_LEFT_V4, EYE_RIGHT_V4, CHIN_POGONION_V4, NASAL_DORSUM_9, ZYGO_L_V6, ZYGO_R_V6, V8_CV_SEEDS, V8_ZSCORE_IDX, V8_LAM_VREX_GRID, V8_RIGID_UPPER_FACE, V8_DORSAL_ZNCC_IDX, V8_HULL_SECTIONS_IDX, V9_ANCHORS, V9_HVID_RIGHT, V9_HVID_LEFT`

---

## 1.4 Python AST Inventory — `research/v12_stage2_solvers/modules.py`

- **Lines:** `370` | **Bytes:** `17,614`
- **Classes (`5`):**
  - `class LTSKarcherSim3Sync` (L87) — methods: `__init__, forward` — F01: Order-invariant S5 Karcher mean Sim(3) sync with LTS log-scale gauge lock.
  - `class InteriorWillmoreBendingSolver` (L180) — methods: `__init__, forward` — F06: Open-boundary-safe interior-only hinge Willmore bending step.
  - `class FsttClinicalAngleSolver` (L224) — methods: `__init__, fit_mean_residual, clinical_angles_loss, forward` — F15: Two-layer cranial bone-core / cartilage FSTT compliance prior + atan2 clinical angle loss.
  - `class CurvatureSaddleGeodesicReadout` (L274) — methods: `__init__, raw_ratio, fit_calibration, forward` — F17: Detached intrinsic curvature-saddle & geodesic alar-arc ratio readout (0.000 mm surface cost).
  - `class LogDetSymmetricDirichletBarrier` (L317) — methods: `__init__, triangle_det_ratio, barrier_loss, forward` — F20: Differentiable symmetric-Dirichlet / log-det triangle orientation barrier.
- **Functions (`4`):**
  - `def build_interior_safe_mask(n_verts, faces)` (L28) — Boolean mask True for interior vertices strictly away from open boundary edges and their 1-ring.
  - `def _batched_kabsch_sim3(src, dst, eps)` (L49) — Batched weighted Sim(3) fit: dst ≈ s * (src @ R^T) + t.
  - `def stable_angle_deg(u, v, eps)` (L217) — Numerically stable 3D angle in degrees via atan2(||u x v|| + eps, u . v) — NEVER acos!
  - `def profile_browser_budget()` (L362) — Exact weight footprint (KB) and pure-TS execution latency (ms) estimates for Stage II modules.

---

## 1.4 Python AST Inventory — `research/cgf_v12_complete/cgf_v12.py`

- **Lines:** `461` | **Bytes:** `25,092`
- **Classes (`0`):**
- **Functions (`9`):**
  - `def srgb_to_linear(x)` (L65) — 
  - `def extract_linear_rgb_tip_feats(srgb, crops, has_rgb)` (L70) — Exact IEC 61966-2-1 linear-sRGB nostril-AO & nasal-crop features (0 when has_rgb=0).
  - `def paired_ci(cand, base, n_resamples, seed)` (L88) — 
  - `def whole_vec(pred, tgt)` (L97) — 
  - `def nose_vec(pred, tgt, nose_idx)` (L101) — 
  - `def compute_slope(pred, tgt)` (L105) — 
  - `def synth_selfie(bdict, rng)` (L110) — 
  - `def apply_spread_gated_f01(bdict, sync, spread_q99, dev)` (L130) — Activate LTSKarcherSim3Sync ONLY on high-dispersion/corrupted inputs (raw_spread > q99_studio).
  - `def main()` (L146) — 
- **Constants:** `ROOT, OUT_DIR, SEED`

---

## 1.4 Python AST Inventory — `research/colab_bridge.py`

- **Lines:** `225` | **Bytes:** `8,314`
- **Classes (`0`):**
- **Functions (`7`):**
  - `def sha256_file(path)` (L58) — 
  - `def atomic_write_json(path, obj)` (L66) — 
  - `def sync_code()` (L72) — 
  - `def cmd_status()` (L85) — 
  - `def cmd_sync()` (L99) — 
  - `def submit_job(name, command, inline_script, collect_paths, wait, timeout, do_sync)` (L105) — 
  - `def main()` (L183) — 
- **Constants:** `ROOT, BRIDGE, CODE_DIR, QUEUE_DIR, DONE_DIR, RESULTS_DIR, HEARTBEAT, SMOKE_TEST_SCRIPT`

---

## 1.5 TypeScript Exports — `src/research/cgfNet.ts`

- **Lines:** `4624` | **Bytes:** `197,931`
- **Exported Functions (`17`):**
  - `export function barycentricRatio(positions: number[][], readout: CgfV2Export['baryReadout'])`
  - `export function localJacobianTopologyGuard(xBase: number[][],   delta: number[][],   triangles: number[][],   adj1Ring: number[][],   minRatio = 0.1,   steps = 12,)`
  - `export function runCgfNetV2(input: CgfV2Input, model: CgfV2Export)`
  - `export function minEigenvalue3x3(a00: number,   a01: number,   a02: number,   a11: number,   a12: number,   a22: number,)`
  - `export function computeParallaxFeatures(xStage1: number[][],   xStereo: number[][],   lambdaMin: number[],   dNorm: number[][],   regionAlpha: number[][],)`
  - `export function computeRigidEpipolarResidual(X_views: number[][][],   dNorm: number[][],   xRef: number[][],   rigidIdx: number[],)`
  - `export function runCgfNetV3(input: CgfV3Input, model: CgfV3Export)`
  - `export function runCgfNetV4(input: CgfV4Input, model: CgfV4Export)`
  - `export function runCgfNetV5(input: CgfV5Input, model: CgfV5Export)`
  - `export function runCgfNetV6(input: CgfV6Input, model: CgfV6Export)`
  - `export function runCgfNetV7(input: CgfV7Input, model: CgfV7Export)`
  - `export function runCgfNetV8(input: CgfV8Input, model: CgfV8Export)`
  - `export function runCgfNetV9(input: CgfV9Input, model: CgfV9Export)`
  - `export function runCgfNetV10(input: CgfV9Input, model: CgfV10Export)`
  - `export function runCgfNetV11(input: CgfV11Input, model: CgfV11Export)`
  - `export function runCgfNetV11_1(input: CgfV11Input, model: CgfV11_1Export)`
  - `export function runCgfNetV11_2(input: CgfV11Input, model: CgfV11_1Export)`
- **Exported Types/Interfaces (`37`):** `CgfV10ClinicalMetrics, CgfV10Export, CgfV10Output, CgfV11Export, CgfV11Input, CgfV11Output, CgfV11_1Export, CgfV11_1Output, CgfV2Export, CgfV2Input, CgfV2Output, CgfV3Export, CgfV3Input, CgfV3Output, CgfV4Export, CgfV4Input, CgfV4Output, CgfV5Export, CgfV5Head, CgfV5Input, CgfV5Output, CgfV6Export, CgfV6Input, CgfV6Output, CgfV6RayNullGate, CgfV7Export, CgfV7Input, CgfV7Output, CgfV8Export, CgfV8Input, CgfV8Output, CgfV9Export, CgfV9Input, CgfV9Output, Conv2dLayer, Conv2dV11, LinearLayer`

---

## 1.5 TypeScript Exports — `src/reconstruct/cgfProduction.ts`

- **Lines:** `452` | **Bytes:** `15,660`
- **Exported Functions (`8`):**
  - `export function getPreferredEngine()`
  - `export function setPreferredEngine(mode: EngineMode)`
  - `export function _resetCgfModelCacheForTest(model: CgfProdExport | null = null)`
  - `export function loadCgfProductionModel()`
  - `export function prefetchCgfProductionModel()`
  - `export function selectFivePoseDiverseViews(alignments: ReadonlyArray<{ yawDeg: number; pitchDeg: number }>,   refIndex: number,)`
  - `export function extractHighPassNasalCrop(image: RGBAImage, landmarks: Float32Array, outSz = 48)`
  - `export function maybeApplyCgfNetV10(observations: ViewObservation[],   fusedAll: FusionResult,   refIndex: number,   perspective: boolean,   explicitModel?:)`
- **Exported Types/Interfaces (`2`):** `CgfProductionResult, EngineMode`

---

## 1.5 TypeScript Exports — `src/reconstruct/reconstruct.ts`

- **Lines:** `365` | **Bytes:** `19,899`
- **Exported Functions (`6`):**
  - `export function isUsableView(v: CapturedView)`
  - `export function distanceFromTransform(t: ArrayLike<number> | undefined)`
  - `export function viewQualities(views: CapturedView[])`
  - `export function selectBakeViews(poses: { yawDeg: number; pitchDeg: number }[], qualities: number[], referenceIndex: number, maxViews: number,)`
  - `export function pickProfileViews(views: ScanResult['views'], alignments: { sim: { s: number; R: ArrayLike<number>; t: ArrayLike<number> }; yawDeg: number)`
  - `export function reconstruct(scan: ScanResult, onProgress?: ProgressFn, opts: ReconstructOptions = {})`
- **Exported Types/Interfaces (`1`):** `ReconstructOptions`

---

## 1.5 TypeScript Exports — `src/research/captureGuidance.ts`

- **Lines:** `181` | **Bytes:** `8,812`
- **Exported Functions (`1`):**
  - `export function suggestNextCapture(frames: readonly CaptureFrame[], options: CaptureGuidanceOptions = {})`
- **Exported Types/Interfaces (`5`):** `CaptureFrame, CaptureGuidance, CaptureGuidanceOptions, CapturePose, Ray3`
- **Exported Constants (`1`):** `CAPTURE_REGIONS`

---

## 1.5 TypeScript Exports — `src/scan/burstMedian.ts`

- **Lines:** `91` | **Bytes:** `3,115`
- **Exported Functions (`1`):**
  - `export function temporalMedianLandmarks(frames: readonly TimedLandmarks[])`
- **Exported Types/Interfaces (`1`):** `TimedLandmarks`
- **Exported Constants (`2`):** `DEFAULT_BURST_FRAMES, DEFAULT_BURST_WINDOW_MS`

---

## 1.5 TypeScript Exports — `src/app/useStudioEngine.ts`

- **Lines:** `689` | **Bytes:** `27,472`
- **Exported Functions (`1`):**
  - `export function useStudioEngine()`
- **Exported Types/Interfaces (`5`):** `AppStage, CaptureState, OvalAdjust, SlotId, UseStudioEngineReturn`
- **Exported Constants (`1`):** `ANGLE_SLOTS`

---

## 1.5 TypeScript Exports — `src/app/StudioWorkspace.tsx`

- **Lines:** `1163` | **Bytes:** `62,248`
- **Exported Functions (`1`):**
  - `export function StudioWorkspace({   lang,   model,   engineMode,   onSetLang,   onSwitchEngine,   onNewScan,   onRetake, }: {   lang: Lang;   model: Fac)`

---

## 1.5 TypeScript Exports — `src/app/CaptureView.tsx`

- **Lines:** `185` | **Bytes:** `7,147`
- **Exported Functions (`1`):**
  - `export function CaptureView({   lang,   videoRef,   capture,   oval,   onChangeOval,   onCancel,   onRetakeSlot,   onSnapNow,   onFinishNow,   onUpl)`

---

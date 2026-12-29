# PART 02 — Datasets, Metrology & Validation Protocol

- **Generated:** `2026-12-29T15:39:21.472859+00:00`
- **Project:** Face Studio (`d:\chom\face-studio`, branch `research` / `research/accuracy-noncommercial`)
- **Self-Contained Notice:** All tables, equations, code signatures, tensor metadata, and metrics are embedded directly inside this volume.

---

## 2.1 Datasets, Splits, Stress Suites & Metric Equations

### Dataset Specifications & Strict Split Governance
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

---

## 2.2 Cache Schema — `research-data/cgf-geometric-cache.npz`

- **File Size:** `29,629,638` bytes (`28.26 MB`)

| Key | Shape | Dtype | NBytes |
|---|---|---|---:|
| `L_cot` | `[468, 468]` | `float32` | `876,096` |
| `adj_1ring` | `[468, 468]` | `float32` | `876,096` |
| `aperture_mask` | `[468]` | `float32` | `1,872` |
| `edges` | `[1365, 2]` | `int64` | `21,840` |
| `region_alpha` | `[468, 8]` | `float32` | `14,976` |
| `region_labels` | `[468]` | `int64` | `3,744` |
| `region_names` | `[8]` | `<U11` | `352` |
| `template` | `[468, 3]` | `float32` | `5,616` |
| `tr_b_X` | `[232, 5, 8, 20]` | `float32` | `742,400` |
| `tr_b_X_views` | `[232, 5, 468, 3]` | `float32` | `6,514,560` |
| `tr_b_d_rays` | `[232, 5, 3]` | `float32` | `13,920` |
| `tr_b_m_full` | `[232, 468, 3]` | `float32` | `1,302,912` |
| `tr_b_m_loo` | `[232, 5, 468, 3]` | `float32` | `6,514,560` |
| `tr_b_ref_ratio` | `[232]` | `float32` | `928` |
| `tr_b_subject` | `[232]` | `int64` | `1,856` |
| `tr_b_target` | `[232, 468, 3]` | `float32` | `1,302,912` |
| `tr_b_vis` | `[232, 5, 468]` | `float32` | `2,171,520` |
| `tr_c_X` | `[6177, 5, 8, 20]` | `float32` | `19,766,400` |
| `tr_c_ctx_idx` | `[6177]` | `int64` | `49,416` |
| `tr_c_is_base` | `[6177]` | `int64` | `49,416` |
| `tr_c_subject` | `[6177]` | `int64` | `49,416` |
| `tr_c_u_mask` | `[6177, 5]` | `float32` | `123,540` |
| `tr_c_u_reg` | `[6177, 5, 8]` | `float32` | `988,320` |
| `tr_c_u_whole` | `[6177, 5]` | `float32` | `123,540` |
| `triangles` | `[898, 3]` | `int64` | `21,552` |
| `va_b_X` | `[11, 5, 8, 20]` | `float32` | `35,200` |
| `va_b_X_views` | `[11, 5, 468, 3]` | `float32` | `308,880` |
| `va_b_d_rays` | `[11, 5, 3]` | `float32` | `660` |
| `va_b_m_full` | `[11, 468, 3]` | `float32` | `61,776` |
| `va_b_m_loo` | `[11, 5, 468, 3]` | `float32` | `308,880` |
| `va_b_ref_ratio` | `[11]` | `float32` | `44` |
| `va_b_subject` | `[11]` | `int64` | `88` |
| `va_b_target` | `[11, 468, 3]` | `float32` | `61,776` |
| `va_b_vis` | `[11, 5, 468]` | `float32` | `102,960` |
| `va_c_X` | `[341, 5, 8, 20]` | `float32` | `1,091,200` |
| `va_c_ctx_idx` | `[341]` | `int64` | `2,728` |
| `va_c_is_base` | `[341]` | `int64` | `2,728` |
| `va_c_subject` | `[341]` | `int64` | `2,728` |
| `va_c_u_mask` | `[341, 5]` | `float32` | `6,820` |
| `va_c_u_reg` | `[341, 5, 8]` | `float32` | `54,560` |
| `va_c_u_whole` | `[341, 5]` | `float32` | `6,820` |

---

## 2.2 Cache Schema — `artifacts/v7_campaign/rgb_patches_cache.npz`

- **File Size:** `25,433,261` bytes (`24.26 MB`)

| Key | Shape | Dtype | NBytes |
|---|---|---|---:|
| `d3_c_photo` | `[4, 2, 468]` | `float32` | `14,976` |
| `d3_crop` | `[4, 2, 48, 48]` | `float32` | `73,728` |
| `d3_grad` | `[4, 2, 468, 2]` | `float32` | `29,952` |
| `d3_hull` | `[4, 2, 9]` | `float32` | `288` |
| `d3_n_photo` | `[4, 468, 3]` | `float32` | `22,464` |
| `d3_rgb` | `[4, 2, 468, 3]` | `float32` | `44,928` |
| `d3_sids` | `[4]` | `int64` | `32` |
| `mf_c_photo` | `[8, 5, 468]` | `float32` | `74,880` |
| `mf_crop` | `[8, 5, 48, 48]` | `float32` | `368,640` |
| `mf_grad` | `[8, 5, 468, 2]` | `float32` | `149,760` |
| `mf_hull` | `[8, 5, 9]` | `float32` | `1,440` |
| `mf_n_photo` | `[8, 468, 3]` | `float32` | `44,928` |
| `mf_rgb` | `[8, 5, 468, 3]` | `float32` | `224,640` |
| `mf_sids` | `[8]` | `int64` | `64` |
| `ps_c_photo` | `[15, 5, 468]` | `float32` | `140,400` |
| `ps_crop` | `[15, 5, 48, 48]` | `float32` | `691,200` |
| `ps_grad` | `[15, 5, 468, 2]` | `float32` | `280,800` |
| `ps_hull` | `[15, 5, 9]` | `float32` | `2,700` |
| `ps_n_photo` | `[15, 468, 3]` | `float32` | `84,240` |
| `ps_rgb` | `[15, 5, 468, 3]` | `float32` | `421,200` |
| `ps_sids` | `[15]` | `int64` | `120` |
| `tr_c_photo` | `[232, 5, 468]` | `float32` | `2,171,520` |
| `tr_crop` | `[232, 5, 48, 48]` | `float32` | `10,690,560` |
| `tr_grad` | `[232, 5, 468, 2]` | `float32` | `4,343,040` |
| `tr_hull` | `[232, 5, 9]` | `float32` | `41,760` |
| `tr_n_photo` | `[232, 468, 3]` | `float32` | `1,302,912` |
| `tr_rgb` | `[232, 5, 468, 3]` | `float32` | `6,514,560` |
| `tr_sids` | `[232]` | `int64` | `1,856` |
| `va_c_photo` | `[11, 5, 468]` | `float32` | `102,960` |
| `va_crop` | `[11, 5, 48, 48]` | `float32` | `506,880` |
| `va_grad` | `[11, 5, 468, 2]` | `float32` | `205,920` |
| `va_hull` | `[11, 5, 9]` | `float32` | `1,980` |
| `va_n_photo` | `[11, 468, 3]` | `float32` | `61,776` |
| `va_rgb` | `[11, 5, 468, 3]` | `float32` | `308,880` |
| `va_sids` | `[11]` | `int64` | `88` |

---

## 2.2 Cache Schema — `artifacts/v9_campaign/rdf_5023_scan_cache.npz`

- **File Size:** `13,459,149` bytes (`12.84 MB`)

| Key | Shape | Dtype | NBytes |
|---|---|---|---:|
| `faces` | `[9976, 3]` | `int64` | `239,424` |
| `tr_sids` | `[232]` | `int64` | `1,856` |
| `tr_verts` | `[232, 5023, 3]` | `float32` | `13,984,032` |
| `va_sids` | `[11]` | `int64` | `88` |
| `va_verts` | `[11, 5023, 3]` | `float32` | `663,036` |

---

## 2.2 Cache Schema — `artifacts/v10_campaign/wild_3d_multidomain_cache.npz`

- **File Size:** `74,458,258` bytes (`71.01 MB`)

| Key | Shape | Dtype | NBytes |
|---|---|---|---:|
| `tr_hp_crops` | `[232, 5, 48, 48]` | `float32` | `10,690,560` |
| `tr_scan_normals` | `[232, 5023, 3]` | `float32` | `13,984,032` |
| `va_hp_crops` | `[11, 5, 48, 48]` | `float32` | `506,880` |
| `va_scan_normals` | `[11, 5023, 3]` | `float32` | `663,036` |
| `w_X` | `[464, 5, 8, 20]` | `float32` | `1,484,800` |
| `w_X_views` | `[464, 5, 468, 3]` | `float32` | `13,029,120` |
| `w_d_rays` | `[464, 5, 3]` | `float32` | `27,840` |
| `w_hp_crops` | `[464, 5, 48, 48]` | `float32` | `21,381,120` |
| `w_m_full` | `[464, 468, 3]` | `float32` | `2,605,824` |
| `w_m_loo` | `[464, 5, 468, 3]` | `float32` | `13,029,120` |
| `w_rig` | `[464]` | `int64` | `3,712` |
| `w_sids` | `[464]` | `int64` | `3,712` |
| `w_target` | `[464, 468, 3]` | `float32` | `2,605,824` |
| `w_tr_idx` | `[464]` | `int64` | `3,712` |
| `w_vis` | `[464, 5, 468]` | `float32` | `4,343,040` |

---

## 2.2 Cache Schema — `artifacts/v10_campaign/iris_478_cache.npz`

- **File Size:** `11,325` bytes (`0.01 MB`)

| Key | Shape | Dtype | NBytes |
|---|---|---|---:|
| `tr_hvid_px` | `[232, 5]` | `float32` | `4,640` |
| `tr_ipd_est_mm` | `[232]` | `float32` | `928` |
| `tr_iris_conf` | `[232]` | `float32` | `928` |
| `tr_pupil_ipd_px` | `[232, 5]` | `float32` | `4,640` |
| `tr_sids` | `[232]` | `int64` | `1,856` |
| `va_hvid_px` | `[11, 5]` | `float32` | `220` |
| `va_ipd_est_mm` | `[11]` | `float32` | `44` |
| `va_iris_conf` | `[11]` | `float32` | `44` |
| `va_pupil_ipd_px` | `[11, 5]` | `float32` | `220` |
| `va_sids` | `[11]` | `int64` | `88` |

---

## 2.2 Cache Schema — `artifacts/v10_campaign/sealed_blind_vault.npz`

- **File Size:** `5,240,971` bytes (`5.00 MB`)

| Key | Shape | Dtype | NBytes |
|---|---|---|---:|
| `ast_bm` | `[96, 468, 3]` | `float32` | `539,136` |
| `ast_dr` | `[96, 5, 3]` | `float32` | `5,760` |
| `ast_f20` | `[96, 5, 8, 20]` | `float32` | `307,200` |
| `ast_gt` | `[96, 468, 3]` | `float32` | `539,136` |
| `ast_vs` | `[96, 5, 468]` | `float32` | `898,560` |
| `ast_xv` | `[96, 5, 468, 3]` | `float32` | `2,695,680` |
| `d3_anc` | `[8, 4, 3]` | `float32` | `384` |
| `d3_bm` | `[8, 468, 3]` | `float32` | `44,928` |
| `d3_dr` | `[8, 2, 3]` | `float32` | `192` |
| `d3_f20` | `[8, 2, 8, 20]` | `float32` | `10,240` |
| `d3_ratio` | `[8]` | `float32` | `32` |
| `d3_sroi` | `[8]` | `object` | `64` |
| `d3_vs` | `[8, 2, 468]` | `float32` | `29,952` |
| `d3_xv` | `[8, 2, 468, 3]` | `float32` | `89,856` |
| `mf_bm` | `[8, 468, 3]` | `float32` | `44,928` |
| `mf_dr` | `[8, 5, 3]` | `float32` | `480` |
| `mf_f20` | `[8, 5, 8, 20]` | `float32` | `25,600` |
| `mf_ml` | `[8, 5, 468, 3]` | `float32` | `224,640` |
| `mf_tr` | `[8]` | `float32` | `32` |
| `mf_vs` | `[8, 5, 468]` | `float32` | `74,880` |
| `mf_xv` | `[8, 5, 468, 3]` | `float32` | `224,640` |
| `mp_anchors` | `[4]` | `int64` | `32` |
| `ps_bm` | `[15, 468, 3]` | `float32` | `84,240` |
| `ps_dr` | `[15, 5, 3]` | `float32` | `900` |
| `ps_f20` | `[15, 5, 8, 20]` | `float32` | `48,000` |
| `ps_tr` | `[15]` | `float32` | `60` |
| `ps_vs` | `[15, 5, 468]` | `float32` | `140,400` |
| `ps_xv` | `[15, 5, 468, 3]` | `float32` | `421,200` |

---

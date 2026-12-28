**Wave 52 correction:** the configured production loader uses v11.2; the Wave 51 cached v9 comparator is not that configured production model. See `docs/AGENT2_WAVE52_BASELINE_PROVENANCE.md`.

# Wave 51: 3DWF correction versus frozen comparators

Job `20261228_051100_agent2_wave51_cgf_external_comparison_retry1` scored the Wave24 correction and cached frozen comparator meshes on the same 92 evaluation-only 3DWF identities, five registered clouds, 3D anchors, and sampling seeds. The table reports correction minus comparator; negative means lower symmetric Chamfer normalized by IOD. CIs use 10,000 paired subject-bootstrap samples.

| Comparator | Difference, pp IOD | 95% CI | Correction wins/losses |
| --- | ---: | --- | --- |
| B0 | -0.355 | [-0.395, -0.316] | 90/2 |
| CGF_v6_Full | -1.140 | [-1.362, -0.929] | 81/11 |
| CGF_v8_Full | -1.560 | [-1.735, -1.385] | 89/3 |
| CGF_v9_Full | -1.784 | [-1.978, -1.586] | 86/6 |
| VGGTFace_LapBA | -0.212 | [-0.254, -0.171] | 78/14 |
| Wood_Prob3DMM_MV | -1.337 | [-1.494, -1.182] | 87/5 |
| UV_GeoMLP_Fusion | -2.689 | [-2.859, -2.511] | 91/1 |
| wave24B0 | -0.355 | [-0.395, -0.316] | 90/2 |

**Interpretation:** The saved CGF-v9 comparator is a prior frozen research artifact; its identity as the current production checkpoint has not been established. Cached comparator B0 and restored Wave24 B0 differ by maximum absolute coordinate 0.32449, so these are paired subject comparisons across distinct input pipelines, not controlled changes to the same input. Triangle flips were checked against each pipeline's own B0; all retained counts were zero. The auxiliary 3DWF metric is not clinical or real-phone validation. No model was fit or selected on 3DWF; no production change is justified by this comparison alone.

The initial job deliberately failed its common-baseline assertion; the successful retry retained and documented the two separate baseline references. Full result: `artifacts/agent2_colab_explorer/agent2_wave51_cgf_external_comparison_result.json`; script: `research/agent2_wave51_cgf_external_comparison_l4.py`.

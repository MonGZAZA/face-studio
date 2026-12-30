# W76 — 35° yaw tolerance at radius eight

## Outcome

Colab Pro NVIDIA L4 job `20261228_164034_agent2_w76_yaw35_radius8`, exit 0, 448.72 seconds. It reused the existing 30-step RDF-232 synthetic fixed-photo archive: 232 subjects, 6,960 frames, and exactly five RGB-derived views per reconstruction.

At radius eight and 35° yaw, local-minus-raw results were whole-face RMSE −0.883 mm (95% paired subject-bootstrap CI [−1.089, −0.676]), nose RMSE −0.581 mm ([−0.780, −0.378]), and exact 5,023-triangle scan RMS −1.198 mm ([−1.508, −0.886]). `refRatio` APE regressed +0.704 percentage points ([+0.049, +1.376]); `baryRef` APE changed −0.141 pp (CI [−0.680, +0.407]).

Against W74 (radius eight, 25°), scan RMS changed −0.078 mm (CI [−0.200, +0.049]), which is inconclusive; whole-face and nose CIs also cross zero. Against the count-matched nonlocal control, scan RMS improved −0.444 mm (CI [−0.742, −0.141]). Bootstrap used 10,000 paired subject resamples.

Support rose to 1,039/1,160 slots (89.57%), 133 slots above W75/W74, but remained just below the 90% gate. The result failed and was not promoted. The topology guard retained zero triangle flips across 1,856 meshes. This synthetic fixed-photo test does not validate live capture or justify a production change.

## Evidence

- Protocol: [`W76_PROTOCOL.md`](W76_PROTOCOL.md)
- Result: [`agent2_w76_yaw35_radius8_result.json`](../agent2_colab_explorer/agent2_w76_yaw35_radius8_result.json)
- Progress: [`agent2_w76_yaw35_radius8_progress.json`](../agent2_colab_explorer/agent2_w76_yaw35_radius8_progress.json)
- Script: [`agent2_w76_yaw35_radius8.py`](../../scripts/agent2_research/agent2_w76_yaw35_radius8.py)

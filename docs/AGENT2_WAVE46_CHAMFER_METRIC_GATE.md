# Wave 46: Train the gate on a Chamfer/IOD surface target

**Result:** metric matching did not rescue transfer. **Job:** `20261228_034409_agent2_wave46_chamfer_metric_gate` (exit 0), Colab Pro NVIDIA L4 22.03 GB. A 48-feature scale-free Ridge gate was trained against an RDF symmetric surface Chamfer normalized by IOD, with five-fold subject GroupKFold and all preprocessing/model selection fit within RDF-232 training folds. The frozen model was evaluated on locked RDF-11 and 3DWF without using external labels for fitting.

## RDF metric approximation

For each RDF condition-policy subject, the 468-vertex predicted mesh is similarity-aligned to its target 468 mesh at indices `[33,263,1,61,291]`. Six thousand points are sampled from the predicted mesh and symmetric mean nearest-neighbor distance is calculated to the subject's registered scan vertices, normalized by target IOD and expressed as percent IOD. RDF has one registered scan per subject. 3DWF scoring aligns each prediction separately to five marker-specific scans using source-provided 3D anchor points. The metric form is shared, but these acquisition/registration protocols are not identical.

## Results

RDF-232 OOF selected 186/232 (80.2%). Gate vs off was −0.02655 pp IOD [−0.04271,−0.01120]; gate vs always-on was +0.00542 pp [−0.00055,+0.01229], inconclusive and slightly favoring always-on. Locked RDF-11 selected 8/11 (72.7%); gate vs off +0.01773 pp [−0.03013,+0.06925], gate vs always-on +0.00134 pp [approximately 0,+0.00404]. Neither locked comparison demonstrates improvement.

On 3DWF, the frozen gate selected 13/92 (14.1%). It beat B0 by −0.04903 pp IOD [−0.07824,−0.02365], but was **+0.30597 pp worse than always-on** [+0.26069,+0.35204]. Zero retained triangle flips. All paired intervals used 10,000 subject bootstrap resamples.

## Conclusion

Training the gate on a closer RDF surface metric recovered a small, statistically detectable gain over B0 on 3DWF, but selected far fewer corrections and remained substantially worse than always-on. This does not establish gate utility or production improvement. The distinct scan/anchor protocols remain a limitation. Full result: `artifacts/agent2_colab_explorer/agent2_wave46_chamfer_metric_gate_result.json`; script: `research/agent2_wave46_chamfer_metric_gate_l4.py`.

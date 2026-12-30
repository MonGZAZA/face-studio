# W149 report: image-only prediction of ratio-error direction

## Confirmatory label-aligned run

The corrected run completed on Colab Pro NVIDIA L4 in 87.9 seconds. It used 232 RDF-232 subjects, five input views each, a fixed five-feature `StandardScaler + LogisticRegression(C=1, class_weight=balanced)` pipeline, and five-fold shuffled subject-disjoint OOF predictions. The label and raw-ratio feature both use the raw fused mesh after the same B0-relative topology guard as W148. The guard retained zero triangle flips.

- OOF ROC AUC: **0.6219** [95% bootstrap CI 0.5418, 0.7027]
- Balanced accuracy at the frozen 0.5 threshold: **0.6095** [0.5437, 0.6744]
- Brier score: **0.2432** [0.2239, 0.2632]
- Log loss: **0.6864** [0.6422, 0.7325]
- Label counts: 152 overestimate, 80 underestimate
- 999-permutation CV AUC null: mean **0.5004**, 95% range [0.3773, 0.6009], **p=0.008**

The frozen image-only features contain above-chance information about the target-defined error direction, but prediction is moderate. W149 does not establish that a routing policy preserves the scan gain or passes the ratio gate.

## Implementation correction

The first OOF run used the unguarded raw mesh to define the sign label, producing 151/81 labels. W148 defines the sign after the topology guard. That initial result is preserved as `agent2_w149_unguarded_label_implementation_check_result.json` and is non-confirmatory. The corrected run uses the guarded raw mesh and yields the matching 152/80 counts; feature set, model, fold seed, and permutation procedure were unchanged.

## Decision

Do not promote or deploy a correction from W149. W150 will test one fixed OOF routing policy: choose the W143 weighted arm when OOF probability is at least 0.5, otherwise choose raw. It will use the unchanged strict surface, ratio, and topology gates. No threshold tuning or locked/external cohort opening.

## Evidence

- Protocol: [`W149_PROTOCOL.md`](W149_PROTOCOL.md)
- Confirmatory result: `artifacts/agent2_colab_explorer/agent2_w149_ratio_sign_predictability_result.json`
- Progress: `artifacts/agent2_colab_explorer/agent2_w149_ratio_sign_predictability_progress.json`
- Corrected job: `20261229_051106_agent2_w149_ratio_sign_predictability_guarded_retry1` (exit 0; L4)
- Earlier implementation-audit job: `20261229_050704_agent2_w149_ratio_sign_predictability` (exit 0; unguarded label only)

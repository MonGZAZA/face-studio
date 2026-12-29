# W157 protocol: official DAViD output-coordinate contract audit

## Question

Do Microsoft DAViD's released model card and inference/visualization code specify enough of the predicted normal vector coordinate frame to map its output into Face Studio's per-view observation frame without fitting conventions to RDF-232 outcomes?

## Frozen audit

- Inspect only the official `microsoft/DAViD` model card and repository inference, preprocessing, output-compositing, and visualization source.
- Record whether channel order, positive camera axes, normal facing direction, and any handedness conversion are stated explicitly or encoded in source.
- Do not infer a coordinate convention from colorized visualization, model behavior on RDF-232, or best-performing post-hoc sign/permutation choices.
- If the contract is not specified, mark it unresolved and do not run scan-scored DAViD evaluation. A follow-up independent contract experiment requires ground-truth normal samples with camera coordinate metadata and a separately frozen protocol.

## Decision

Pass only if official source evidence defines all three vector axes and facing/handedness clearly enough to derive a unique mapping. Otherwise fail as insufficiently specified and scout a teacher with an explicit normal-frame contract.

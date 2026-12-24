# Fair local-UV blend audit

The earlier `original-local-blend.json` selected a blend weight from
`Local UV anchors` on Multiface, then evaluated a different Pan Shot method
called `Local UV nose and spread-camera eyes`. That is not an identical-method
comparison.

This audit reconstructs the Pan Shot method for the available Multiface rows:
local nasal width comes from the local-UV diagnostic, while inner-eye width
comes from the same spread-anchor RTMPose fit used on Pan Shot.

## Corrected result

| Method | Pan Shot MAPE | Difference vs original |
|---|---:|---:|
| Original Face Studio | 16.3379% | reference |
| Exact local-nose + spread-eye method | 16.4796% | +0.1417 pp |

The 16.04% result should not be used as the headline result. Its reference
interval also crossed zero, but the more important issue is the method mismatch
between its training and test stages. The corrected result is a small
degradation, so the original Face Studio pipeline remains the best measured
production baseline.

The audit implementation is `research/score_fair_local_blend.py`; its output is
`research-data/fair-local-blend.json`.

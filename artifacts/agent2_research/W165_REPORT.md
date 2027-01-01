# W165 report — exact W100 input passthrough

## Result

The original v11.2 trainer was run on the exact original RDF-232 geometric/input cache. Only output paths were redirected to Agent 2 research artifacts. NVIDIA L4 job `20261229_125149_agent2_w165_baseline_passthrough_replay` exited 0 in 242.29 seconds (training runner reported 230.6 seconds).

| Metric | W100 pinned | W165 replay |
|---|---:|---:|
| Whole-face RMSE | 5.51759 mm | 5.51759056 mm |
| Nose RMSE | 2.19032 mm | 2.19032145 mm |
| Exact 5,023-triangle scan RMS | 4.50670 mm | 4.50670299 mm |
| Reported flips | 0 | 0 |

The original training source SHA-256 was `852ebf50edf578913604a6efaf1065e9f6c9af743bd5bb4733667c551da638fc`. This confirms the trainer/output-path wrapper reproduces W100 on original inputs. W164's large regression follows the selected-input/cache replacement, so subsequent work must inspect that contract rather than alter training hyperparameters by guesswork.

The captured run summary is [`agent2_w165_baseline_passthrough_dev_results.json`](agent2_w165_baseline_passthrough_campaign/agent2_w165_baseline_passthrough_dev_results.json); the OOF file is [`agent2_w165_baseline_passthrough_rdf232_oof_cache.npz`](agent2_w165_baseline_passthrough_campaign/agent2_w165_baseline_passthrough_rdf232_oof_cache.npz).

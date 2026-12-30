---
name: colab-l4-autoresearch
description: Plan and execute authorized Face Studio model research on the project's Google Colab Pro NVIDIA L4 bridge. Use for bounded training, ablation, benchmark, or repeatable GPU exploration tasks; do not start a campaign from setup or planning requests alone.
---

# Face Studio Colab L4 autoresearch

Use this skill for experiments that need GPU compute or a reproducible, multi-run research loop. Read the repository's root `AGENTS.md` first; its bridge commands and runtime details are authoritative. For the Agent 2 campaign, keep all executable code under `scripts/agent2_research/`, state and outputs under `artifacts/agent2_research/`, and any approved external benchmark staging under `data/external_bench/`. Prefix job IDs, payload names, and remote artifacts `agent2_`.

Treat Agent 1-owned product and production files as read-only, including `src/**`, `public/models/**`, `research/colab_bridge.py`, and `research/cgf_net.py`. Read or import them; do not edit them. Do not publish the campaign's research results or production handoff without an explicit request.

## Frame the experiment

- Inspect the relevant implementation, manifests, prior reports, and artifacts before proposing a new run. Reuse the project's established splits and metric definitions where applicable.
- Write down one falsifiable hypothesis, the baseline, the changed factor, primary and guardrail metrics, data split, and a decision rule before running jobs.
- Make ablations isolate one factor at a time. Do not tune on a held-out subject set or reuse it for model selection. Keep subject identity disjoint across train, validation, and test.
- Set an explicit run budget and stopping rule for each wave. Save resumable checkpoints and per-stage results. When the user has explicitly activated a continuous campaign, start the next bounded wave after recording the previous result; do not ask whether to continue between waves. Pause only for a concrete blocker such as an unavailable/stale worker, gated or unauthorized data, a safety/integrity failure, or a user instruction to stop. Do not leave an opaque background process running.

## Run through the bridge

- Follow the exact status, fresh-session smoke-test, `python -u`, `--collect`, `--wait`, and completion checks in `AGENTS.md`. Keep authored code under `scripts/agent2_research/`; inspect the bridge's existing supported submission path and stage only the specific script payload without editing `research/colab_bridge.py` or `research/cgf_net.py`.
- Run one heavy job at a time. Use a unique job id and collect every result needed for local review. Keep intermediate results under `artifacts/<campaign>/` on Colab and checkpoint at fold or stage boundaries.
- Inspect the streamed log, `done.json`, and exit code. A queued or timed-out job is not a completed experiment. If the worker is stale or the device is not the expected L4, stop before submitting.
- Preserve source data and existing results. Do not publish private captures or datasets, modify the worker stop sentinel, or claim a GPU run occurred unless bridge evidence confirms it.

## Report evidence

Return the hypothesis, exact code/config and data identifiers, sample counts at the subject and scan levels, split, metrics, uncertainty, runtime/device, failures, and artifact paths. Separate observed outcomes from interpretation. State negative and inconclusive results, including confidence intervals crossing the null, and distinguish research candidates from production changes. Do not claim generalization beyond the evaluated cohort.

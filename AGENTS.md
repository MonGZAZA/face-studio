# Face Studio agent instructions

These instructions apply to the whole repository. Read them before changing product code.

## Product and design

- Face Studio is a local-first face capture and 3D editing experience. Preserve working capture, reconstruction, editing, export, and consent behavior when redesigning screens.
- The user rejects generic or template-like UI. For interface work, make a deliberate design direction specific to Face Studio. Do not fall back to a generic SaaS dashboard, default card grid, muted green-and-gold palette, or low-contrast text.
- Keep a coherent visual system across welcome, capture, 3D studio, dialogs, and mobile layouts. Use clear hierarchy, legible contrast, useful spacing, visible keyboard focus, and reduced-motion support.
- Treat the face viewport as the product centerpiece. Keep its lighting and material readable while making controls and navigation feel like part of the same app.
- Read `.agents/skills/frontend-design/SKILL.md` for substantial UI creation or redesign. Load other installed design skills only when their specific guidance helps the task. Do not follow generic suggestions that conflict with the user's direction or this app's existing behavior.
- Do a real-browser visual pass for UI changes when available. Check desktop and narrow mobile layouts, inspect the changed screen at normal scale, exercise the affected controls, and check the browser console. Use the installed Playwright visual QA skills when available. Report any visual check that could not be performed.

## Project structure and verification

- Stack: React, TypeScript, Vite, Three.js, Vitest. Main UI lives in `src/`; capture code is in `src/scan/`; 3D viewer and studio are in `src/studio/`; research runners are in `research/`.
- Prefer focused changes that preserve model and capture semantics. Do not change reconstruction behavior as a side effect of a visual redesign.
- After code changes, run `npm run build`. For behavior changes, run the relevant Vitest files. Avoid running the full research suite unless the task requires it.
- Keep private captures, datasets, generated checkpoints, and Colab payloads out of commits unless the user explicitly asks to publish those exact files.
- Do not commit, push, or deploy unless the user explicitly asks.

## Google Colab Pro L4 research

Use the Google Drive Desktop file-queue bridge for work that needs high-performance GPU training or evaluation. Do not use SSH, ngrok, or Colab browser automation.

- Repository root: `D:\chom\face-studio`.
- Bridge folder: `G:\My Drive\face-studio-colab`, overrideable with `FACE_STUDIO_COLAB_DIR`.
- Control it only through `py -3 research/colab_bridge.py` on Windows. The Colab worker runs in `/content/workspace`.
- Before submitting a job, run `py -3 research/colab_bridge.py status`. Confirm the heartbeat is recent, GPU is NVIDIA L4 with about 22 GB VRAM, and worker is idle. If the worker is missing or stale, ask the user to start `research/colab_pro_worker.ipynb` with Run All.
- Run `py -3 research/colab_bridge.py smoke-test --wait --timeout 300` once for each fresh Colab session before its first GPU job.
- Put synced entry scripts directly in `research/*.py`; automatic sync is non-recursive and does not sync data or `scripts/`.
- Submit with `--cmd "python -u research/<script>.py"`, `--collect` for every output that must return locally, `--wait`, and a suitable timeout. Inspect streamed logs, `done.json`, and exit code before treating a run as complete.
- Do not queue a second heavy GPU job while one is running. Never create or modify `G:\My Drive\face-studio-colab\STOP_WORKER`.
- Use Colab for high-performance work; do not substitute local GPU execution for those jobs. Keep checkpoints and results under `artifacts/<campaign>/` and collect them explicitly.

## Isolated Agent 2 research campaign

When the user activates the Agent 2 3D accuracy campaign, follow `.agents/skills/colab-l4-autoresearch/SKILL.md` and `.agents/skills/face-studio-3d-metrology/SKILL.md`.

- Treat `src/**`, `public/models/**`, `research/colab_bridge.py`, and `research/cgf_net.py` as read-only. Put Agent 2 code in `scripts/agent2_research/`, campaign state, results, and checkpoints in `artifacts/agent2_research/`, and approved external benchmarks in `data/external_bench/`.
- Prefix Agent 2 jobs, payloads, and remote outputs with `agent2_`. Use only the Colab L4 bridge for high-performance AI, rendering, landmark, and bootstrap jobs.
- Use the campaign's five uncalibrated RGB view contract. Keep RDF-232 GroupKFold splits subject-disjoint, RDF-11 locked for validation, external cohorts out-of-sample, and Texas 3DFRD excluded. Verify cohort meaning and counts from manifests.
- A continuous campaign means bounded, recorded experiments that proceed without asking whether to continue. It does not mean launching a detached scheduler or hiding an indefinite process. Keep progress and checkpoints observable, and stop on a concrete worker, authorization, integrity, or data-access blocker.
- Promote a result only when the declared paired subject-bootstrap evidence supports it and geometry checks pass. Research results and exported candidates remain research-only until the user requests a production change.

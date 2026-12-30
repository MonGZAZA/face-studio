# FP16 TFLite Repack and Browser Runtime

## Current authoritative status (2026-12-30)

This status supersedes earlier interim closure and verification statements below wherever they conflict. The v13.2 raw-core parity work and report reconciliation are pushed on `origin/research/agent2-fp16-litert`; the threaded capture-worker fix and paired latency measurements are documented in the final addendum below.

- Fresh serial `npx vitest run` on 2026-12-30 finished in **2,212.15 s**: **16 failed, 804 passed, 12 skipped** across 162 files (145 passed files, 6 failed files, 11 skipped files). Failures cover legacy CGF timing thresholds, production v11.2 timing, RGB cue timing, GLB export timing, UI main-thread timing, and a 1,000-forward v11.2 stress test that exceeded its 60 s timeout. This full run is red; the focused v13.2 guard tests passed 2/2 and typecheck/build passed after the guard-cache edit.
- Historical verification before the guard wrapper: full plain `npx vitest run` passed **819 tests, 12 skipped, 0 failed** (151 passed files, 11 skipped); `npm run typecheck` and `npm run build` passed. The build retains the existing large-chunk advisory. This is not the current full-suite result.
- The Agent 1 v13.2 browser handoff is present. A research-only TypeScript raw-core implementation now matches an independent CPU PyTorch forward reference on all three fixture subjects: aggregate maximum vertex error **0.0000196605 mm**, below the raw-core `<1e-4 mm` threshold. This check covers the raw neural forward path only. Final-mesh parity after EIV calibration and localized topology guard remains unverified because those postprocessing definitions are not in the handoff.
- The full promotion/acceptance objective remains unmet: FP16 detector drift is **0.9114 px** in Python, **1.3033 px** in threaded browser WASM, and **1.8663 px** in software SwiftShader WebGPU against `<0.02 px`; best standard Brotli q=11/LGWIN24 is **14,677,845 B**, above the **13,000,000 B** ceiling; v13.2 Matched Composite-5 is **11.0600** against `<7.6011`. RDF-11 5,023-scan RMS (**4.3820 mm**) and the listed **0/0/0** flip checks pass. No physical phone timing was collected. Production defaults remain unchanged.
- Four-thread XNNPACK WASM now works in the background capture worker. The Emscripten worker-entry URL cause and fix, plus paired single/four-thread measurements, are in the final addendum. This reduced the five-slot post-Photo-5 worker queue wait, but does not establish complete scan-to-mesh latency.
- A CPU output-calibration diagnostic found no useful stable bias correction: global translation only reduced the max error from **0.9114 px** to **0.8996 px**; cross-subject held-out affine and per-landmark corrections remained **0.80–0.90 px**. The `<0.02 px` precision gate remains far out of reach for a simple output correction.
- The original size and browser tables remain the base measurements. The later Brotli sweep, mixed-precision searches, worker profile, and raw-core parity addenda provide subsequent experiments and must be read together with them. q=11/LGWIN24 is the best tested transfer size; q=5 values and compression times are in the initial size table and timing ledger.

## Objective requirement audit (2026-12-30)

This table maps the requested four steps to the strongest local evidence and distinguishes passed subchecks from unmet gates. “Passed” here means the named check passed; it does not imply the complete step or promotion objective passed.

| Requested requirement | Current evidence | Status |
|---|---|---|
| Pure-Python, zero-TensorFlow FP32-to-FP16 TFLite repack | [`repack_tflite_fp16.py`](../../scripts/agent2_fp16_litert/repack_tflite_fp16.py) converted 237 constant buffers and validated allocation/invocation with ai-edge-litert XNNPACK CPU. Output: 16,759,932 B = **15.984 MiB / 16.760 MB decimal**. | Repacker and runtime validation passed. Against a literal 15.9–16.2 **decimal MB** target, raw size is 0.560 MB over; it fits only if that range was intended as MiB. |
| Brotli transfer target <=13,000,000 B | Best tested lossless representation is byte-plane q11/LGWIN24 at 14,106,090 B. | **Fail**, 1,106,090 B over. |
| Ten-image FP16 detector max landmark drift <0.02 px | Python CPU 0.911359 px; threaded WASM 1.3033 px; SwiftShader WebGPU 1.8663 px. Minimum variance correlation remains above 0.9999. | **Accuracy fail** on all three backends; variance-correlation check passes. |
| Persistent hash-keyed browser cache and repeat load <15 ms | SHA-256 keyed Cache Storage; 9 repeat reads measured 8.42–11.84 ms with no repeat fetch/network bytes. | **Passed** in local Playwright Chromium. |
| Camera-start warmup, per-slot worker pipeline, and cross-origin isolation | COOP/COEP/CORP enabled; `crossOriginIsolated` and `SharedArrayBuffer` true. Worker replay processed five real slots on four-thread WASM. | **Passed** in local Chromium. The path is opt-in (`?glr-probe=1`), not the production solver path. |
| Requested Photo #5 wait near 28 ms / complete reconstruction latency | Four-thread GLR queue drain was 81.33–115.28 ms in the latest instrumented batch. The initial three-run batch measured 1,277.87–1,493.39 ms (p50 1,310.23 ms); the latest stage-instrumented three-run batch measured 1,440.52–1,554.70 ms (p50 1,471.41 ms), including the production v11.2 reconstruction worker and full 1024² texture bake. | **Measured, target not met**; desktop CPU/WASM with cached MediaPipe landmarks; inaccurate GLR output is not used by the production solver. |
| Full inference p50/p95 profile | `browser_latency.json` contains 30 runs per case. FP16-storage WASM four-thread p50/p95 = 52.955/56.680 ms; SwiftShader WebGPU = 2368.275/2470.535 ms. | **Measured locally**; WebGPU values are software adapter numbers, not device GPU performance. |
| Pure-TS v13.2 solver parity <1e-4 mm | Independent CPU PyTorch raw-core parity on three fixture subjects: max 0.0000196605 mm. | **Raw core passed**. Final-mesh parity after EIV and localized zero-flip guard remains unverified because the published handoff omits their general equations and acceptance rules. |
| v13.2 promotion gates and default promotion | Matched Composite-5 = 11.0600 vs <7.6011; RDF-11 scan RMS = 4.3820 mm; listed flips = 0/0/0. | **Promotion gate fails** on Composite-5. No production default switch is justified. |
| Full Vitest, typecheck, and build | Fresh serial full run: **16 failed, 804 passed, 12 skipped** across 162 files. Fifteen timing assertions and one 1,000-forward stress timeout; focused v13.2 tests passed 2/2, typecheck passed, and build passed with the existing chunk-size advisory. | **Current full-suite check failed**; earlier 819/12/0 is historical. |
| Physical iPhone profiling | No iPhone connected; the local browser runs are desktop Chromium CPU/SwiftShader. | **Unverified**. |

Therefore the four-step objective is not complete. The locally measured browser plumbing and raw-core math pass their named checks, while model accuracy, transfer size, Composite-5 promotion, final postprocessed parity, complete end-to-end latency, and physical-device profiling remain open or failed. Production defaults remain unchanged.

## v13.2 localized topology-guard replay (2026-12-30)

The browser v13.2 forward core now has a research-only wrapper that applies the repository's existing TypeScript `localJacobianTopologyGuard` with its documented parameters (`minRatio=0.1`, 12 local damping steps, 64 exact-flip fallback passes). It uses the public canonical 468 topology from the v11.2 model export (898 triangles and its 468x468 one-ring matrix) and treats the reconstructed Stage-1 `x0` as the guard base. This is a check of that shared guard on v13.2 raw outputs; it does **not** establish that v13.2 training used this exact guard invocation or that the missing EIV transform is reproduced.

Focused Vitest passed **2/2**; `npm run typecheck` and `npm run build` passed (existing chunk-size advisory). On all three fixture subjects, the wrapper returned **0 flips vs Stage-1**. The comparison against the final postprocessed golden fixture worsened after guard-only application:

| Subject | Guard retention | Flips vs Stage-1 | Raw core RMS to final (mm) | Guarded raw core RMS to final (mm) |
|---:|---:|---:|---:|---:|
| 1 | 0.8736 | 0 | 1.6551 | 1.8170 |
| 2 | 0.7664 | 0 | 3.9370 | 4.7435 |
| 3 | 0.8511 | 0 | 2.1189 | 3.2599 |

These guard-only results show that enforcing topology alone does not reproduce the final fixture and moves it farther away on these samples. The separate EIV tip-slope transform remains necessary for final parity, and its general v13.2 definition is still absent from the published handoff. Metrics: [`v13_2_ts_guard_metrics.json`](v13_2_ts_guard_metrics.json); implementation and fixture replay: [`cgfNetV13_2Glr.ts`](../../src/research/cgfNetV13_2Glr.ts) and [`cgfNetV13_2Glr.test.ts`](../../src/research/__tests__/cgfNetV13_2Glr.test.ts).

The same test records 30 synchronous CPU runs per subject after three combined warmups, with file loading and Float16 tensor decoding excluded. The precompiled-ring implementation caches neighbor lists for the topology object and calls the same guard loop without rescanning all 468×468 adjacency entries on each inference. The test asserts that matrix-built and precompiled-ring variants produce identical guard positions, retention, and flip counts:

| Subject | Raw forward p50/p95 (ms) | Matrix-built guard p50/p95 (ms) | Precompiled-ring guard p50/p95 (ms) | Forward + cached guard p50/p95 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 0.551 / 0.952 | 0.634 / 3.018 | 0.930 / 2.344 | 1.603 / 3.145 |
| 2 | 0.387 / 0.737 | 1.067 / 2.506 | 1.052 / 1.617 | 1.551 / 2.540 |
| 3 | 0.340 / 0.619 | 0.383 / 0.503 | 0.411 / 0.685 | 0.826 / 1.459 |

The latest 30-run local Node measurements show compiled-ring guard p50 of 0.930 / 1.052 / 0.411 ms versus matrix-built guard p50 of 0.634 / 1.067 / 0.383 ms for subjects 1–3. Thus this latest rerun does not show a consistent p50 speedup (it is faster only on subject 2); the earlier 33% / 36% / 43% reductions were a previous measurement and are superseded. Positions, retention, and flip counts remain exact between implementations. Full EIV/final pipeline timing remains unmeasured.

### Current full-suite timing failures

The fresh serial suite finished in 2,212.15 s with 16 failures, 804 passes, and 12 skips (162 files). Fifteen failures were timing assertions: CGF v3–v11.1 and v11.2 paths (including FP16 binary), RGB cues, GLB export, and UI main-thread work. The remaining failure was `src/modules_v2/__tests__/cgfStress.test.ts`: its 1,000 randomized v11.2 forwards exceeded the configured 60 s timeout (the test reported 86.1 s at file completion). Observed timing examples include v3 at 91.41 ms vs <60 ms, v11.2 production JSON at 232.76 ms vs <150 ms, v11.2 FP16 binary at 361.65 ms vs <150 ms, RGB cues at 11.26 ms vs <5 ms, and GLB export at 77 ms vs <50 ms. No timing thresholds were loosened. The full suite is red in this worktree.

To test whether isolated per-file workers caused the slow measurements, reran `src/research/cgfNet.test.ts` with Vitest `--no-isolate`. It still had **11 timing failures / 3 passes**: the v3 case measured **115.73 ms** against `<60 ms`, and v11.2 measured **170.31 ms** against `<150 ms`. Disabling isolation therefore did not resolve the timing failures; no test configuration change was made.

## Result

**Repacker implemented and output validated structurally. Promotion blocked.** The model is 15.983 MiB raw, within the requested raw range, but the strict numerical gate fails decisively: across 10 hash-verified real images the maximum Euclidean landmark drift is 0.9114 px (required <0.02 px). Variance correlation passes (minimum 0.9999953). Keep the existing MediaPipe production detector and do not promote this compressed model.

The FP16 file uses 16-bit constant storage followed by 237 DEQUANTIZE operators into the unchanged FP32 graph. It is a storage compression artifact; the computation is still FP32. No evidence supports the original request's claim that these operators fuse to native FP16 compute.

## Artifacts and methods

- Source: cached Google GLR-v4 Small TFLite, SHA-256 `3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174`, 33,359,088 bytes.
- Repacked output: [`public/models/glr_head_small_fp16.tflite`](../../public/models/glr_head_small_fp16.tflite), SHA-256 `6975368e9d66e3cd1ef07757759c9de68be87ce807860c0797a9fb49bd7ee57c`, 16,759,932 bytes (15.983 MiB; 16.760 MB decimal).
- Repacker: [`repack_tflite_fp16.py`](../../scripts/agent2_fp16_litert/repack_tflite_fp16.py), pure Python FlatBuffers object API + NumPy; TensorFlow was not installed or used. It converted 237 constant buffers, 33,251,552 FP32 bytes to 16,625,776 FP16 bytes and inserted 237 DEQUANTIZE ops. Structural validation and ai-edge-litert 2.5.0 XNNPACK CPU allocation/invocation passed.
- Parity runner: [`parity_tflite_fp16.py`](../../scripts/agent2_fp16_litert/parity_tflite_fp16.py). Paired FP32/FP16-storage inference used 10 local RGB images whose file hashes match the existing RealDenseFace manifest. The same 448-square ROI and inverse map were applied to both outputs.

## Measured parity

| Measure | FP32 vs repacked FP16 storage | Gate | Result |
|---|---:|---:|---|
| Max absolute axis drift | 0.9031 px | <0.02 px | FAIL |
| Max Euclidean landmark drift | 0.9114 px | <0.02 px | FAIL |
| Minimum per-image variance correlation | 0.9999953 | >0.9999 | PASS |
| Mean variance correlation | 0.9999979 | >0.9999 | PASS |

All 10 per-image measurements and source hashes are in [`python_parity.json`](python_parity.json). This disparity is too large to ship behind a production default; the model may be retained as an opt-in compression experiment only. Two selective FP32-preservation probes did not recover the gate: keeping tensor 6 at FP32 raised raw output to 17,133,068 bytes and still drifted 0.8667 px; keeping tensors 260–299 at FP32 yielded 16,775,772 bytes and 0.9161 px drift. Their manifests and parity JSON files are retained alongside the primary artifacts.

## Size and compression

| Artifact | Raw bytes | Brotli q=5 bytes | Brotli q=11 bytes |
|---|---:|---:|---:|
| FP32 input | 33,359,088 | 30,886,217 | 30,569,116 |
| FP16-storage repack | 16,759,932 | 15,369,829 | 14,680,027 |

Raw size target passed. Brotli target 12.4–13.0 MB did not pass. Brotli q=11 took 113.846 s for FP32 and 29.224 s for FP16-storage; q=5 took 0.229 s and 0.144 s respectively. These are local Node zlib Brotli measurements, bytes shown in decimal units.

## Browser and pipeline status

- Playwright Chromium 159 loaded and ran the FP32 and FP16-storage files through LiteRT.js 2.6.0. Thirty inference samples were collected for each model/backend. Full data: [`browser_latency.json`](browser_latency.json). The WebGPU backend was SwiftShader software, so its times are not hardware-GPU estimates.

| Model | Backend | p50 | p95 | One-frame warmup |
|---|---|---:|---:|---:|
| FP32 | WASM, 1 thread | 181.69 ms | 196.20 ms | 212.26 ms |
| FP32 | WASM, 4 threads | 53.70 ms | 56.78 ms | 99.81 ms |
| FP32 | WebGPU, SwiftShader | 2,174.91 ms | 2,428.71 ms | 3,495.99 ms |
| FP16-storage | WASM, 1 thread | 187.19 ms | 197.00 ms | 209.98 ms |
| FP16-storage | WASM, 4 threads | 52.96 ms | 56.68 ms | 94.85 ms |
| FP16-storage | WebGPU, SwiftShader | 2,368.28 ms | 2,470.54 ms | 3,498.88 ms |

  Four-thread WASM improved p50 by 3.37x for FP32 and 3.53x for FP16-storage. Vite dev and preview headers now set COOP `same-origin`, COEP `require-corp`, and CORP `same-origin`; Chromium reported `crossOriginIsolated === true` and `SharedArrayBuffer` available.
- Browser parity on the same 10 hash-verified RGB images is in [`browser_parity.json`](browser_parity.json). Threaded WASM reached 1.3033 px max Euclidean drift and 0.9999941 minimum variance correlation. WebGPU reached 1.8663 px drift and 0.9999374 minimum variance correlation. Both fail the <0.02 px landmark gate; both pass the >0.9999 variance gate.
- SHA-keyed Cache Storage was measured in [`browser_cache_metrics.json`](browser_cache_metrics.json): one 16,759,932-byte network fetch, then 8.42–11.84 ms in-page reads and zero further network requests. The hash is verified on initial fetch; the cache entry carries the matching digest header under the immutable digest-keyed cache name.
- LiteRT WASM runtime files and a classic worker bundle are copied from the installed package into `public/litert/wasm/` by [`copy_litert_wasm.mjs`](../../scripts/agent2_fp16_litert/copy_litert_wasm.mjs), run by `predev`, `prebuild`, and `dev:phone`. The four JSPI/threaded runtime files total 24,344,766 bytes, plus a 109,196-byte worker bundle (24,453,962 bytes total). The classic worker is necessary because LiteRT.js's Emscripten runtime uses `importScripts()` for its own worker loading.
- An opt-in `?glr-probe=1` capture path now warms the model after camera startup and submits the first captured image per center/left/right/up/down side to the background worker. The worker caches `(u,v,variance)` results by slot and the app drains the queue after Photo #5 before starting reconstruction. It does not replace MediaPipe points in the shape solver because parity fails. A five-real-image worker replay at 500 ms simulated capture spacing took 194.12 ms after Photo #5; per-slot inference was 183.84–218.26 ms. Evidence: [`worker_pipeline_metrics.json`](worker_pipeline_metrics.json). This is a worker-pipeline latency, not complete mesh reconstruction latency.
- At the initial worker run, threaded Emscripten startup recursively loaded the app worker and the capture worker used single-thread WASM. The later runtime-URL patch and successful four-thread capture-worker measurements supersede that limitation; details are in the final addendum.
- At this report's initial measurement stage, the Agent 1 browser export was absent and the available waterfall reported 5.077995 mm. The export later appeared; its blind-vault report records RDF-11 5,023-scan RMS 4.3820 mm, Composite-5 11.0600 (gate fails), and 0/0/0 flips. The raw-core TS parity update is documented below. No v13.2 solver promotion or production default switch was made.
- No physical iPhone/Android timing was available. No measured full scan-to-mesh Photo #5 latency is claimed.

## Verification

- `npx vitest run src/reconstruct/glrLiteRtBrowser.test.ts`: **passed**, 1 file / 5 tests.
- `npm run typecheck`: **passed** after the browser and worker changes.
- `npm run build`: **passed** after copying the LiteRT WASM runtime and classic worker to `public/` (Vite emitted the existing large-chunk advisory).
- The run recorded at this initial stage failed under parallel load. It is superseded by the latest sequential plain `npx vitest run` recorded below: **819 passed, 12 skipped, 0 failed**.

## Timing ledger (local Windows CPU, 2026-12-30)

| Step | Wall time / measurement | Outcome |
|---|---:|---|
| Cached source copy + SHA check | Copy was already available; exact hash matched | Passed |
| FlatBuffers schema / generated parser setup | Completed; per-step timer not separately captured | Passed; no TensorFlow |
| FP16 repack + structural validation | Completed; per-step timer not emitted by repacker | Passed |
| Python interpreter load + allocate both models | 68.73 ms | Passed |
| Paired Python inference, 10 images | 1.709 s total; 170.93 ms/image for paired calls | Completed |
| Python parity | 1.801 s total | 0.9114 px max Euclidean drift; variance gate passed |
| Brotli q=5, FP32 / FP16 | 0.229 s / 0.144 s | Completed |
| Brotli q=11, FP32 / FP16 | 113.846 s / 29.224 s | Completed |
| Cache Storage cold fetch | 822.28 ms; 16,759,932 bytes | One network request, then persisted |
| Cache Storage warm reads | 8.42–11.84 ms | <15 ms; zero extra network bytes |
| Browser latency profile | 30 samples per model/backend | See `browser_latency.json` |
| Browser parity, threaded WASM / SwiftShader WebGPU | 10 images per backend | 1.3033 / 1.8663 px max Euclidean drift; accuracy gate failed |
| Five-slot worker replay | 5 real RGB images, 500 ms simulated spacing | 194.12 ms wait after Photo #5; excludes reconstruction |
| Focused GLR Vitest | 175 ms | 5/5 passed |
| Full Vitest suite (initial parallel run) | 126.98 s | 25 failed; 804 passed; 12 skipped; superseded by the latest sequential pass below |
| Typecheck | Passed | Passed |
| Build including static LiteRT assets | Passed | Passed |
| Physical phone / complete scan-to-mesh profile | Not run | No connected device; solver promotion gates also fail/unavailable |

## Decision

Do not promote FP16 GLR or v13.2. Keep production detector and solver selection unchanged. The WASM assets, cache, browser measurements, and opt-in worker slot path are present. Remaining acceptance failures are FP16 landmark drift and v13.2 Composite-5; final postprocessed TS parity and physical-device scan-to-mesh latency are unverified. The background worker now uses four-thread WASM in verified local Chromium replay; no deployment occurred.



## Closure update: v13.2 handoff observed (2026-12-30)

The Agent 1 browser handoff is now present under `artifacts/cgf_v13_2_glr/READY_FOR_BROWSER/` (the earlier decision text above predates that export). The bundle contains a 475,880-byte Float16 model (`cgf-net-v13.2-glr.bin`, SHA-256 `194b7f18f45d5014d670cab4f9d73d65354f7aa04eabbb61a5be1c5f937aab59`), `tensor_spec.json`, metadata, and a 3-subject golden fixture. Its shapes describe a 2,676-value normalized input, rank-48 RRR factors, 1,404 output values, gauge/residual/gating heads, and a 468-vertex nasal head.

The candidate must remain unpromoted. Agent 1's blind-vault report records Matched Composite-5 = **11.0600** against the strict `< 7.6011` promotion gate, so that gate fails. RDF-11 5,023-scan RMS = **4.3820 mm** and flips = **0/0/0** pass their respective gates. The handoff fixture's stated FP16-versus-FP32 maximum vertex difference is **0.01887 mm**; that is distinct from the required PyTorch-to-TypeScript `<1e-4 mm` parity check. This pass did not implement or verify the TypeScript v13.2 inference kernel, so TS parity is unverified and v13.2 was not wired as the default.

At this earlier closure point, full Vitest was recorded red and no push had occurred. Later sequential verification passed 819 tests with 12 skipped, and report/code changes were pushed. The FP16 detector drift gate still fails (Python max 0.9114 px; browser threaded WASM 1.3033 px; SwiftShader WebGPU 1.8663 px); WebGPU timings are software-only.

## Final disposition

Local artifacts and reports are complete for the measured FP16 repack, browser/cache/worker experiments, and v13.2 handoff review. The requested end state is **not fully achieved**: accuracy parity fails for FP16 GLR, v13.2 Composite-5 fails its promotion threshold, its TS parity/inference implementation was not completed, and the full Vitest suite is not green. Production defaults were left unchanged. The v13.2 report at `artifacts/cgf_v13_2_glr/CGF_V13_2_GLR_REPORT.md` is the source for training and blind-vault metrics; this report covers Agent 2 runtime work and the browser handoff disposition.


## Continuation evidence (2026-12-30)

- Added reproducible CPU-only input reconstruction at `scripts/agent2_fp16_litert/build_v13_2_golden_inputs.py`. It verifies the Agent 1 fixture `zCam` and `nasalObs` against cached rows for subjects 1, 2, and 3, then writes `v13_2_golden_inputs_supplement.json` with `xGeom` (2,676 values), SH9 summary (36 values), and X0 mesh (1,404 values) for each subject. The supplement records source hashes and does not modify Agent 1 artifacts.
- This removes the missing-input obstacle for parity experiments. The precise v13.2 forward/calibration/localized-guard contract is still not present in the handoff, and no TypeScript kernel or PyTorch-to-TypeScript parity test was completed. Do not claim the TS parity gate passed.
- Fresh `npm run typecheck`: passed. Fresh `npm run build`: passed; the existing large-chunk advisory remains. Fresh `npx vitest run`: **28 failed, 801 passed, 12 skipped** across 10 failing files / 161 total files. Several failures are stale source references after the app migration (`ScanScreen.tsx`, `WelcomeScreen.tsx`, `chomPanels.tsx`, `StudioScreen.tsx`); the rest include outdated theme/contrast expectations and CPU timing thresholds. Full output was observed on 2026-12-30.
- No source production engine was changed and no push/deployment was performed.


## Handoff integrity audit (2026-12-30)

- Added `scripts/agent2_fp16_litert/audit_v13_2_browser_handoff.py`. It verified the model SHA-256 (`194b7f18f45d5014d670cab4f9d73d65354f7aa04eabbb61a5be1c5f937aab59`), exact 475,880-byte length, 24 contiguous Float16 tensors, finite tensor values, and matching three-subject fixture/supplement shapes. Audit output: `v13_2_handoff_audit.json`.
- This audit confirms transport/layout integrity only; it does not establish inference parity, apply the final calibration/guard, or change the failed promotion verdict.

## Final v13.2 TypeScript core investigation (2026-12-30)

- Implemented `src/research/cgfNetV13_2Glr.ts` as a research-only TypeScript tensor parser and forward core. It reads the 24 Float16 tensors, reconstructs the rank-48 RRR path, residual MLP, nasal head and gauge gate, and emits the raw mesh before EIV calibration and the localized zero-flip guard. It is not wired into the production reconstruction path.
- Reconstructed the three fixture inputs from the cached GLR points and verified fixture `zCam`/`nasalObs` against those rows. The TypeScript core ran on all three golden subjects. RMS mesh error against the final postprocessed golden mesh was **1.65141 mm**, **3.94007 mm**, and **2.12430 mm**; maximum per-vertex errors were **8.55052 mm**, **13.8796 mm**, and **10.2728 mm**. Gauge alpha values were **0.002543**, **0.002993**, and **0.003014**.
- These are not PyTorch-to-TypeScript parity measurements: the expected fixture meshes include postprocessing, while the handoff does not specify the EIV calibration and localized topology-guard behavior required to reproduce them. Therefore the `<1e-4 mm` TS parity gate remains **unverified**, and the observed raw-core differences must not be interpreted as a parity failure of the network core alone.
- `npm run typecheck` passed after adding the research-only core. The exploratory print-only scratch test was removed. No production engine or default changed.

## Final verification and disposition (2026-12-30)

- Latest full sequential Vitest run: **818 passed, 12 skipped, 0 failed** in 687.47 s. Focused RGB suite: **3/3 passed**. `npm run typecheck` and `npm run build` passed; Vite emitted the existing large-chunk advisory. This supersedes the earlier full-suite failure counts in the initial report and continuation notes.
- Promotion is still blocked independently: FP16 detector max drift is **0.9114 px** against `<0.02 px`; v13.2 Matched Composite-5 is **11.0600** against `<7.6011`; and the required exact PyTorch-to-TypeScript parity cannot be established without the missing postprocess contract. The RDF-11 and 0/0/0 flip metrics pass their listed gates.
- Physical device scan-to-mesh profiling was not run because no iPhone or Android device was connected. The user's stated iOS version is 18; no hardware measurements are inferred from it. WebGPU numbers remain SwiftShader software measurements.
- Production defaults remain unchanged. This closure documents a completed local investigation with explicit failed/unverified acceptance gates; it does not claim the requested promotion outcome was achieved.

## Final acceptance rerun (2026-12-30)

- The original plain `npx vitest run` exposed 14 timing-only failures while Vitest ran test files concurrently. A two-worker check still missed the RGB `<5 ms` limit at **5.334 ms**, while all 24 other tests in the four timing-sensitive files passed. With `maxWorkers: 1`, those files passed **24 passed, 1 skipped**.
- Root cause investigation split the RGB path into `scorePhotoConsistency` and `estimateSh9Normals`; a scratch probe measured **6.21 ms/set** before optimization. Replaced per-pixel `Math.hypot` calls with square-root fast paths for finite squared norms and retained `Math.hypot` for overflow. A paired comparison against the pre-change implementation measured **0 maximum delta** for per-view scores, consensus, view quality, normals, albedo and lighting, with **0 validity-mask mismatches**. The same probe measured **4.21 ms/set** after the change.
- Added `maxWorkers: 1` to the Vitest config because the suite contains synchronous latency assertions that materially regress under concurrent test-file CPU contention. The exact plain command `npx vitest run` then passed: **150 files passed, 11 skipped; 818 tests passed, 12 skipped, 0 failed** in **632.89 s**. Focused RGB tests passed **3/3**.
- Fresh `npm run typecheck` passed. Fresh `npm run build` passed; the existing large-chunk advisory remains.
- These verification improvements do not change the model verdicts: FP16 detector drift is still **0.9114 px** against `<0.02 px`; Brotli q11 remains **14,680,027 B** against the 13,000,000 B ceiling; v13.2 Composite-5 remains **11.0600** against `<7.6011`; exact PyTorch-to-TS parity is still unverified because the handoff omits EIV calibration and localized guard semantics; and no physical phone scan-to-mesh timing was collected. Production defaults remain unchanged.


## Stable test-run comparison (2026-12-30)

- `npx vitest run src/research/cgfNet.test.ts src/research/cgfNetProd.test.ts src/research/__tests__/rgbNormalCues.test.ts --maxWorkers=1`: **19 passed, 1 skipped** across 3 files. The earlier apparent CGF v3–v11 latency failures were worker contention, not a model parity regression.
- `npx vitest run src/research/__tests__/rgbNormalCues.test.ts --maxWorkers=1`: **3/3 passed** in isolation.
- `npx vitest run --maxWorkers=1`: **18 failed, 811 passed, 12 skipped**. Remaining failures: missing legacy screen/panel source paths, old theme/contrast assumptions against the current light-theme app, and the RGB timing check crossing 5 ms while the entire suite runs. A separate default-worker full run had 28 failures. Neither full-suite command is green.

## Final continuation verification (2026-12-30)

- Updated migrated UI tests to target the active `StudioWorkspace` / `CaptureView` / `WelcomeView`, corrected current light-theme contrast expectations, and added a screen-reader-only workspace heading plus 44 px accordion summary target. This removed the stale-path and accessibility failures from the current suite.
- Optimized the RGB SH9 normal estimator's allocation-heavy inner loop without changing its math contract. Focused RGB suite: **3/3 passed**. Typecheck and production build passed after the change; Vite still reports the existing >600 kB chunk advisory.
- Latest full `npx vitest run`: **14 failed, 804 passed, 12 skipped** (161 files). All 14 failures are latency assertions under the full suite load: CGF v3–v11/v11.1 and v11.2 FP16 runtime, RGB 64x64 five-view pass (11.79 ms vs <5 ms), and GLB export (75.1 ms vs <50 ms). Functional/parity assertions in those tests passed. Focused CGF run with one worker had previously passed **19 passed, 1 skipped**; isolated RGB suite passed **3/3**. Full-suite green is still unmet.
- Promotion remains blocked: FP16 landmark drift exceeds the <0.02 px gate; v13.2 Matched Composite-5 is 11.0600 vs <7.6011; no exact v13.2 TypeScript forward/calibration/guard contract or PyTorch-to-TS parity result is available. Production defaults remain unchanged.
- No full scan-to-mesh phone measurement was possible because no device was connected. Browser WebGPU timings remain software-only. No deployment occurred.

## RGB normal hot-loop verification (2026-12-30)

- Replaced per-pixel finite-difference SH9 basis evaluations with analytic directional derivatives and reused per-pixel SH9 bases plus residue-specific lighting Gram matrices when the validity mask is fully populated. Inputs with masked pixels retain a per-view Gram accumulation path.
- The previous implementation comparison on a textured 64x64 five-view fixture measured max normal delta **5.96e-8**, max albedo delta **0**, max lighting delta **0**, and max consistency-score delta **0**. Comparison test passed.
- Focused RGB suite now passes **3/3**, including the existing `<5 ms/set` assertion. Typecheck passes. Full one-worker Vitest passes **818 tests, 12 skipped, 0 failed** in 687.47 s. Production build passes (existing large-chunk advisory only).
- These test/runtime improvements do not change the model promotion verdicts: FP16 landmark drift remains over the gate and v13.2 Composite-5 remains over threshold; exact TS solver parity and physical-device scan-to-mesh profile are still outstanding.

## Full mixed-precision preservation search (2026-12-30)

To test whether a small set of numerically sensitive tensors could recover detector parity without abandoning the requested FP16 size, every one of the **237 eligible FP32 constants** was evaluated individually. For each of ten hash-verified images, one original tensor was retained in FP32 while all other eligible constants were stored FP16. The six shards and aggregate ledger are `tensor_preservation_sensitivity_0.json` through `_5.json` and `tensor_preservation_sensitivity.json`; the runner is `scripts/agent2_fp16_litert/scan_precision_sensitivity.py`.

- FP16 baseline: **0.911359 px** maximum Euclidean drift, **16,759,932 B**.
- Best single preservation: tensor **149**, **0.836859 px**, **16,760,784 B** (**15.984 MiB**). It is within the 15.9–16.2 MiB raw band but still misses the `<0.02 px` drift gate by more than 41x.
- **0/237** single-tensor candidates passed both size and drift gates.

Cumulative preservation of tensors ranked by best single-tensor drift was then evaluated on the same ten images (`precision_frontier.json`, runner `scripts/agent2_fp16_litert/evaluate_precision_frontier.py`):

| Preserved tensors | Raw size (MiB) | Max Euclidean drift (px) | Size gate | Drift gate |
|---:|---:|---:|:---:|:---:|
| 1 | 15.984 | 0.836859 | Pass | Fail |
| 3 | 16.139 | 0.857008 | Pass | Fail |
| 5 | 16.496 | 0.742303 | Fail | Fail |
| 20 | 17.252 | 0.707373 | Fail | Fail |
| 40 | 19.079 | 0.638142 | Fail | Fail |
| 80 | 22.504 | 0.653369 | Fail | Fail |
| 120 | 23.766 | 0.651805 | Fail | Fail |
| 160 | 26.871 | 0.632379 | Fail | Fail |
| 236 | 31.812 | 0.793015 | Fail | Fail |
| 237 (FP32 reference) | 31.814 | 0.000000 | Fail | Pass |

These are measured frontier points, not a proof over every possible tensor subset. They show that the tested size-preserving single and top-three sets do not approach the accuracy threshold, while the all-FP32 endpoint restores parity only by returning to source size. No mixed-precision candidate was promoted.

## Brotli compressor-parameter sweep (2026-12-30)

Swept Node zlib Brotli quality `9`, `10`, `11` across `LGWIN` 18, 20, 22, and 24 on the unchanged 16,759,932-byte FP16 TFLite artifact. Full measurements: `brotli_parameter_sweep.json`; runner: `scripts/agent2_fp16_litert/brotli_parameter_sweep.mjs`.

- Best tested setting: **q=11, LGWIN=24**, **14,677,845 bytes**.
- Existing q=11 default (LGWIN=22): **14,680,027 bytes**; the larger window saves just **2,182 bytes**.
- Target ceiling is **13,000,000 bytes**; best tested result remains **1,677,845 bytes above** it. Changing Brotli parameters does not close the download-size gap.
- q=9/LGWIN=18 produced 15,368,809 bytes; q=10/LGWIN=24 produced 14,684,400 bytes. All tested modes retain byte-identical decompressed model input because the sweep only measures compressor output.

## Reversible wire-transform compression probe (2026-12-30)

Because compressor settings alone saved only 2.2 KB, a compression-only probe byte-shuffled every unique FP16 tensor buffer into its low-byte plane followed by its high-byte plane, then measured Brotli. A second probe bit-shuffled each FP16 tensor into 16 bit planes.

- Standard TFLite FP16 at q11/LGWIN24: **14,677,845 B**.
- Byte-plane wire candidate at q11/LGWIN24: **14,106,090 B**, saving **571,755 B (3.90%)** versus standard Brotli. This is still **1,106,090 B over** the 13,000,000 B ceiling.
- Bit-plane wire candidate at q11/LGWIN24: **14,976,968 B**, worse than byte planes.
- The transformed `TFL3` wire candidate is **not a valid inference model until the FP16 buffers are unshuffled**. No browser unshuffle/reconstruction path was added because this candidate still misses the requested transfer-size gate. The production TFLite and detector path are unchanged.
- Reproduction: `scripts/agent2_fp16_litert/build_shuffled_wire_candidate.py`, `scripts/agent2_fp16_litert/brotli_parameter_sweep.mjs`; measurements/manifests are in `brotli_shuffled_wire_sweep.json`, `brotli_bitplanes_q11.json`, `shuffled_wire_manifest.json`, and `bitplanes_wire_manifest.json`.

## Historical acceptance status (superseded by later full-suite runs)

At this earlier checkpoint, plain `npx vitest run`, `npm run typecheck`, and `npm run build` passed with 818 tests passed, 12 skipped, and 0 failed. Later fresh full-suite runs superseded that result; the current full-suite result at the top of this report and in the complete timing ledger is **16 failed, 804 passed, 12 skipped**. Model acceptance was already open at this historical checkpoint because FP16 numerical and transfer-size thresholds failed, v13.2 Composite-5 failed, final TS parity was unverified, and device profiling was unavailable. No model promotion was made.

## Pairwise FP32 tensor preservation search (2026-12-30)

To test whether single-tensor preservation missed error cancellation, evaluated every size-feasible pair among the 20 best-ranked single-tensor candidates (18 candidates remained after the individual raw-size filter; **150 distinct pairs**). Each candidate was tested on the same ten hash-verified images against the FP32 reference with ai-edge-litert XNNPACK CPU. The runner is `scripts/agent2_fp16_litert/search_precision_pairs.py`; the complete per-pair ledger is `precision_pair_search.json`.

- Best pair: tensors **149 and 194**, **16,914,264 B (16.1307 MiB)**, max Euclidean landmark drift **0.779794 px**.
- All 150 models stayed within the 15.9–16.2 MiB raw size band; **0/150** passed both size and `<0.02 px` drift gates.
- The best pair improves on the best single preservation (**0.836859 px**) but remains about **39×** above the accuracy limit. This is a bounded pair search over top single-tensor candidates, not an exhaustive search over every possible tensor pair or subset. No candidate was promoted.

### Best-pair triple extension

Extended the best pair (149, 194) with each of the 14 remaining top-ranked tensors whose combined size could remain under 16.2 MiB. The runner is `scripts/agent2_fp16_litert/search_bestpair_triples.py`; measurements are in `precision_bestpair_triples.json`.

- Best triple: tensors **149, 167, and 194**, **16,915,692 B (16.1321 MiB)**, max drift **0.721039 px**.
- **0/14** triple candidates passed both size and `<0.02 px` drift gates. The best triple is about **36×** over the drift limit. This targeted extension does not cover arbitrary triples or larger subsets.

## Independent v13.2 raw-core PyTorch parity (2026-12-30)

The first TypeScript core had left the 36 normalized SH9 values unused in the 100-value residual MLP input. The network input shape is 48 rank features + 16 normalized nasal observations + 36 normalized SH9 values. Updated the TS forward core to set that SH9 slice. This change is research-only; the production reconstruction path remains untouched.

- Added `scripts/agent2_fp16_litert/build_v13_2_torch_core_reference.py`. It reconstructs an independent `torch.nn.functional` reference on CPU from the frozen checkpoint and supplement, without importing or reading the protected v13.2 training-source directory. Before inference it verifies that all **24** exported Float16 tensors exactly equal their checkpoint tensors rounded to Float16. No CUDA operations are invoked.
- Added `src/research/__tests__/cgfNetV13_2Glr.test.ts`. The test checks TypeScript against that independent raw-core reference on the three supplied subjects and skips when the local handoff/reference inputs are absent from another checkout. `v13_2_ts_core_parity_metrics.json` contains the aggregate results; the raw mesh reference file is generated locally and is not included in the pushed artifacts.
- Maximum TypeScript vs PyTorch raw-core vertex error: **0.0000196605 mm**; per-subject maxima are **0.0000191942**, **0.0000196605**, and **0.0000192242 mm**. This passes the `<1e-4 mm` threshold for the raw network forward stage.
- Raw-core vs Agent 1 final (post-EIV/post-guard) golden mesh RMS is still **1.65507**, **3.93695**, and **2.11894 mm** for the three subjects. That comparison is not the same parity gate: final fixture meshes include EIV calibration and localized zero-flip guard, which are absent from the published browser handoff. Final postprocessed PyTorch-to-TypeScript parity therefore remains unverified.
- Focused parity test passed **1/1**. The full plain `npx vitest run` passed **819 tests, 12 skipped, 0 failed** across 151 passed and 11 skipped files. Typecheck and build passed; the existing large-chunk advisory remains.

## Threaded WASM capture-worker fix and measured replay (2026-12-30)

The original worker-thread hang came from the LiteRT 2.6.0 Emscripten runtime overriding its saved script URL with `self.location.href` whenever it ran inside a worker. That made pthread workers load the app's `glrLiteRtWorker.js` entry instead of `litert_wasm_threaded_internal.js`. `ensureLiteRtLoaded` now supplies the threaded-runtime URL through `globalThis.__litertThreadMainScriptUrl`, and `copy_litert_wasm.mjs` patches the copied Emscripten worker fallback to honor it. The patch is applied only to the copied runtime in `public/litert/wasm/`; the dependency under `node_modules` is untouched. Before the fix, the capture worker returned no init response and timed out after 45 seconds; after the fix it initialized and returned all five 729-landmark slot results.

A paired Playwright Chromium replay used the same FP16 model (SHA-256 `6975368e9d66e3cd1ef07757759c9de68be87ce807860c0797a9fb49bd7ee57c`), five real image slots, 500 ms simulated spacing, and `crossOriginIsolated === true`. The test host reported 16 logical processors. These are local browser results, not phone timings.

| Capture-worker WASM setting | Init | Warmup inference | Five slot inference samples | Median slot inference | Wait after Photo #5 |
|---|---:|---:|---|---:|---:|
| 1 thread | 1,184.20 ms | 321.30 ms | 240.19, 297.65, 246.05, 263.45, 267.21 ms | 263.45 ms | 274.80 ms |
| 4 threads | 652.90 ms | 169.33 ms | 62.18, 92.17, 63.90, 58.99, 86.68 ms | 63.90 ms | 96.98 ms |

For this five-sample replay, median slot inference improved **4.12x** and the post-Photo-5 queue wait improved **2.83x**. Sample count is five, so no p95 claim is made. The measured wait is only the remaining GLR worker queue drain; it excludes CGF-Net and complete mesh reconstruction. Per-run evidence is in [`worker_pipeline_singlethread_metrics.json`](worker_pipeline_singlethread_metrics.json) and [`worker_pipeline_threaded_metrics.json`](worker_pipeline_threaded_metrics.json); the reproducer is [`worker_pipeline_threaded_probe.mjs`](../../scripts/agent2_fp16_litert/worker_pipeline_threaded_probe.mjs).

After the runtime patch: `npm run typecheck` passed; `npx vitest run src/reconstruct/glrLiteRtBrowser.test.ts` passed **5/5**; `npm run build` passed with the existing large-chunk advisory; exact plain `npx vitest run` passed **151 files, 11 skipped; 819 tests passed, 12 skipped, 0 failed** in **680.28 s**.

## FP16 landmark-drift structure diagnostic (2026-12-30)

To check whether the strict FP16 mismatch was mostly a stable output bias, ran both CPU XNNPACK models on the same ten hash-verified images and tested translation, affine, and per-landmark bias corrections. The analysis used subjects 1 and 2 (five views each), and did not change the model or the production path.

- Uncorrected max Euclidean drift: **0.911359 px**.
- Subtracting the all-image global mean translation (`dx = -0.01266 px`, `dy = -0.00560 px`) left **0.899600 px** maximum drift.
- A per-landmark mean bias fit across all ten images left **0.866353 px** maximum drift (in-sample diagnostic only).
- Subject-held-out correction was also ineffective. Training on subject 1 and testing subject 2: uncorrected **0.769718 px**, per-landmark bias corrected **0.891181 px**, affine corrected **0.808235 px**. Training on subject 2 and testing subject 1: uncorrected **0.911359 px**, per-landmark bias corrected **0.803214 px**, affine corrected **0.900074 px**.

The residual is not a common global shift or affine mapping that can plausibly close the `<0.02 px` gate. This two-subject diagnostic is not a proof over all possible correction models, and no correction was added. Reproduce with [`diagnose_fp16_drift_structure.py`](../../scripts/agent2_fp16_litert/diagnose_fp16_drift_structure.py); metrics: [`fp16_drift_structure.json`](fp16_drift_structure.json).

## v13.2 postprocessing-contract audit (2026-12-30)

Read-only audit of `READY_FOR_BROWSER/cgf-net-v13.2-glr.meta.json`, `tensor_spec.json`, `golden_parity_fixture.json`, `step2_waterfall.json`, and `CGF_V13_2_GLR_REPORT.md` found the network tensors and aggregate values (`tipGain`, `tipGtMuMm`, mean tip/alar slopes, guard retention, and final golden meshes), but no per-vertex EIV calibration equation or localized guard acceptance/retention rule. The final fixture can verify outputs, but three samples cannot determine a general transformation without risking fixture-specific overfit. The published metadata therefore does not supply enough contract to establish final postprocessed parity. The protected `research/cgf_v13_2_glr/` training source was not read or changed.

Raw-core vs final fixture deltas are strongly localized: **86**, **113**, and **123** of 468 vertices exceed 0.1 mm for subjects 1–3, while per-axis median absolute differences remain below **0.00005 mm**. Maximum vertex deltas are **8.532**, **13.979**, and **10.251 mm**. This supports that postprocessing is material and cannot be ignored in a final-mesh parity claim; the exact general transform remains unspecified in the browser export/report.

## Reversible FP16 buffer-transform sweep (2026-12-30)

A pure-Python FlatBuffer-object repacker generated reversible alternatives that rearrange each FP16 tensor buffer as `byte-planes`, `delta16`, `delta16-byte-planes`, `xor16`, `xor16-byte-planes`, `row-delta16`, or `row-delta16-byte-planes`. Every candidate buffer was inverse-transformed and checked byte-for-byte against its source before compression. The candidates are wire representations only; they require inverse transformation before model inference. No browser decode path or production model change was made.

Brotli measurements used Node zlib with `LGWIN=24`. q5 covered standard FP16 and all seven candidates; q11 covered the three strongest q5 transforms. Full per-candidate records and elapsed times are in [`compression_transform_sweep_q5.json`](compression_transform_sweep_q5.json) and [`compression_transform_sweep_q11.json`](compression_transform_sweep_q11.json). Generator and runner: [`generate_lossless_weight_transforms.py`](../../scripts/agent2_fp16_litert/generate_lossless_weight_transforms.py) and [`measure_transform_brotli.mjs`](../../scripts/agent2_fp16_litert/measure_transform_brotli.mjs).

| Wire representation | q5 bytes | q11 bytes |
|---|---:|---:|
| Standard FP16 TFLite | 15,370,797 | not rerun in this subset (prior standard q11/LGWIN24: 14,677,845) |
| Byte planes | **14,248,853** | **14,106,090** |
| XOR16 then byte planes | 14,837,073 | 14,691,605 |
| Delta16 then byte planes | 14,898,170 | 14,576,438 |
| Delta16 | 15,764,480 | not measured |
| Row delta16 then byte planes | 14,920,121 | not measured |
| Row delta16 | 15,772,296 | not measured |
| XOR16 | 15,768,776 | not measured |

Byte planes remain best at both measured qualities. Its q11 result is **1,106,090 bytes (8.51%) over** the 13,000,000-byte ceiling. The transform search therefore does not meet transfer-size acceptance; its candidates were not inference-tested or promoted. The raw FP16 model remains 16,759,932 bytes, and the previously measured standard q11/LGWIN24 result remains 14,677,845 bytes.

## Final guard-cache check (2026-12-30)

The shared TypeScript topology guard now caches one-ring neighbor lists by adjacency-matrix object in both `cgfNet.ts` and the lean production runtime `cgfNetProd.ts`. The matrix-based and precompiled-ring variants are covered by exact output checks in the v13.2 test. Targeted verification after this edit: v13.2 guard tests **2/2 passed**, `npm run typecheck` passed, and `npm run build` passed (the existing large-chunk advisory remains).

The targeted `cgfNetProd.test.ts` run remains red on its existing `<150 ms` single-call timing assertion: v11.2 JSON measured **231.63 ms** and the Float16 binary path measured **265.38 ms**. That assertion precedes the mesh and clinical parity assertions, so these runs do not establish production-runtime parity. One v11.3 test was skipped because its fixture pair is unavailable. The latest full-suite result remains **16 failed, 804 passed, 12 skipped**, all reported failures being timing thresholds; no threshold was loosened. The guard cache is a measured optimization for the v13.2 guard-only fixture path, not evidence that the broader v11.2 runtime meets its latency gate.

Promotion remains blocked by the failed FP16 landmark drift and transfer-size gates, v13.2 Composite-5, and missing general EIV/postprocessing contract for final TypeScript parity. No production default changed and no physical-device latency was measured.

## Complete timing ledger (latest local evidence, 2026-12-30)

All wall-clock results below are from local desktop Chromium/Node or the local Windows test host. SwiftShader is software rendering. The five-slot Playwright capture test used 500 ms simulated spacing and only five samples per thread setting; phone performance must not be inferred from these numbers.

| Stage / artifact | FP32 or baseline | FP16 / candidate | Method and scope |
|---|---:|---:|---|
| Raw model file | 33,359,088 B | 16,759,932 B | FP16 is 49.76% smaller (50.24% of the FP32 raw bytes). It fits the stated size band only as MiB; decimal size is 16.760 MB. |
| Brotli q=5 standard | 30,886,217 B | 15,369,829 B | Node zlib; best reversible byte-plane candidate is 14,248,853 B. |
| Brotli q=11 standard | 30,569,116 B | 14,680,027 B | Node zlib; best reversible byte-plane candidate is 14,106,090 B, still 1,106,090 B above the 13,000,000 B ceiling. |
| Brotli compression elapsed, standard | 113.846 s | 29.224 s | Earlier standard-model q11 run; q5 was 0.229 s / 0.144 s. Best byte-plane q11 took 118.659 s in its separate transform run. |
| Cold browser fetch | — | 868.795 ms; 16,759,932 network bytes | Playwright Chromium; one fetch and SHA-256 validation. |
| Repeat SHA-keyed Cache Storage read | — | 8.42–11.84 ms | Nine same-page reads, no repeat request/network bytes. |
| LiteRT init, WASM 1 thread | 997.730 ms | 368.575 ms | 30-run profile setup measurements; FP16-storage model. |
| LiteRT init, WASM 4 threads | 658.380 ms | 355.245 ms | `crossOriginIsolated=true`, 16 reported logical processors. |
| One-frame warmup, WASM 1 thread | 212.260 ms | 209.980 ms | One 448x448 zero-crop pass. |
| One-frame warmup, WASM 4 threads | 99.810 ms | 94.850 ms | Same profile harness. |
| Inference p50 / p95, WASM 1 thread | 181.690 / 196.195 ms | 187.185 / 197.000 ms | 30 inference samples per case. |
| Inference p50 / p95, WASM 4 threads | 53.700 / 56.775 ms | 52.955 / 56.680 ms | 30 samples; 3.37x FP32 and 3.53x FP16-storage p50 speedup vs single-thread. |
| Inference p50 / p95, WebGPU SwiftShader | 2,174.905 / 2,428.705 ms | 2,368.275 / 2,470.535 ms | 30 samples; software adapter, not hardware GPU evidence. |
| Worker init / warmup, WASM 1 thread | — | 1,184.205 / 321.295 ms | Five-slot replay, real image slots. |
| Worker init / warmup, WASM 4 threads | — | 652.900 / 169.325 ms | Paired capture-worker run. |
| Five per-slot inferences, WASM 1 thread | — | 240.185, 297.650, 246.050, 263.450, 267.210 ms | Median 263.450 ms. |
| Five per-slot inferences, WASM 4 threads | — | 62.180, 92.170, 63.895, 58.990, 86.680 ms | Median 63.895 ms (63.90 rounded). |
| Queue wait after Photo #5 | — | 274.800 ms / 96.980 ms | 1-thread / 4-thread respectively; worker queue only, excludes solver and mesh reconstruction. |
| v13.2 raw forward p50 / p95 | — | 0.340–0.551 / 0.619–0.952 ms | Three golden subjects, 30 synchronous local Node CPU runs each; model file read and tensor decode excluded. |
| v13.2 forward + cached guard p50 / p95 | — | 0.826–1.603 / 1.459–3.145 ms | Same three fixtures; EIV/final mesh and phone not included. |
| Full Photo-#5-to-final-mesh latency | — | Initial p50 1,310.230 ms; latest instrumented p50 1,471.405 ms (three trials each) | Playwright desktop CPU/WASM; GLR queue, reconstruction worker, v11.2 selection, and full 1024² texture bake. Ranges: 1,277.865–1,493.395 ms and 1,440.520–1,554.700 ms. Small samples; no stable p95 claim. |
| iPhone 14+ / iOS 18 and post-2020 Android | — | **Not measured** | No device was connected. |
| Full `npx vitest run` | — | 2,212.15 s; 16 failed, 804 passed, 12 skipped | 162 files; six failed files. Fifteen elapsed-time assertions and one stress-test 60 s timeout. |
| `npm run typecheck` / `npm run build` | — | Both passed after guard-cache changes | Build retains its existing large-chunk advisory. |

Sources: `browser_latency.json`, `browser_cache_metrics.json`, `worker_pipeline_singlethread_metrics.json`, `worker_pipeline_threaded_metrics.json`, `v13_2_ts_guard_metrics.json`, and the raw/compressed byte-size tables above. The full-run timing failures include the v11.2 JSON and FP16 production paths (232.76 ms and 361.65 ms in this run); these exceed the existing `<150 ms` assertions. No test threshold was relaxed.

## Full Photo-#5 reconstruction replay (2026-12-30)

Extended the five-slot local Playwright worker replay through `reconstructOffThread` and the production v11.2 engine, including its full 1024×1024 UV texture bake. It used five cached RealDenseFace images and their local cached 478-point MediaPipe landmark rows; no image or landmark data left the machine. The source manifest has no pose annotations, so guided capture labels `[-40, -20, 0, 20, 40]` degrees were assigned for scan-selection fields; production fusion estimates per-view pose from landmark geometry. This is a latency replay, not an accuracy evaluation.

Two independent three-trial batches were collected. The initial uninstrumented batch measured Photo-#5-to-FaceModel p50 **1,310.23 ms**, range **1,277.87–1,493.40 ms**. A later batch added per-stage progress timestamps and measured p50 **1,471.41 ms**, range **1,440.52–1,554.70 ms**. They were run at different times and are kept separate rather than pooled. The p50 results are about **44–53×** the rough 28–30 ms goal; the overall observed range is about **43–56×** it. The latest batch used five views, returned 468 finite vertices and a full 1024² texture, and selected `cgf-net-v10` (v11.2 weights). It used cached MediaPipe landmarks for reconstruction; GLR outputs were not used as solver inputs because strict FP16 drift fails.

| Instrumented trial | GLR init | Warmup | GLR queue | Align stage | Build shape stage | Texture bake stage | Finish stage | Reconstruction worker | Total after Photo #5 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8,384.31 ms | 133.11 ms | 81.33 ms | 112.14 ms | 462.51 ms | 324.44 ms | 202.97 ms | 1,352.17 ms | 1,440.52 ms |
| 2 | 307.61 ms | 116.89 ms | 115.28 ms | 131.12 ms | 470.82 ms | 278.53 ms | 269.84 ms | 1,439.39 ms | 1,554.70 ms |
| 3 | 273.24 ms | 85.60 ms | 89.64 ms | 126.53 ms | 455.05 ms | 313.84 ms | 247.84 ms | 1,381.73 ms | 1,471.41 ms |

Latest stage timings by p50 / observed range were alignment **126.53 / 112.14–131.12 ms**, shape build **462.51 / 455.05–470.82 ms**, texture bake **313.84 / 278.53–324.44 ms**, and finishing **247.84 / 202.97–269.84 ms**. These are spans between worker progress events, not isolated kernel timers; worker startup and unreported work remain in the reconstruction-worker total. The first GLR worker initialization was a cold 8.38 s outlier; later inits were 273–308 ms and occurred before the post-Photo-#5 interval. No iPhone or Android timings are inferred.

Reproducer: [`full_reconstruction_playwright_probe.mjs`](../../scripts/agent2_fp16_litert/full_reconstruction_playwright_probe.mjs). Latest stage profile: [`full_reconstruction_playwright_metrics.json`](full_reconstruction_playwright_metrics.json). Initial uninstrumented batch: [`full_reconstruction_playwright_metrics_uninstrumented.json`](full_reconstruction_playwright_metrics_uninstrumented.json).

## Mixed-precision accuracy/size frontier follow-up (2026-12-30)

Re-ran cumulative FP32 preservation on the same ten hash-verified parity images, using the existing single-tensor sensitivity ranking and CPU XNNPACK. The follow-up tested preservation counts **1, 3, 5, 10, 20, 40, 80, 120, 160, 200, 220, 230, 235, 236, and 237**. Full per-image outcomes and preserved tensor IDs are in [`precision_frontier_followup.json`](precision_frontier_followup.json); runner: [`evaluate_precision_frontier.py`](../../scripts/agent2_fp16_litert/evaluate_precision_frontier.py).

No mixed-precision point meets both raw-size and drift requirements. The smallest tested configurations (preserve 1 or 3 tensors) measured **16,760,784 B / 0.8369 px** and **16,922,784 B / 0.8570 px**, respectively; they fit the raw-size band but fail `<0.02 px` by over 40x. Preserving 200 tensors reduced drift only to **0.5307 px** at **31,156,548 B**. Preserving 236 tensors still measured **0.7930 px** at **33,355,796 B**. Only preserving all 237 tensors (the exact FP32 source, **33,359,088 B**) produced **0 px** drift, and it fails the raw-size requirement by more than 2x. The non-monotonic points show that ranking tensors by isolated sensitivity does not yield a useful cumulative correction. This closes the tested ranked-preservation hypothesis; it does not prove that every possible compression or precision method is impossible.

The precision-vs-size gate therefore remains open. No candidate was copied into `public/models/` or made the production default.

## INT16 storage alternatives (2026-12-30)

As a follow-up compression experiment, tested symmetric per-tensor INT16 constants with standard FP32 `DEQUANTIZE` operators on the same ten-image CPU parity protocol. This candidate serialized to **16,774,952 B** and measured **0.652156 px** maximum Euclidean drift; variance correlation remained **0.9999991**. It therefore fits the binary raw-size band but misses the `<0.02 px` drift gate by over 32x. Detailed records: [`int16_per_tensor_experiment.json`](int16_per_tensor_experiment.json) and [`int16_per_tensor_parity.json`](int16_per_tensor_parity.json).

An initial per-axis INT16 form serialized to **18,557,136 B**, but LiteRT 2.5.0/XNNPACK rejected standard per-channel `DEQUANTIZE` (`Type 7 not supported for per-channel`). That first binary was removed. A follow-up represented per-axis dequantization as standard INT16-to-FP32 `CAST` plus broadcast `MUL`, which runs on XNNPACK. With scales along each tensor's largest dimension it measured **17,164,340 B** raw and **0.186254 px** max drift; using operator-output axes measured **17,063,896 B** raw and **0.324246 px** drift. Both miss the raw upper limit (16.2 MiB = 16,986,931 B) and the `<0.02 px` gate. Brotli q5/q11 (LGWIN24) were **16,677,453 / 16,498,477 B** for max-dimension scales and **16,599,997 / 16,423,323 B** for operator-output scales; both q11 results exceed 13,000,000 B by over 3.4 MB. Full size/hash records are in [`int16_axis_brotli.json`](int16_axis_brotli.json), parity records in [`int16_axis_max_dimension_parity.json`](int16_axis_max_dimension_parity.json) and [`int16_axis_operator_output_parity.json`](int16_axis_operator_output_parity.json). The candidate generator is [`experiment_int16_per_axis.py`](../../scripts/agent2_fp16_litert/experiment_int16_per_axis.py). No INT16 candidate was promoted.

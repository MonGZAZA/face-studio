/**
 * Step 5 — Real Playwright Chromium @litertjs/core Benchmark (COOP/COEP, WebGPU vs Multi-Thread WASM vs Single-Thread WASM).
 * Serves @litertjs/core ESM/WASM + unmodified glr_head_small/model.tflite (31.81 MB, Apache-2.0) locally over HTTP
 * with Cross-Origin-Opener-Policy: same-origin & Cross-Origin-Embedder-Policy: require-corp.
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('d:/chom/node_modules/playwright');

const LITERT_DIR = 'd:/chom/node_modules/@litertjs/core';
const WASM_UTILS_DIR = 'd:/chom/node_modules/@litertjs/wasm-utils';
const MODEL_PATH = 'd:/chom/face-studio-glr-local/artifacts/agent2_glr_local/weights/v4_0/tflite/glr_head_small/model.tflite';
const OUT_JSON = 'd:/chom/face-studio/artifacts/cgf_v13_glr/step5_chromium_bench.json';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.tflite': 'application/octet-stream',
  '.json': 'application/json',
};

const TEST_HTML = `<!doctype html>
<html><head><meta charset="utf-8"><title>LiteRT.js Bench</title>
<script type="importmap">
{ "imports": { "@litertjs/wasm-utils": "/wasm-utils/dist/index.js" } }
</script>
</head>
<body>
<script type="module">
import * as litert from '/litert/dist/index.js';
window.__bench = async (opts) => {
  const { accelerator, nRuns } = opts;
  const result = {
    accelerator,
    crossOriginIsolated: self.crossOriginIsolated,
    sharedArrayBuffer: typeof SharedArrayBuffer !== 'undefined',
    hasWebGpu: typeof navigator !== 'undefined' && 'gpu' in navigator,
    ok: false,
    error: null,
    loadMs: null,
    compileMs: null,
    warmupMs: null,
    runsMs: [],
    p50Ms: null,
    p95Ms: null,
    outputShapes: [],
  };
  try {
    const t0 = performance.now();
    await litert.loadLiteRt('/litert/wasm/', { jspi: accelerator === 'webgpu' });
    result.loadMs = +(performance.now() - t0).toFixed(2);

    const t1 = performance.now();
    const model = await litert.loadAndCompile('/models/glr_head_small.tflite', { accelerator });
    result.compileMs = +(performance.now() - t1).toFixed(2);

    const dummy = new Uint8Array(448 * 448 * 3);
    for (let i = 0; i < dummy.length; i++) dummy[i] = (i * 13) & 255;

    const runOnce = async () => {
      const inp = new litert.Tensor(dummy, [1, 448, 448, 3]);
      const ts = performance.now();
      const outs = await model.run([inp]);
      const list = Array.isArray(outs) ? outs : Object.values(outs);
      const t0o = list[0];
      const moved = t0o.moveTo ? await t0o.moveTo('wasm') : t0o;
      const arr = moved.toTypedArray();
      const ms = performance.now() - ts;
      result.outputShapes = [arr.length];
      if (moved !== t0o) moved.delete();
      for (const o of list) o.delete?.();
      inp.delete();
      return ms;
    };

    result.warmupMs = +(await runOnce()).toFixed(2);
    for (let r = 0; r < nRuns; r++) {
      result.runsMs.push(+(await runOnce()).toFixed(2));
    }
    const sorted = [...result.runsMs].sort((a, b) => a - b);
    result.p50Ms = sorted[Math.floor(sorted.length / 2)];
    result.p95Ms = sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * 0.95) - 1)];
    model.delete?.();
    result.ok = true;
  } catch (err) {
    result.error = String(err && err.stack ? err.stack : err);
  }
  return result;
};
window.__ready = true;
</script>
</body></html>`;

function createServer() {
  return http.createServer((req, res) => {
    // Mandatory COOP/COEP headers for SharedArrayBuffer multi-threaded WASM
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');

    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/' || urlPath === '/index.html') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(TEST_HTML);
      return;
    }
    let filePath = null;
    if (urlPath.startsWith('/litert/')) {
      filePath = path.join(LITERT_DIR, urlPath.slice('/litert/'.length));
    } else if (urlPath.startsWith('/wasm-utils/')) {
      filePath = path.join(WASM_UTILS_DIR, urlPath.slice('/wasm-utils/'.length));
    } else if (urlPath === '/models/glr_head_small.tflite') {
      filePath = MODEL_PATH;
    }
    if (filePath && fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
      const ext = path.extname(filePath).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
      fs.createReadStream(filePath).pipe(res);
      return;
    }
    res.writeHead(404);
    res.end('Not found: ' + urlPath);
  });
}

async function main() {
  const server = createServer();
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  const url = `http://127.0.0.1:${port}/`;
  console.log(`[Bench] Serving at ${url}`);

  const results = { url, timestamp: new Date().toISOString(), backends: {} };
  const browser = await chromium.launch({
    headless: true,
    executablePath: 'C:/Users/User/AppData/Local/ms-playwright/chromium-1259/chrome-win64/chrome.exe',
    args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-features=Vulkan,WebGPU'],
  });

  try {
    for (const accel of ['wasm', 'webgpu']) {
      const context = await browser.newContext();
      const page = await context.newPage();
      page.on('console', (m) => console.log(`[page:${accel}:${m.type()}]`, m.text()));
      page.on('pageerror', (e) => console.log(`[pageerror:${accel}]`, e.message));
      await page.goto(url, { waitUntil: 'load' });
      await page.waitForFunction(() => window.__ready === true, { timeout: 15000 });
      const res = await page.evaluate((a) => window.__bench({ accelerator: a, nRuns: 5 }), accel);
      results.backends[accel] = res;
      console.log(`[Bench][${accel}]`, JSON.stringify({
        ok: res.ok,
        crossOriginIsolated: res.crossOriginIsolated,
        sharedArrayBuffer: res.sharedArrayBuffer,
        hasWebGpu: res.hasWebGpu,
        compileMs: res.compileMs,
        warmupMs: res.warmupMs,
        p50Ms: res.p50Ms,
        p95Ms: res.p95Ms,
        error: res.error ? res.error.slice(0, 220) : null,
      }));
      await context.close();
    }
  } finally {
    await browser.close();
    server.close();
  }

  fs.mkdirSync(path.dirname(OUT_JSON), { recursive: true });
  fs.writeFileSync(OUT_JSON, JSON.stringify(results, null, 2) + '\n', 'utf-8');
  console.log(`[Bench] Saved ${OUT_JSON}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

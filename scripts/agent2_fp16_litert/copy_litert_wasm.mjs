import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { build } from 'rolldown';
const source = resolve('node_modules/@litertjs/core/wasm');
const target = resolve('public/litert/wasm');
mkdirSync(target, { recursive: true });
for (const file of [
  'litert_wasm_jspi_internal.js', 'litert_wasm_jspi_internal.wasm',
  'litert_wasm_threaded_internal.js', 'litert_wasm_threaded_internal.wasm',
]) copyFileSync(resolve(source, file), resolve(target, file));
const threadedRuntimePath = resolve(target, 'litert_wasm_threaded_internal.js');
const threadedRuntime = readFileSync(threadedRuntimePath, 'utf8');
const workerScriptDirectoryFallback = '  _scriptName = self.location.href;';
if (!threadedRuntime.includes(workerScriptDirectoryFallback)) {
  throw new Error('Unexpected LiteRT Emscripten threaded runtime: worker script URL fallback was not found.');
}
writeFileSync(
  threadedRuntimePath,
  threadedRuntime.replace(workerScriptDirectoryFallback, '  _scriptName = globalThis.__litertThreadMainScriptUrl || self.location.href;'),
);
for (const unused of ['litert_wasm_compat_internal.js', 'litert_wasm_compat_internal.wasm', 'litert_wasm_internal.js', 'litert_wasm_internal.wasm']) {
  rmSync(resolve(target, unused), { force: true });
}
const workerDir = target;
await build({
  input: resolve('src/reconstruct/glrLiteRtWorker.ts'),
  platform: 'browser',
  output: { dir: workerDir, format: 'iife', entryFileNames: 'glrLiteRtWorker.js', codeSplitting: false },
});
console.log(`Copied LiteRT WASM and bundled classic worker to ${resolve('public/litert')}`);

import { copyFileSync, mkdirSync, rmSync } from 'node:fs';
import { resolve } from 'node:path';
import { build } from 'rolldown';
const source = resolve('node_modules/@litertjs/core/wasm');
const target = resolve('public/litert/wasm');
mkdirSync(target, { recursive: true });
for (const file of [
  'litert_wasm_jspi_internal.js', 'litert_wasm_jspi_internal.wasm',
  'litert_wasm_threaded_internal.js', 'litert_wasm_threaded_internal.wasm',
]) copyFileSync(resolve(source, file), resolve(target, file));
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

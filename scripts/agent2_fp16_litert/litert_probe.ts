import { loadAndCompile, loadLiteRt } from '@litertjs/core';
export async function probe(model: string | ArrayBuffer | Uint8Array, accelerator: 'wasm'|'webgpu') {
 await loadLiteRt('/litert/wasm/', {jspi:true});
 return await loadAndCompile(model,{accelerator});
}

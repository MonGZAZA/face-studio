import { readFile, writeFile } from 'node:fs/promises';
import { brotliCompress, constants } from 'node:zlib';
import { promisify } from 'node:util';
import { performance } from 'node:perf_hooks';

const compress = promisify(brotliCompress);
const modelPath = new URL('../../public/models/glr_head_small_fp16.tflite', import.meta.url);
const outputPath = new URL('../../artifacts/agent2_fp16_litert/brotli_parameter_sweep.json', import.meta.url);
const input = await readFile(modelPath);
const records = [];
for (const quality of [9, 10, 11]) {
  for (const lgwin of [18, 20, 22, 24]) {
    const start = performance.now();
    const result = await compress(input, { params: {
      [constants.BROTLI_PARAM_QUALITY]: quality,
      [constants.BROTLI_PARAM_LGWIN]: lgwin,
      [constants.BROTLI_PARAM_MODE]: constants.BROTLI_MODE_GENERIC,
    } });
    records.push({ quality, lgwin, inputBytes: input.length, brotliBytes: result.length,
      elapsedSeconds: (performance.now() - start) / 1000 });
    await writeFile(outputPath, JSON.stringify({ model: 'glr_head_small_fp16.tflite', records }, null, 2) + '\n');
    console.log(JSON.stringify(records.at(-1)));
  }
}

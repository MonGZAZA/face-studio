import { readFile, readdir, writeFile } from 'node:fs/promises';
import { basename, resolve } from 'node:path';
import { brotliCompress, constants } from 'node:zlib';
import { promisify } from 'node:util';

const compress = promisify(brotliCompress);
const standardPath = resolve('public/models/glr_head_small_fp16.tflite');
const paths = process.argv.slice(2).length
  ? process.argv.slice(2)
  : [standardPath, ...(await readdir(resolve('artifacts/agent2_fp16_litert/compression_transform_probe')))
    .filter((name) => name.endsWith('.tflite'))
    .sort()
    .map((name) => resolve('artifacts/agent2_fp16_litert/compression_transform_probe', name))];
const qualities = process.env.BROTLI_QUALITIES?.split(',').map(Number) ?? [5, 11];
const records = [];
for (const path of paths) {
  const input = await readFile(path);
  for (const quality of qualities) {
    const started = performance.now();
    const output = await compress(input, { params: {
      [constants.BROTLI_PARAM_QUALITY]: quality,
      [constants.BROTLI_PARAM_LGWIN]: 24,
      [constants.BROTLI_PARAM_MODE]: constants.BROTLI_MODE_GENERIC,
    } });
    const record = { mode: path === standardPath ? 'standard-fp16' : basename(path, '.tflite'), quality, inputBytes: input.length, brotliBytes: output.length, elapsedSeconds: (performance.now() - started) / 1000 };
    records.push(record);
    console.log(JSON.stringify(record));
  }
}
const qualitySuffix = qualities.join('-');
const outputPath = resolve(`artifacts/agent2_fp16_litert/compression_transform_sweep_q${qualitySuffix}.json`);
await writeFile(outputPath, `${JSON.stringify({ measuredUtc: new Date().toISOString(), lgwin: 24, records }, null, 2)}\n`);

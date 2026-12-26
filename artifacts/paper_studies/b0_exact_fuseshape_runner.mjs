import { createServer } from 'vite';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
const inputPath = process.argv[2], outputPath = process.argv[3];
const data = JSON.parse(await readFile(inputPath, 'utf8'));
const server = await createServer({configFile: resolve('vite.config.ts'), server:{middlewareMode:true}, appType:'custom', logLevel:'error'});
try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const out = new Float32Array(data.rows.length * 32 * 468 * 3);
  for (let si=0; si<data.rows.length; si++) {
    const views = data.rows[si].views.map(v => ({landmarks:Float32Array.from(v.landmarks.flat()), width:v.width, height:v.height, weight:v.weight}));
    for (let mask=1; mask<32; mask++) {
      const chosen = views.filter((_, vi) => mask & (1 << vi));
      const fused = fuseShape(chosen, {perspective:false, priorShape:thaiProfilePrior(), priorDepth:THIN_PRIOR_DEPTH});
      out.set(fused.positions, (si*32+mask)*468*3);
    }
    if ((si+1)%10===0) process.stdout.write(`exact fuseShape ${si+1}/${data.rows.length}\n`);
  }
  await writeFile(outputPath, Buffer.from(out.buffer));
} finally { await server.close(); }

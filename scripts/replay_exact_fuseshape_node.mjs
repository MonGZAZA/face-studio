import { readFile, writeFile } from 'node:fs/promises';
import { registerHooks } from 'node:module';

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (/^\.{1,2}\//.test(specifier) && !/\.[a-z]+$/i.test(specifier) &&
        context.parentURL?.endsWith('.ts')) {
      return nextResolve(specifier + '.ts', context);
    }
    return nextResolve(specifier, context);
  },
});

const { fuseShape } = await import('../src/reconstruct/fusion.ts');
const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await import('../src/reconstruct/populationPrior.ts');
const data = JSON.parse(await readFile(process.argv[2], 'utf8'));
const prior = thaiProfilePrior();
const options = { perspective: false, priorShape: prior, priorDepth: THIN_PRIOR_DEPTH };
const meshSize = 468 * 3;
const out = new Float32Array(data.rows.length * 6 * meshSize);
for (const [i, row] of data.rows.entries()) {
  const views = row.views.map(v => ({
    landmarks: Float32Array.from(v.landmarks.flat()), width: v.width, height: v.height,
    weight: v.weight, landmarkWeights: v.landmarkWeights ?? undefined,
  }));
  out.set(fuseShape(views, options).positions, i*6*meshSize);
  for (let omitted = 0; omitted < views.length; omitted++) {
    const subset = views.filter((_, view) => view !== omitted);
    out.set(fuseShape(subset, options).positions, (i*6+omitted+1)*meshSize);
  }
}
await writeFile(process.argv[3], Buffer.from(out.buffer));

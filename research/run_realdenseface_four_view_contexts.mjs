/**
 * Generate frozen four-view context reconstructions F(C) for every subject in
 * the RealDenseFace train (232) and validation (11) counterfactual splits.
 *
 * Each subject's baseline five-photo set yields five leave-one-out four-view
 * contexts (drop0..drop4). F(C) is reconstructed with the exact same frozen
 * Face Studio fuseShape options used for the five-photo candidates so that
 * signed counterfactual utility U(v, r | C) = E_r(F(C), G) - E_r(F(C U {v}), G)
 * measures only the marginal geometric effect of view v.
 */
import { createServer } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const root = resolve('research-data');
const digest = (b) => createHash('sha256').update(b).digest('hex');

const server = await createServer({
  configFile: resolve('vite.config.ts'),
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'error',
});

try {
  const { fuseShape } = await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const { thaiProfilePrior, THIN_PRIOR_DEPTH } = await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');

  const splits = [
    {
      name: 'train',
      altFile: 'realdenseface-train-alternative-five.json',
      lmFile: 'realdenseface-train-alt-face-studio-landmarks.json',
    },
    {
      name: 'validation',
      altFile: 'realdenseface-validation-alternative-five.json',
      lmFile: 'realdenseface-validation-24-face-studio-landmarks.json',
    },
  ];

  const output = {
    dataset: 'RealDenseFace-Ava256',
    protocol:
      'Frozen four-view leave-one-out contexts (drop0..drop4) from each subject baseline five-photo set. Production fuseShape with perspective=false and Thai profile prior, matching the five-photo alternative runners.',
    datasets: {},
  };

  for (const split of splits) {
    const altBytes = await readFile(resolve(root, split.altFile));
    const lmBytes = await readFile(resolve(root, split.lmFile));
    const altDoc = JSON.parse(altBytes);
    const lmDoc = JSON.parse(lmBytes);

    const landmarkMap = new Map();
    for (const row of lmDoc.rows) {
      if (row.detected && row.landmarks.length >= 468) {
        landmarkMap.set(`${row.subject}/${row.view}`, row);
      }
    }

    const rows = altDoc.datasets[split.name].rows;
    const outRows = [];
    for (const row of rows) {
      const sid = String(row.subject);
      const baseline = row.predictions.find((c) => c.id === 'baseline');
      if (!baseline || baseline.views.length !== 5) {
        throw new Error(`${split.name} subject ${sid}: missing 5-view baseline`);
      }
      const baseViews = baseline.views;
      const contexts = [];
      for (let drop = 0; drop < 5; drop++) {
        const ctxViews = baseViews.filter((_, i) => i !== drop);
        const observations = ctxViews.map((view) => {
          const lm = landmarkMap.get(`${sid}/${view}`);
          if (!lm) throw new Error(`${split.name} subject ${sid}: missing landmark for view ${view}`);
          const originalIndex = baseViews.indexOf(view);
          return {
            landmarks: Float32Array.from(lm.landmarks.flat()),
            width: lm.width,
            height: lm.height,
            weight: originalIndex === 0 ? 1.5 : 1,
          };
        });
        const fused = fuseShape(observations, {
          perspective: false,
          priorShape: thaiProfilePrior(),
          priorDepth: THIN_PRIOR_DEPTH,
        });
        contexts.push({
          id: `drop${drop}`,
          views: ctxViews,
          droppedBaselineView: baseViews[drop],
          positionsCm: Array.from(fused.positions),
          meanResidualCm: fused.meanResidualCm,
        });
      }
      outRows.push({
        subject: Number(sid),
        baselineViews: baseViews,
        contexts,
      });
      if (split.name === 'train' && outRows.length % 40 === 0) {
        console.log(`evaluated ${outRows.length}/${rows.length} ${split.name} 4-view contexts`);
      }
    }

    output.datasets[split.name] = {
      subjects: outRows.length,
      altManifestSha256: digest(altBytes),
      landmarkManifestSha256: digest(lmBytes),
      rows: outRows,
    };
    console.log(`completed ${split.name}: ${outRows.length} subjects x 5 contexts`);
  }

  const outPath = resolve(root, 'realdenseface-four-view-contexts.json');
  await writeFile(outPath, JSON.stringify(output) + '\n');
  console.log(`wrote ${outPath}`);
} finally {
  await server.close();
}

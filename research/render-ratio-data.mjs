import { spawn } from 'node:child_process';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { createHash } from 'node:crypto';
import { createServer } from 'vite';

const browser = process.argv[2];
if (!browser) throw new Error('Pass the Chrome or Chromium executable path');
const exact = process.argv.includes('--exact-frames');
const subsets = process.argv.includes('--subset-study');
const production = process.argv.includes('--production-study');
const outputSuffixIndex = process.argv.indexOf('--output-suffix');
const outputSuffix = outputSuffixIndex === -1 ? '' : process.argv[outputSuffixIndex + 1];
if (outputSuffixIndex !== -1 && !outputSuffix) throw new Error('Pass a value with --output-suffix');
if ((subsets || production) && !exact) throw new Error('Pass --exact-frames with the selected study');
if (subsets && production) throw new Error('Select one replay study per run');
const dir = resolve('research-data');
const captureIndex = process.argv.indexOf('--capture-set');
if (captureIndex !== -1 && (!exact || !process.argv[captureIndex + 1])) throw new Error('Pass a capture directory with --exact-frames');
const captureSet = captureIndex === -1 ? null : resolve(process.argv[captureIndex + 1]);
const input = await readFile(captureSet ? resolve(captureSet, 'input-manifest.json') : resolve(dir, 'ast-face-five-photo-ratio-baseline.json'));
const framesDir = captureSet ? resolve(captureSet, 'captures') : resolve(dir, 'ratio-original-frames');
const suffix = subsets ? 'subsets' : production ? 'production' : 'replay';
const namedSuffix = outputSuffix ? `-${outputSuffix}` : '';
const exactOutput = captureSet ? resolve(captureSet, `face-studio-${suffix}${namedSuffix}.json`)
  : resolve(dir, `ast-face-five-photo-ratio-${suffix}${namedSuffix}.json`);
const manifest = JSON.parse(input);
for (const [name, hash] of Object.entries(manifest.inputHashes ?? {})) {
  const bytes = await readFile(resolve(dir, name));
  if (createHash('sha256').update(bytes).digest('hex') !== hash) throw new Error(`Input changed: ${name}`);
}
let reference, frozenLandmarks;
if (!exact) {
  reference = await readFile(resolve(dir, 'ast-face/registered.f32'));
  const scale = 1 / (2 * Math.tan(manifest.settings.verticalFovDeg * Math.PI / 360) * manifest.settings.distanceCm);
  const caches = Object.fromEntries(await Promise.all(manifest.settings.viewTags.map(async tag => {
    const bytes = await readFile(resolve(dir, `detector_samples_${tag}.f32`));
    return [tag, new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4)];
  })));
  frozenLandmarks = Object.fromEntries(manifest.rows.map(({ subject, views }) => [subject, views.map(({ tag, index }) =>
    Array.from(caches[tag].subarray(index * 1404, (index + 1) * 1404), (value, i) => scale * value * (i % 3 === 0 ? 1 : -1)),
  )]));
}
let complete, fail;
const done = new Promise((resolveRun, rejectRun) => { complete = resolveRun; fail = rejectRun; });
const server = await createServer({
  server: { host: '127.0.0.1', port: 0, watch: { ignored: ['**/research-data/**'] } },
  plugins: [{ name: 'ratio-research-render', configureServer(vite) {
    vite.middlewares.use(async (req, res, next) => {
      try {
        if (req.url === '/__ratio_manifest') { res.end(input); return; }
        if (req.url === '/__ratio_reference') { res.end(reference); return; }
        if (req.url === '/__ratio_landmarks') { res.end(JSON.stringify(frozenLandmarks)); return; }
        if (req.url === '/__ratio_render') {
          res.setHeader('Content-Type', 'text/html');
          const task = production ? 'runProductionRatioStudy' : exact ? 'detectExactRatioFrames' : 'renderRatioTrainingData';
          const module = production ? 'productionRatioStudy' : 'ratioTrainingData';
          res.end(`<pre id="out"></pre><script type="module">import {${task}} from "/src/research/${module}.ts";${task}(${exact && !production ? subsets : ''}).catch(e=>fetch("/__ratio_error",{method:"POST",body:String(e.stack||e)}));</script>`);
          return;
        }
        const frame = /^\/__ratio_frames\/(\d+)\/([0-4])$/.exec(req.url ?? '');
        if (exact && frame && manifest.rows.some(row => row.subject === Number(frame[1]))) {
          res.setHeader('Content-Type', 'image/png');
          res.end(await readFile(resolve(framesDir, frame[1], `${frame[2]}.png`)));
          return;
        }
        if (req.method !== 'POST' || !req.url?.startsWith('/__ratio_')) return next();
        const chunks = [];
        for await (const chunk of req) chunks.push(chunk);
        const body = Buffer.concat(chunks);
        if (req.url === '/__ratio_error') { res.end(); fail(new Error(body.toString())); return; }
        if (exact && req.url === '/__ratio_exact') {
          const result = JSON.parse(body);
          result.manifestSha256 = createHash('sha256').update(input).digest('hex');
          await writeFile(exactOutput, JSON.stringify(result));
          res.end(); complete(); return;
        }
        if (req.url === '/__ratio_training') {
          const result = JSON.parse(body);
          result.manifestSha256 = createHash('sha256').update(input).digest('hex');
          await writeFile(resolve(dir, 'ratio-training-renders.json'), JSON.stringify(result));
          res.end(); complete(); return;
        }
        const match = /^\/__ratio_images\/(\d+)$/.exec(req.url);
        if (match && manifest.rows.some(row => row.subject === Number(match[1]))) {
          const images = JSON.parse(body);
          if (images.length !== 5) throw new Error('Expected five images');
          const folder = resolve(dir, 'ratio-original-frames', match[1]);
          await mkdir(folder, { recursive: true });
          await Promise.all(images.map((image, i) => writeFile(resolve(folder, `${i}.png`), Buffer.from(image, 'base64'))));
          if (Number(match[1]) % 10 === 0) console.log(`Rendered subject ${match[1]}`);
          res.end(); return;
        }
        next();
      } catch (error) { res.statusCode = 500; res.end(String(error)); fail(error); }
    });
  } }],
});
await server.listen();
const url = `http://127.0.0.1:${server.httpServer.address().port}/__ratio_render`;
const chrome = spawn(browser, ['--headless=new', '--enable-unsafe-swiftshader', '--disable-background-networking', '--no-first-run',
  `--user-data-dir=${resolve(dir, `ratio-chrome-${process.pid}`)}`, url], { stdio: 'ignore', windowsHide: true });
chrome.on('error', fail);
chrome.on('exit', code => fail(new Error(`Browser exited before completing the render job (${code})`)));
const timeout = setTimeout(() => fail(new Error('Render exceeded 30 minutes')), 30 * 60 * 1000);
try { await done; console.log(exact ? `Wrote ${exactOutput}` : 'Wrote ratio-training-renders.json and original frame sets'); }
finally { clearTimeout(timeout); chrome.kill(); await server.close(); }

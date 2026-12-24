import { spawn } from 'node:child_process';
import { readdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { createServer } from 'vite';

const browser = process.argv[2];
if (!browser) throw new Error('Pass the Chrome or Chromium executable path');
const dataDir = resolve(process.argv[3] ?? 'research-data/stirling-public/video-samples');
const suffix = process.argv[4] ?? 'public-clip';
const frames = (await readdir(dataDir))
  .map((name) => /^(\d+)\.png$/i.exec(name)?.[1])
  .filter((frame) => frame !== undefined)
  .map(Number)
  .sort((a, b) => a - b);
if (!frames.length) throw new Error(`No numbered PNG frames found in ${dataDir}`);
const destination = resolve('research-data/stirling-public', `live-video-selection-${suffix}.json`);
let complete, fail;
const finished = new Promise((resolveRun, rejectRun) => { complete = resolveRun; fail = rejectRun; });
const server = await createServer({
  server: { host: '127.0.0.1', port: 0, watch: { ignored: ['**/research-data/**'] } },
  plugins: [{ name: 'live-video-selection-study', configureServer(vite) {
    vite.middlewares.use(async (req, res, next) => {
      try {
        if (req.url === '/__live_manifest') {
          res.end(JSON.stringify({ frames }));
          return;
        }
        const frameMatch = /^\/__live_frame\/(\d+)$/.exec(req.url ?? '');
        if (frameMatch) {
          const frame = Number(frameMatch[1]);
          if (!frames.includes(frame)) { res.statusCode = 404; res.end('unknown frame'); return; }
          res.setHeader('Content-Type', 'image/png');
          res.end(await readFile(resolve(dataDir, `${String(frame).padStart(3, '0')}.png`)));
          return;
        }
        if (req.url === '/__live_result' && req.method === 'POST') {
          const chunks = [];
          for await (const chunk of req) chunks.push(chunk);
          await writeFile(destination, Buffer.concat(chunks));
          res.end('ok');
          complete();
          return;
        }
        if (req.url === '/__live_render') {
          res.setHeader('Content-Type', 'text/html');
          res.end('<pre id="out"></pre><script type="module">import {runLiveVideoSelectionStudy} from "/src/research/liveVideoSelectionStudy.ts";runLiveVideoSelectionStudy().catch(e=>fetch("/__live_error",{method:"POST",body:String(e.stack||e)}));</script>');
          return;
        }
        if (req.url === '/__live_error' && req.method === 'POST') {
          const chunks = [];
          for await (const chunk of req) chunks.push(chunk);
          res.end();
          fail(new Error(Buffer.concat(chunks).toString()));
          return;
        }
        next();
      } catch (error) { res.statusCode = 500; res.end(String(error)); fail(error); }
    });
  } }],
});

await server.listen();
const url = `http://127.0.0.1:${server.httpServer.address().port}/__live_render`;
const chrome = spawn(browser, ['--headless=new', '--enable-unsafe-swiftshader', '--disable-background-networking',
  '--no-first-run', `--user-data-dir=${resolve('research-data', `live-router-chrome-${process.pid}`)}`, url],
{ stdio: 'ignore', windowsHide: true });
chrome.on('error', fail);
chrome.on('exit', (code) => { if (code !== 0) fail(new Error(`Browser exited with ${code}`)); });
const timeout = setTimeout(() => fail(new Error('Live-video replay exceeded 10 minutes')), 10 * 60 * 1000);
try {
  await finished;
  console.log(`Wrote ${destination}`);
} finally {
  clearTimeout(timeout);
  chrome.kill();
  await server.close();
}

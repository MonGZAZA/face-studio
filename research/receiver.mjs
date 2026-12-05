// RESEARCH ONLY: tiny local receiver so the dev-browser page can hand its measurements to the repo folder.
// Usage: node research/receiver.mjs   (listens on 127.0.0.1:5199, writes research-data/detector_samples.f32 + .json)
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';

const dir = path.resolve('research-data');
fs.mkdirSync(dir, { recursive: true });
http.createServer((req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Headers', '*');
  if (req.method === 'OPTIONS') { res.end(); return; }
  const chunks = [];
  req.on('data', (c) => chunks.push(c));
  req.on('end', () => {
    const name = (req.url || '/x').replace(/[^a-z0-9_.]/gi, '') || 'x.bin';
    fs.writeFileSync(path.join(dir, name), Buffer.concat(chunks));
    console.log('saved', name, Buffer.concat(chunks).length);
    res.end('ok');
  });
}).listen(5199, '127.0.0.1', () => console.log('receiver on 5199'));

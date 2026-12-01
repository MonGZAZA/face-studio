/**
 * `npm run dev:phone`: the dev server on your LAN over HTTPS (phones only allow the camera on HTTPS).
 *
 * Vite serves HTTPS over HTTP/2, and iOS Safari drops HTTP/2 connections to a self-signed dev server
 * ("The network connection was lost"). So Vite runs plain HTTP on 127.0.0.1:5174, and this script puts
 * an HTTPS/1.1 proxy on 0.0.0.0:5173 in front of it (HMR websocket included), using the self-signed
 * certificate from @vitejs/plugin-basic-ssl.
 */
import https from 'node:https';
import http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { createServer } from 'vite';
import { getCertificate } from '@vitejs/plugin-basic-ssl';
import fs from 'node:fs';

const PUBLIC_PORT = 5173, VITE_PORT = 5174;

const vite = await createServer({
  server: { host: '127.0.0.1', port: VITE_PORT, strictPort: true, hmr: { protocol: 'wss', clientPort: PUBLIC_PORT } },
  // Same dev-model routes directly on the Vite port (desktop browser), ahead of Vite's SPA fallback.
  plugins: [{ name: 'dev-model', configureServer(s) { s.middlewares.use((req, res, next) => { if (!devModelRoute(req, res)) next(); }); } }],
});
await vite.listen();

const cert = await getCertificate(path.resolve('node_modules/.vite/basic-ssl'));
// DEV ONLY: the phone uploads its reconstructed model here so problems can be reproduced on this PC
// (src/devCapture.ts). Stored locally under .dev-captures/ (git-ignored); never sent anywhere else.
const CAPTURES = path.resolve('.dev-captures');
const MAX_BODY = 50 * 1024 * 1024;
const isLoopback = (a) => a === '::1' || a === '127.0.0.1' || a === '::ffff:127.0.0.1';
function devModelRoute(req, res) {
  if (req.method === 'POST' && req.url === '/__dev/log') {
    let body = '';
    req.on('data', (c) => { if (body.length < 4096) body += c; });
    req.on('end', () => { console.log(`  [scan] ${body.slice(0, 300)}`); res.writeHead(204); res.end(); });
    return true;
  }
  if (req.method === 'POST' && (req.url === '/__dev/model' || req.url === '/__dev/scan')) {
    const prefix = req.url === '/__dev/scan' ? 'scan' : 'model';
    const chunks = []; let size = 0, tooBig = false;
    req.on('data', (c) => { size += c.length; if (size > MAX_BODY) { tooBig = true; req.destroy(); } else chunks.push(c); });
    req.on('end', () => {
      if (tooBig) return;
      fs.mkdirSync(CAPTURES, { recursive: true });
      const file = path.join(CAPTURES, `${prefix}-${Date.now()}.json`);
      fs.writeFileSync(file, Buffer.concat(chunks));
      console.log(`  [dev] model from ${req.socket.remoteAddress} saved: ${file}`);
      res.writeHead(204); res.end();
    });
    return true;
  }
  const m = req.method === 'GET' && req.url?.match(/^\/__dev\/model\/([\w-]+)$/);
  if (m) {
    // The face model (with the photo) is only ever read back on THIS computer, never by another device on the network.
    if (!isLoopback(req.socket.remoteAddress)) { res.writeHead(403); res.end(); return true; }
    const files = fs.existsSync(CAPTURES) ? fs.readdirSync(CAPTURES).filter((f) => f.startsWith('model-') && f.endsWith('.json')).sort() : [];
    const name = m[1] === 'latest' ? files[files.length - 1] : files.find((f) => f.startsWith(m[1]));
    if (!name) { res.writeHead(404); res.end(); return true; }
    res.writeHead(200, { 'content-type': 'application/json' });
    fs.createReadStream(path.join(CAPTURES, name)).pipe(res);
    return true;
  }
  return false;
}

const proxy = https.createServer({ cert, key: cert, ALPNProtocols: ['http/1.1'] }, (req, res) => {
  if (devModelRoute(req, res)) return;
  const up = http.request({ host: '127.0.0.1', port: VITE_PORT, method: req.method, path: req.url, headers: req.headers }, (r) => {
    if (!req.socket.remoteAddress?.endsWith('127.0.0.1')) console.log(`${new Date().toLocaleTimeString()} ${req.socket.remoteAddress} ${req.method} ${req.url} -> ${r.statusCode}`);
    res.writeHead(r.statusCode ?? 502, r.headers);
    r.pipe(res);
  });
  up.on('error', (e) => { console.log(`upstream error ${req.url}: ${e.message}`); if (!res.headersSent) res.writeHead(502); res.end(); });
  req.pipe(up);
});
proxy.on('upgrade', (req, socket, head) => {
  const up = net.connect(VITE_PORT, '127.0.0.1', () => {
    up.write(`${req.method} ${req.url} HTTP/1.1\r\n${Object.entries(req.headers).map(([k, v]) => `${k}: ${v}`).join('\r\n')}\r\n\r\n`);
    if (head.length) up.write(head);
    socket.pipe(up).pipe(socket);
  });
  up.on('error', () => socket.destroy());
  socket.on('error', () => up.destroy());
});
proxy.on('tlsClientError', (err, sock) => console.log(`TLS error from ${sock.remoteAddress}: ${err.message}`));
proxy.listen(PUBLIC_PORT, '0.0.0.0', () => {
  const ips = Object.values(os.networkInterfaces()).flat().filter((i) => i && i.family === 'IPv4' && !i.internal).map((i) => i.address);
  console.log('\n  Face Studio for phones (HTTPS, accept the certificate warning once):');
  for (const ip of ips) console.log(`  ->  https://${ip}:${PUBLIC_PORT}/`);
  console.log(`  ->  https://localhost:${PUBLIC_PORT}/\n`);
});

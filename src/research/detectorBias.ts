/**
 * RESEARCH ONLY (dev server page research-detector.html). Measures how MediaPipe FaceLandmarker's depth relates to the true
 * depth of REAL face shapes: each registered AST-Face scan is drawn as a shaded skin-coloured mesh (synthetic appearance,
 * real shape), the real detector runs on the picture, and nose / lip / chin depth ratios from the detector are compared with
 * the truth. A slope below 1 of detector against truth means regression toward the average face.
 */
import * as THREE from 'three';
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import { CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { LM } from '../core/landmarks';

const out = document.getElementById('out')!;
const log = (s: string): void => { out.textContent += `\n${s}`; };
const N3 = 468 * 3, W = 640, H = 640;

const alarZ = (p: ArrayLike<number>): number => (p[129 * 3 + 2] + p[358 * 3 + 2]) / 2;
const eyeW = (p: ArrayLike<number>): number => Math.hypot(p[33 * 3] - p[263 * 3], p[33 * 3 + 1] - p[263 * 3 + 1], p[33 * 3 + 2] - p[263 * 3 + 2]);
const d2 = (p: ArrayLike<number>, a: number, b: number): number => Math.hypot(p[a * 3] - p[b * 3], p[a * 3 + 1] - p[b * 3 + 1]);
const ratios = (p: ArrayLike<number>) => {
  const e = eyeW(p);
  return {
    nose: (p[4 * 3 + 2] - alarZ(p)) / e, chin: (p[152 * 3 + 2] - p[17 * 3 + 2]) / e, lip: (p[17 * 3 + 2] - p[2 * 3 + 2]) / e,
    noseW: d2(p, 129, 358) / e, mouthW: d2(p, 61, 291) / e, faceW: d2(p, 234, 454) / e, noseL: d2(p, 168, 2) / e, lowerThird: d2(p, 2, 152) / e, jawW: d2(p, 172, 397) / e,
  };
};
type RatioKey = keyof ReturnType<typeof ratios>;

function faceColours(): Float32Array {
  const c = new Float32Array(468 * 3);
  const skin = [0.85, 0.66, 0.54];
  for (let v = 0; v < 468; v++) c.set(skin, v * 3);
  const paint = (ids: readonly number[], col: number[]): void => { for (const i of ids) c.set(col, i * 3); };
  paint([...LM.eyeLeft, ...LM.eyeRight], [0.12, 0.08, 0.07]);
  paint([...LM.browLeft, ...LM.browRight], [0.25, 0.16, 0.12]);
  paint(LM.lipsOuter, [0.62, 0.28, 0.28]);
  return c;
}

async function main(): Promise<void> {
  const buf = await (await fetch('/_local/registered.f32')).arrayBuffer();
  const all = new Float32Array(buf);
  const count = all.length / N3;
  log(`${count} faces loaded`);
  const fileset = await FilesetResolver.forVisionTasks('/wasm');
  const fl = await FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: '/models/face_landmarker.task', delegate: 'CPU' }, runningMode: 'IMAGE', numFaces: 1,
  });
  const canvas = document.createElement('canvas'); canvas.width = W; canvas.height = H;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setSize(W, H, false);
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x8a8f95);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x887766, 1.1));
  const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(0.4, 0.6, 1); scene.add(key);
  const camera = new THREE.PerspectiveCamera(45, 1, 5, 200); camera.position.set(0, 0, 35); camera.lookAt(0, 0, 0);
  const colours = faceColours();
  const rows: { truth: ReturnType<typeof ratios>; det: ReturnType<typeof ratios> }[] = [];
  const N = Math.min(count, Number(new URLSearchParams(location.search).get('n') ?? 24));
  let failed = 0;
  for (let k = 0; k < N; k++) {
    const j = Math.round((k * (count - 1)) / Math.max(1, N - 1));
    const pos = all.slice(j * N3, (j + 1) * N3);
    // centre the face on the camera axis
    let cx = 0, cy = 0; for (let v = 0; v < 468; v++) { cx += pos[v * 3] / 468; cy += pos[v * 3 + 1] / 468; }
    for (let v = 0; v < 468; v++) { pos[v * 3] -= cx; pos[v * 3 + 1] -= cy; }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(colours, 3));
    g.setIndex(Array.from(CANONICAL_TRIANGLES));
    g.computeVertexNormals();
    const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8, metalness: 0, side: THREE.DoubleSide }));
    scene.add(mesh); renderer.render(scene, camera);
    const res = fl.detect(canvas);
    scene.remove(mesh); g.dispose();
    const lm = res.faceLandmarks[0];
    if (!lm) { failed++; continue; }
    // detector points in the same convention as the fusion: (x*W, -y*H, -z*W); depth in scene cm needs the pixel scale
    const pxPerCm = (H / 2) / (Math.tan((45 * Math.PI) / 360) * 35);
    const det = new Float64Array(468 * 3);
    for (let v = 0; v < 468; v++) { det[v * 3] = (lm[v].x * W) / pxPerCm; det[v * 3 + 1] = (-lm[v].y * H) / pxPerCm; det[v * 3 + 2] = (-lm[v].z * W) / pxPerCm; }
    rows.push({ truth: ratios(pos), det: ratios(det) });
  }
  const fit = (k: RatioKey): string => {
    const x = rows.map((r) => r.truth[k]), y = rows.map((r) => r.det[k]);
    const mx = x.reduce((a, b) => a + b, 0) / x.length, my = y.reduce((a, b) => a + b, 0) / y.length;
    let sxy = 0, sxx = 0, syy = 0; for (let i = 0; i < x.length; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) ** 2; syy += (y[i] - my) ** 2; }
    const sdx = Math.sqrt(sxx / x.length), sdy = Math.sqrt(syy / x.length);
    return `${k}: truth ${mx.toFixed(3)} +- ${sdx.toFixed(3)}, detector ${my.toFixed(3)} +- ${sdy.toFixed(3)}, slope ${(sxy / sxx).toFixed(2)}, corr ${(sxy / Math.sqrt(sxx * syy)).toFixed(2)}`;
  };
  const text = `faces detected ${rows.length}/${N} (failed ${failed})\n${(['nose', 'chin', 'lip', 'noseW', 'mouthW', 'faceW', 'noseL', 'lowerThird', 'jawW'] as RatioKey[]).map(fit).join('\n')}`;
  log(text);
  (window as unknown as { __result: unknown }).__result = { text, rows };
}
/** Export mode (?export=1&variants=V): detector landmarks for every face under V random poses, lights and skin tones. */
async function exportRun(): Promise<void> {
  const q = new URLSearchParams(location.search);
  const V = Number(q.get('variants') ?? 4), first = Number(q.get('from') ?? 0), last = Number(q.get('to') ?? 98);
  const buf = await (await fetch('/_local/registered.f32')).arrayBuffer();
  const all = new Float32Array(buf);
  const count = all.length / N3;
  const fileset = await FilesetResolver.forVisionTasks('/wasm');
  const fl = await FaceLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: '/models/face_landmarker.task', delegate: 'CPU' }, runningMode: 'IMAGE', numFaces: 1 });
  const canvas = document.createElement('canvas'); canvas.width = W; canvas.height = H;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setSize(W, H, false);
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x8a8f95);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x887766, 1.0));
  const key = new THREE.DirectionalLight(0xffffff, 1.6); scene.add(key);
  // shift=1: a different camera (distance 48 cm, 38 degree field of view), a glossier material and mottled skin, to test whether a
  // correction trained on the first picture style survives a change of appearance.
  const shift = q.get('shift') === '1';
  const yawCentre = Number(q.get('yawc') ?? 0);
  const camDist = shift ? 48 : 35, fovDeg = shift ? 38 : 45;
  const camera = new THREE.PerspectiveCamera(fovDeg, 1, 5, 200); camera.position.set(0, 0, camDist); camera.lookAt(0, 0, 0);
  const pxPerCm = (H / 2) / (Math.tan((fovDeg * Math.PI) / 360) * camDist);
  let seed = shift ? 987654321 : 1234567;
  const rnd = (): number => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  const tones = [[0.85, 0.66, 0.54], [0.72, 0.52, 0.40], [0.58, 0.40, 0.30], [0.93, 0.78, 0.68]];
  const out: number[] = []; const meta: { face: number; yaw: number; pitch: number; tone: number }[] = [];
  let failed = 0;
  for (let j = first; j < Math.min(count, last); j++) {
    for (let v = 0; v < V; v++) {
      const yaw = yawCentre + (rnd() - 0.5) * (yawCentre ? 8 : 24), pitch = (rnd() - 0.5) * 12, tone = Math.floor(rnd() * tones.length);
      const a = (yaw * Math.PI) / 180, b = (pitch * Math.PI) / 180;
      const pos = all.slice(j * N3, (j + 1) * N3);
      let cx = 0, cy = 0; for (let k = 0; k < 468; k++) { cx += pos[k * 3] / 468; cy += pos[k * 3 + 1] / 468; }
      const rot = new Float32Array(N3);
      for (let k = 0; k < 468; k++) {
        const x = pos[k * 3] - cx, y = pos[k * 3 + 1] - cy, z = pos[k * 3 + 2];
        const x1 = Math.cos(a) * x + Math.sin(a) * z, z1 = -Math.sin(a) * x + Math.cos(a) * z;
        rot[k * 3] = x1; rot[k * 3 + 1] = Math.cos(b) * y - Math.sin(b) * z1; rot[k * 3 + 2] = Math.sin(b) * y + Math.cos(b) * z1;
      }
      const col = new Float32Array(468 * 3);
      for (let k = 0; k < 468; k++) col.set(tones[tone], k * 3);
      const paint = (ids: readonly number[], c: number[]): void => { for (const i of ids) col.set(c.map((x, m) => x * (tones[tone][m] / tones[0][m])), i * 3); };
      paint([...LM.eyeLeft, ...LM.eyeRight], [0.12, 0.08, 0.07]); paint([...LM.browLeft, ...LM.browRight], [0.25, 0.16, 0.12]); paint(LM.lipsOuter, [0.62, 0.28, 0.28]);
      key.position.set((rnd() - 0.5) * 1.6, 0.2 + rnd() * 0.8, 0.6 + rnd());
      if (shift) for (let k = 0; k < 468; k++) { const m = 1 + (rnd() - 0.5) * 0.14; col[k * 3] *= m; col[k * 3 + 1] *= m * (1 + (rnd() - 0.5) * 0.05); col[k * 3 + 2] *= m; }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(rot, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.setIndex(Array.from(CANONICAL_TRIANGLES)); g.computeVertexNormals();
      const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: shift ? 0.35 : 0.8, metalness: 0, side: THREE.DoubleSide }));
      scene.add(mesh); renderer.render(scene, camera);
      const res = fl.detect(canvas);
      scene.remove(mesh); g.dispose();
      const lm = res.faceLandmarks[0];
      if (!lm) { failed++; continue; }
      for (let k = 0; k < 468; k++) out.push((lm[k].x * W) / pxPerCm, (-lm[k].y * H) / pxPerCm, (-lm[k].z * W) / pxPerCm);
      meta.push({ face: j, yaw, pitch, tone });
    }
    if (j % 10 === 0) log(`face ${j} done, samples ${meta.length}, failed ${failed}`);
  }
  const tag = `${shift ? 'shift_' : ''}${yawCentre ? `yaw${yawCentre < 0 ? `m${-yawCentre}` : yawCentre}_` : ''}${first}_${Math.min(count, last)}`;
  await fetch(`http://127.0.0.1:5199/detector_samples_${tag}.f32`, { method: 'POST', body: new Float32Array(out).buffer });
  await fetch(`http://127.0.0.1:5199/detector_meta_${tag}.json`, { method: 'POST', body: JSON.stringify(meta) });
  log(`EXPORT DONE ${meta.length} samples, ${failed} failed`);
}

/** Photo mode (?photos=1): the same ratios from the detector on the two public demo photographs (no truth, just the detector's own numbers). */
async function photoRun(): Promise<void> {
  const fileset = await FilesetResolver.forVisionTasks('/wasm');
  const fl = await FaceLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: '/models/face_landmarker.task', delegate: 'CPU' }, runningMode: 'IMAGE', numFaces: 1 });
  for (const name of ['demo-face-1.jpg', 'demo-face-2.jpg']) {
    const img = new Image(); img.src = `/demo/${name}`; await img.decode();
    const res = fl.detect(img);
    const lm = res.faceLandmarks[0];
    if (!lm) { log(`${name}: no face`); continue; }
    const pts = new Float64Array(468 * 3);
    for (let v = 0; v < 468; v++) { pts[v * 3] = lm[v].x * img.naturalWidth; pts[v * 3 + 1] = -lm[v].y * img.naturalHeight; pts[v * 3 + 2] = -lm[v].z * img.naturalWidth; }
    const r = ratios(pts);
    log(`${name} ${img.naturalWidth}x${img.naturalHeight}: ${(Object.keys(r) as RatioKey[]).map((k) => `${k} ${r[k].toFixed(3)}`).join(', ')}`);
  }
}

if (new URLSearchParams(location.search).get('photos')) photoRun().catch((e) => log(`ERROR ${e?.message ?? e}`));
else if (new URLSearchParams(location.search).get('export')) exportRun().catch((e) => log(`ERROR ${e?.message ?? e}`));
else main().catch((e) => log(`ERROR ${e?.message ?? e}`));

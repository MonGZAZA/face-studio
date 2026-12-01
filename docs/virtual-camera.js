/**
 * Virtual cameras for testing the scan and the live mirror without any device (dev server only: served at
 * /docs/virtual-camera.js, never part of the production build).
 *
 * A camera is a resolution, a vertical field of view, a distance and some sensor trouble (noise, blur). It renders
 * the person's scanned 3D face (model in cm, so the geometry is physically right) at exactly that resolution through a
 * pinhole camera, adds noise / blur, and exposes a MediaStream that can replace getUserMedia. A "person" drives the
 * head pose following the scan's own prompts.
 *
 *   const { createVirtualCamera, CAMERA_PRESETS, startPerson } = await import('/docs/virtual-camera.js');
 *   const cam = await createVirtualCamera(CAMERA_PRESETS['laptop-720p'], model);
 *   navigator.mediaDevices.getUserMedia = async () => cam.stream;
 *
 * Typical numbers: phone selfie ~63 deg vertical FOV at 30-40 cm; tablet front camera ~55 deg at 40-50 cm; laptop
 * webcam 720p ~42 deg at 50-60 cm (horizontal ~70); cheap 480p webcam ~45 deg, noisier and softer; external 1080p
 * webcam ~40 deg at 60-70 cm. Sensor noise is per-frame luminance noise in 8-bit levels; blur is in px.
 * Keep `noise` above 0 for a still scene: a canvas stream only emits a frame when its pixels change, so a perfectly static,
 * noise-free picture stops the tracker (and the mirror) from seeing new frames. To compare the mirror with ground truth, render the
 * EDITED model through a second camera sharing the pose and diff the two (see Round 6 in RESEARCH_NOTES.md).
 */
export const CAMERA_PRESETS = {
  'phone-front': { w: 720, h: 1280, vfov: 63, dist: 35, noise: 2, blur: 0 },
  'tablet-portrait': { w: 1080, h: 1440, vfov: 55, dist: 42, noise: 2.5, blur: 0.3 },
  'tablet-landscape': { w: 1440, h: 1080, vfov: 55, dist: 42, noise: 2.5, blur: 0.3 },
  'laptop-720p': { w: 1280, h: 720, vfov: 42, dist: 55, noise: 4, blur: 0.5 },
  'laptop-480p': { w: 640, h: 480, vfov: 45, dist: 55, noise: 6, blur: 0.8 },
  'webcam-1080p': { w: 1920, h: 1080, vfov: 40, dist: 65, noise: 3, blur: 0.3 },
  'webcam-far': { w: 1280, h: 720, vfov: 42, dist: 80, noise: 4, blur: 0.5 },
};

let dprPinned = false;

/** @param {{w:number,h:number,vfov:number,dist:number,noise?:number,blur?:number}} preset @param {object} model a FaceModel */
export async function createVirtualCamera(preset, model, opts = {}) {
  if (!dprPinned) { Object.defineProperty(window, 'devicePixelRatio', { value: 1, configurable: true }); dprPinned = true; }
  const { FaceViewer } = await import('/src/studio/FaceViewer.ts');
  const host = document.createElement('div');
  Object.assign(host.style, { position: 'fixed', left: '-99999px', top: '0', width: preset.w + 'px', height: preset.h + 'px' });
  document.body.appendChild(host);
  const v = new FaceViewer(host, { reducedMotion: true });
  v.setModel(model); v.setHeadVisible(opts.head !== false); v.turntable = false;
  v.camera.fov = preset.vfov; v.fitDistance = preset.dist; v.camera.updateProjectionMatrix();
  const pose = { yaw: 0, pitch: 0, zoom: 1 };
  // The renderer's canvas is transparent: composite on a plain wall, like a real room, then add the sensor's trouble.
  const out = document.createElement('canvas'); out.width = preset.w; out.height = preset.h;
  const g = out.getContext('2d', { willReadFrequently: preset.noise > 0 });
  const tile = new Int8Array(1 << 16);
  const timer = setInterval(() => {
    v.yaw = v.tYaw = pose.yaw; v.pitch = v.tPitch = pose.pitch; v.zoom = v.tZoom = pose.zoom; v.renderFrame?.();
    g.fillStyle = opts.wall ?? '#5d636c'; g.fillRect(0, 0, preset.w, preset.h);
    if (opts.grid) { // straight lines on the wall (a door frame, tiles): any stretching of the background shows up as bending
      g.strokeStyle = 'rgba(255,255,255,0.35)'; g.lineWidth = 3; g.beginPath();
      for (let x = 0; x < preset.w; x += opts.grid) { g.moveTo(x, 0); g.lineTo(x, preset.h); }
      for (let y = 0; y < preset.h; y += opts.grid) { g.moveTo(0, y); g.lineTo(preset.w, y); }
      g.stroke();
    }
    g.filter = preset.blur ? `blur(${preset.blur}px)` : 'none';
    g.drawImage(v.canvas, 0, 0, preset.w, preset.h);
    g.filter = 'none';
    if (preset.noise > 0) {
      for (let i = 0; i < tile.length; i++) tile[i] = (Math.random() + Math.random() + Math.random() - 1.5) * 2 * preset.noise;
      const img = g.getImageData(0, 0, preset.w, preset.h), d = img.data, off = (Math.random() * tile.length) | 0;
      for (let i = 0, k = 0; i < d.length; i += 4, k++) { const n = tile[(k + off) & 0xffff]; d[i] += n; d[i + 1] += n; d[i + 2] += n; }
      g.putImageData(img, 0, 0);
    }
  }, 33);
  const stream = out.captureStream(30);
  return {
    preset, viewer: v, canvas: out, stream, pose,
    stop() { clearInterval(timer); stream.getTracks().forEach((t) => t.stop()); v.dispose?.(); host.remove(); },
  };
}

/**
 * A person following the scan's prompts (frontal hold, left, right, chin up / down, stepping back on "Move back"). `pose`
 * is the camera's pose object; yaw / pitch are TRUE viewer angles (the tracker reads a CG head a little smaller).
 */
export function startPerson(cam, { speedYaw = 11, speedPitch = 9, log = [] } = {}) {
  const S = { yaw: 0, pitch: 0, goalYaw: 0, goalPitch: 0, hold: 0, zoom: 1 };
  const T0 = performance.now(); let lastPrompt = '', last = performance.now();
  const promptNow = () => (document.querySelector('.scan-prompt__text')?.textContent || '').trim();
  const decide = (p) => {
    if (/too fast/i.test(p)) { S.hold = performance.now() + 1500; return; }
    if (/Move back/i.test(p)) { S.zoom = Math.max(0.3, S.zoom - 0.012); return; }
    if (/closer|Move in/i.test(p)) { S.zoom = Math.min(2.2, S.zoom + 0.012); return; }
    if (/Fit your face|Center your face|We can.t see|Only one face|Preparing face tracking/i.test(p)) return;
    if (/Look straight|Face the camera|Keep your head upright|Keep your chin level/i.test(p)) { S.goalYaw = 0; S.goalPitch = 0; return; }
    if (/Tilt your chin up|Not quite so far down/i.test(p)) { S.goalYaw = 0; S.goalPitch = -19; return; }
    if (/chin down|Not quite so far up/i.test(p)) { S.goalYaw = 0; S.goalPitch = 19; return; }
    if (/left/i.test(p)) { S.goalYaw = -66; S.goalPitch = 0; return; }
    if (/right/i.test(p)) { S.goalYaw = 66; S.goalPitch = 0; }
  };
  const timer = setInterval(() => {
    const now = performance.now(), dt = Math.min(0.1, (now - last) / 1000); last = now;
    const p = promptNow();
    if (p !== lastPrompt) { lastPrompt = p; log.push(`${((now - T0) / 1000).toFixed(1)}s ${p}`); }
    if (p) decide(p);
    if (now >= S.hold) {
      const mv = (c, g, sp) => c + Math.max(-sp * dt, Math.min(sp * dt, g - c));
      S.yaw = mv(S.yaw, S.goalYaw, speedYaw); S.pitch = mv(S.pitch, S.goalPitch, speedPitch);
    }
    cam.pose.yaw = S.yaw; cam.pose.pitch = S.pitch; cam.pose.zoom = S.zoom;
  }, 33);
  return { state: S, log, stop: () => clearInterval(timer) };
}

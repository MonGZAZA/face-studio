/**
 * Live-mirror picture oracle (dev only): the mirror's REAL pipeline (MediaPipe tracker, computeLiveWarp, the mirror's own WebGL shader)
 * run on a rendered head and scored against the TRUE edited render at the same pose (docs/RESEARCH_NOTES.md, notes 80 and 82).
 *
 * Use (dev server running): open http://localhost:5174/, tap "Try with a sample face" (the studio puts the model in window.__model),
 * then run this file in the console. It defines:
 *   await __mo.setup()                         - offscreen viewer, tracker in video mode, the mirror's GL renderer
 *   __mo.measure(yaw, presetId, opts)          - { yaw, err, none, bad, hf } where err = mean |output - truth| (grey levels) over the face,
 *                                                none = the same for the unedited frame, hf = high-frequency energy of the output / the input
 *                                                inside the edited region (1 = the warp keeps the camera's grain; < 1 softer, > 1 crunchier)
 *   opts: { warp: {...computeLiveWarp options}, noise: sensor noise sigma (grey levels), skin: {smooth, evenTone}, masks: true,
 *           landmarks: a previous result's .lm (score variants on identical tracking), shadeGain: scale of the shading ratio's deviation }
 *   __mo.shadingOpts(yaw, presetId) - the mirror's shading inputs (normals + the frame's brightness) for opts.warp.shading
 * Pitfalls: the renderer re-uploads the frame only when video.currentTime changes; the segmenter needs videoWidth; never give a DOM
 * element the id "dbg" (MediaPipe's wasm calls a global dbg).
 */
(() => {
  const W = 1280, H = 720;
  const mo = (window.__mo = {});
  const lumOf = (cv) => {
    const d = cv.getContext('2d').getImageData(0, 0, W, H).data;
    const L = new Float32Array(W * H);
    for (let i = 0; i < L.length; i++) L[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
    return L;
  };
  let ts = performance.now() + 1e7;
  mo.setup = async () => {
    if (!window.__model) throw new Error('open the studio with a sample face first (window.__model)');
    window.requestAnimationFrame = (cb) => setTimeout(() => cb(performance.now()), 16);
    const { FaceViewer } = await import('/src/studio/FaceViewer.ts');
    const host = document.createElement('div');
    Object.assign(host.style, { position: 'fixed', left: '-9999px', top: '0', width: '720px', height: '960px' });
    document.body.appendChild(host);
    const v = new FaceViewer(host, { reducedMotion: true });
    v.setModel(window.__model); v.turntable = false;
    mo.viewer = v; mo.model = window.__model;
    mo.det = await import('/src/scan/detector.ts'); await mo.det.preloadDetector(); mo.det.leaseVideo(); await mo.det.acquireVideo();
    mo.lw = await import('/src/live/liveWarp.ts'); mo.lm = await import('/src/live/LiveMirror.tsx');
    mo.edit = await import('/src/edit/index.ts'); mo.skin = await import('/src/live/liveSkin.ts');
    mo.met = await import('/src/live/liveMetrics.ts'); mo.occ = (await import('/src/live/occlusion.ts')).getOcclusion();
    await mo.occ.load();
    mo.engine = mo.edit.createEditEngine(mo.model);
    mo.glc = document.createElement('canvas'); mo.glc.width = W; mo.glc.height = H;
    mo.gl = mo.lm.makeLiveGlForInspection(mo.glc);
    v.mesh.geometry.computeBoundingBox();
    mo.center = v.mesh.geometry.boundingBox.getCenter(new (v.camera.position.constructor)());
    return 'ready';
  };
  mo.render = (deg) => {
    const v = mo.viewer, c = mo.center, a = (deg * Math.PI) / 180;
    v.scene.rotation.y = a;
    v.scene.position.set(c.x - (c.x * Math.cos(a) + c.z * Math.sin(a)), 0, c.z - (-c.x * Math.sin(a) + c.z * Math.cos(a)));
    v.scene.updateMatrixWorld(true);
    v.renderer.render(v.scene, v.camera);
    const s = v.canvas, out = document.createElement('canvas'); out.width = W; out.height = H;
    const o = out.getContext('2d'); o.fillStyle = '#3a3530'; o.fillRect(0, 0, W, H);
    const sc = ((1.25 * H) / s.height) * (mo.zoom ?? 1); // mo.zoom < 1 draws a smaller face (user far from the camera)
    o.drawImage(s, (W - s.width * sc) / 2, (H - s.height * sc) / 2 + 60, s.width * sc, s.height * sc);
    v.scene.rotation.y = 0; v.scene.position.set(0, 0, 0);
    out.videoWidth = W; out.videoHeight = H; out.currentTime = Math.random();
    return out;
  };
  /** Adds Gaussian sensor noise (sigma grey levels), deterministic per seed. */
  mo.noisy = (cv, sigma, seed = 1) => {
    if (!sigma) return cv;
    const out = document.createElement('canvas'); out.width = W; out.height = H;
    const ctx = out.getContext('2d'); ctx.drawImage(cv, 0, 0);
    const id = ctx.getImageData(0, 0, W, H), d = id.data;
    let s = seed >>> 0 || 1;
    const u = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s + 0.5) / 4294967296; };
    for (let i = 0; i < d.length; i += 4) {
      const n = Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u()) * sigma;
      d[i] += n; d[i + 1] += n; d[i + 2] += n;
    }
    ctx.putImageData(id, 0, 0);
    out.videoWidth = W; out.videoHeight = H; out.currentTime = Math.random();
    return out;
  };
  const hfEnergy = (L, mask) => {
    let e = 0, n = 0;
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
      const i = y * W + x; if (!mask[i]) continue;
      const h = L[i] - 0.25 * (L[i - 1] + L[i + 1] + L[i - W] + L[i + W]);
      e += h * h; n++;
    }
    return n ? e / n : 0;
  };
  /**
   * Source and truth frames through a camera model (both get the same degradation: the camera sees the edited face the same way).
   * cam: { blurDeg: head turn during the exposure (motion blur = mean of renders across it), shutterDeg: head turn during the rolling
   * shutter's read-out (row r shows the head at yaw + shutterDeg * (r / H - 0.5)), gain: exposure multiplier, tint: [r, g, b] multipliers,
   * jpeg: quality 0..1 (lossy encode / decode) }. Returns { S, T } for measure(..., { frames }).
   */
  mo.frames = async (yaw, preset, cam = {}) => {
    const v = mo.viewer, model = mo.model;
    const edited = mo.engine.apply(mo.edit.PRESETS.find((p) => p.id === preset).params).positions;
    const shot = (pos) => {
      v.updatePositions(pos);
      const n = cam.blurDeg || cam.shutterDeg ? 7 : 1;
      const yaws = Array.from({ length: n }, (_, k) => (n === 1 ? yaw : yaw + ((cam.blurDeg || cam.shutterDeg) * (k / (n - 1) - 0.5))));
      const shots = yaws.map((y) => mo.render(y));
      const out = document.createElement('canvas'); out.width = W; out.height = H;
      const o = out.getContext('2d');
      if (cam.shutterDeg) { for (let k = 0; k < n; k++) { const y0 = Math.round((k * H) / n), y1 = Math.round(((k + 1) * H) / n); o.drawImage(shots[k], 0, y0, W, y1 - y0, 0, y0, W, y1 - y0); } }
      else if (n > 1) { const acc = new Float32Array(W * H * 4); for (const s of shots) { const d = s.getContext('2d').getImageData(0, 0, W, H).data; for (let i = 0; i < acc.length; i++) acc[i] += d[i] / n; } const id = o.createImageData(W, H); for (let i = 0; i < acc.length; i++) id.data[i] = acc[i]; o.putImageData(id, 0, 0); }
      else o.drawImage(shots[0], 0, 0);
      if (cam.gain || cam.tint) {
        const id = o.getImageData(0, 0, W, H), d = id.data, g = cam.gain ?? 1, t = cam.tint ?? [1, 1, 1];
        for (let i = 0; i < d.length; i += 4) { d[i] *= g * t[0]; d[i + 1] *= g * t[1]; d[i + 2] *= g * t[2]; }
        o.putImageData(id, 0, 0);
      }
      return out;
    };
    const finish = async (cv) => {
      let out = cv;
      if (cam.jpeg) {
        const blob = await new Promise((r) => cv.toBlob(r, 'image/jpeg', cam.jpeg));
        const bmp = await createImageBitmap(blob);
        out = document.createElement('canvas'); out.width = W; out.height = H; out.getContext('2d').drawImage(bmp, 0, 0);
      }
      out.videoWidth = W; out.videoHeight = H; out.currentTime = Math.random();
      return out;
    };
    const T = await finish(shot(edited)), S = await finish(shot(model.positions));
    v.updatePositions(model.positions);
    return { S, T };
  };
  mo.shadingOpts = async (yaw, preset) => {
    const sh = await import('/src/live/shading.ts');
    const ed = mo.engine.apply(mo.edit.PRESETS.find((p) => p.id === preset).params).positions;
    const d = mo.render(yaw).getContext('2d').getImageData(0, 0, W, H).data;
    const sampleLum = (x, y) => { const i = (Math.round(Math.min(H - 1, Math.max(0, y))) * W + Math.round(Math.min(W - 1, Math.max(0, x)))) * 4; return (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) / 255; };
    return { nBase: sh.vertexNormals(mo.model.positions, mo.model.triangles, 468), nEdit: sh.vertexNormals(ed, mo.model.triangles, 468), sampleLum, prevLight: null };
  };
  mo.measure = (yaw, preset, opts = {}) => {
    const v = mo.viewer, model = mo.model;
    const edited = mo.engine.apply(mo.edit.PRESETS.find((p) => p.id === preset).params).positions;
    // opts.frames = { S, T }: pre-rendered (e.g. degraded by a camera model) source and truth frames, see mo.frames().
    let T, S;
    if (opts.frames) ({ S, T } = opts.frames);
    else { v.updatePositions(edited); T = mo.render(yaw); v.updatePositions(model.positions); S = mo.render(yaw); }
    const Sn = mo.noisy(S, opts.noise ?? 0, 11);
    // The tracker runs in video mode (it carries state between frames): 10 frames settle it after a jump to a new pose. Pass
    // opts.landmarks (a previous result's .lm) to score several variants on IDENTICAL tracking: run-to-run tracker differences are larger than
    // many effects worth measuring.
    let lm = opts.landmarks ?? null;
    if (!lm) { let r; for (let i = 0; i < 10; i++) r = mo.det.unpackResult(mo.det.detectVideoFrame(Sn, (ts += 40))); lm = r.landmarks; }
    if (!lm) return null;
    if (opts.masks) { mo.occ.mask = null; mo.occ.person = null; for (let i = 0; i < 16; i++) mo.occ.update(Sn, (ts += 40), 33, mo.met.faceBox(lm)); }
    const warp = mo.lw.computeLiveWarp(model.positions, edited, lm, W, H, model.triangles, { strength: 1, ...(opts.warp ?? {}) });
    if (opts.shadeGain !== undefined) for (let i = 0; i < warp.shade.length; i++) warp.shade[i] = 1 + (warp.shade[i] - 1) * opts.shadeGain;
    const draw = (frame) => {
      frame.currentTime = Math.random();
      mo.gl.draw(frame, W, H, warp, opts.masks ? mo.occ.mask : null, mo.skin.liveSkinAmounts(opts.skin ?? {}, 1), opts.masks ? mo.occ.person : null);
      const O = document.createElement('canvas'); O.width = W; O.height = H; O.getContext('2d').drawImage(mo.glc, 0, 0); return O;
    };
    const O = draw(S), On = opts.noise ? draw(Sn) : O;
    const lS = lumOf(S), lT = lumOf(T), lO = lumOf(O);
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (let j = 0; j < 468; j++) { const x = lm[j * 3] * W, y = lm[j * 3 + 1] * H; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const pad = (x1 - x0) * 0.15;
    let e = 0, n0 = 0, cnt = 0, bad = 0;
    const region = new Uint8Array(W * H);
    for (let y = Math.max(1, Math.floor(y0 - pad)); y < Math.min(H - 1, y1 + pad); y++) for (let x = Math.max(1, Math.floor(x0 - pad)); x < Math.min(W - 1, x1 + pad); x++) {
      const i = y * W + x, d = Math.abs(lO[i] - lT[i]);
      e += d; n0 += Math.abs(lS[i] - lT[i]); cnt++; if (d > 40) bad++;
      if (Math.abs(lO[i] - lS[i]) > 1.5) region[i] = 1; // where the mirror changed the picture
    }
    let hf = null;
    if (opts.noise) hf = hfEnergy(lumOf(On), region) / Math.max(1e-9, hfEnergy(lumOf(Sn), region));
    mo.last = { S, T, O, On, Sn, lm, warp, region };
    return { lm, yaw: +warp.pose.yawDeg.toFixed(1), err: +(e / cnt).toFixed(3), none: +(n0 / cnt).toFixed(3), bad: +((bad / cnt) * 100).toFixed(3), hf: hf === null ? null : +hf.toFixed(3) };
  };
  return 'mirror oracle loaded: await __mo.setup()';
})();

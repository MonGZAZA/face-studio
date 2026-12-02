/**
 * Live mirror: the front camera with the planned edits applied to the live face (a camera filter
 * made from the person's own plan). Tracking = the scan's MediaPipe face landmarker in VIDEO mode,
 * smoothed with a One Euro filter; the warp = computeLiveWarp (rigid-point pose fit, perspective,
 * shading from the 3D model); drawing = a tiny WebGL program (the frame as a full quad, then the warp
 * mesh sampling the same frame, multiplied by the shading ratio, with hands / hair / glasses left
 * unwarped via a segmentation mask). Nothing is recorded or uploaded.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { acquireVideo, detectVideoFrame, leaseVideo, subscribeDetectorProgress, unpackResult, type DetectorProgress } from '../scan/detector';
import { getLang, tr } from '../i18n';
import { computeLiveWarp } from './liveWarp';
import { FRAME_MS, HEALTH_TEXT, HealthSmoother, computeHealth, easeFactor, editFade, type HealthInput, type HealthLevel, type HealthReason } from './liveHealth';
import { JitterTracker, SpeedTracker, coveredFraction, edgeMargin, faceBox, mouthOfLive, mouthOfModel } from './liveMetrics';
import { LM } from '../core/landmarks';
import { devLog } from '../devLog';
import { LIVE_SIM, SimilaritySmoother, liveBetaPerPoint } from './oneEuro';
import { createDenoiser, denoiseWanted } from './lowLight';
import { safeLocalStorage } from '../runGuard';
import { liveSkinAmounts, skinRadiusPx } from './liveSkin';
import { cameraLostAction, frameStalled } from './cameraWatch';
import { holdLastWarp, resetOnReturn } from './dropout';
import { MASK_WAIT_MS, getOcclusion, holdOcclusion, makeMaskGuard } from './occlusion';
import { vertexNormals, type Light } from './shading';
import { fillGain, scanLumaPerVertex, stretchFill } from './liveHybrid';
import { IconClose } from '../ui/icons';
import './live.css';
import { loadCameraProfile, profileFor, setAssumedVfovDeg } from '../cameraModel';
import { safeStorage } from '../ui/hooks';

interface Props {
  base: Float32Array;
  edited: Float32Array;
  triangles: Uint16Array | Uint32Array;
  /** The studio's skin sliders (0..1): Smooth and Even tone are mirrored live. */
  skin?: { smooth?: number; evenTone?: number };
  /** The scan texture and its UVs: hybrid 3D fills surfaces the camera never saw from it. */
  scan?: { uvs: Float32Array; texture: { width: number; height: number; data: Uint8ClampedArray } };
  onClose: () => void;
  /** Looks the person can try without leaving the mirror (the studio applies the pick to the plan). */
  looks?: { id: string; label: string; active: boolean }[];
  onPickLook?: (id: string) => void;
}

/**
 * How strongly the mirror shows the plan. 'real' is the plan as planned (what surgery would give); the others scale the shape change so a
 * small plan is easy to see on a phone, and the mirror says so on screen. The choice is remembered.
 */
export const LIVE_INTENSITY = { real: 1, clear: 1.6, strong: 2.2 } as const;
export type LiveIntensity = keyof typeof LIVE_INTENSITY;
const INTENSITY_KEY = 'chom.liveIntensity';
export function loadIntensity(storage: { get(key: string): string | null }): LiveIntensity {
  const v = storage.get(INTENSITY_KEY);
  return v === 'real' || v === 'clear' || v === 'strong' ? v : 'clear';
}
/** base + k (edited - base): the shape change scaled by k (k = 1 returns `edited` itself). */
export function scaleEdit(base: Float32Array, edited: Float32Array, k: number): Float32Array {
  if (k === 1) return edited;
  const out = new Float32Array(edited.length);
  for (let i = 0; i < edited.length; i++) out[i] = base[i] + k * (edited[i] - base[i]);
  return out;
}
/** Largest vertex movement of the plan (model units, cm): ~0 means the plan has no shape change yet. */
export function planSize(base: Float32Array, edited: Float32Array): number {
  let m = 0;
  for (let i = 0; i + 2 < Math.min(base.length, edited.length); i += 3) m = Math.max(m, Math.hypot(edited[i] - base[i], edited[i + 1] - base[i + 1], edited[i + 2] - base[i + 2]));
  return m;
}

type Stage = 'starting' | 'loading' | 'live' | 'error';
type ErrorKind = 'denied' | 'unavailable' | 'insecure' | 'model';
/** The loading steps the person sees, in order. */
type LoadStep = 'camera' | 'tracker' | 'mask' | 'start';

const VS = `#version 300 es
in vec2 aDst; in vec2 aSrc; in float aShade; in float aFace; in float aShift; in float aSkin; in float aDepth; in vec2 aScanUv; in float aFill; in float aGain;
uniform vec2 uSize; out vec2 vUv; out vec2 vDstUv; out float vShade; out float vFace; out float vSharp; out float vSkin; out vec2 vScanUv; out float vFill; out float vGain;
void main() {
  vUv = aSrc / uSize; vDstUv = aDst / uSize; vShade = aShade; vFace = aFace; vSkin = aSkin; vScanUv = aScanUv; vFill = aFill; vGain = aGain;
  vSharp = smoothstep(0.3, 2.5, aShift) * aFace;
  vec2 p = aDst / uSize * 2.0 - 1.0; gl_Position = vec4(p.x, -p.y, aDepth, 1.0); // aDepth: edited-surface depth, so the GPU orders overlaps
}`;
// Warped colour x shading ratio; where the occlusion mask says a hand / hair / glasses covers the
// face, show the frame unwarped and unshaded instead (only inside the face: vFace).
const FS = `#version 300 es
precision highp float; // mediump is fp16 on phone GPUs: 1 px taps near the frame edge would quantise
in vec2 vUv; in vec2 vDstUv; in float vShade; in float vFace; in float vSharp; in float vSkin; in vec2 vScanUv; in float vFill; in float vGain;
uniform sampler2D uTex; uniform sampler2D uScan; uniform float uUseScan; uniform sampler2D uMask; uniform sampler2D uPerson; uniform float uUsePerson; uniform float uUseMask; uniform vec2 uTexel;
uniform float uSmooth; uniform float uTone; uniform float uRadius; uniform float uSharpen; uniform float uGrainKeep; out vec4 o;
float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
const vec2 DIRS[8] = vec2[8](vec2(1.0, 0.0), vec2(0.70710678, 0.70710678), vec2(0.0, 1.0), vec2(-0.70710678, 0.70710678),
                             vec2(-1.0, 0.0), vec2(-0.70710678, -0.70710678), vec2(0.0, -1.0), vec2(0.70710678, -0.70710678));
void main() {
  vec3 c = texture(uTex, vUv).rgb;
  // Grain-preserving resampling. A bilinear read between texels averages up to four camera pixels, which wipes out the sensor grain and
  // the finest skin texture: moved skin looked waxy next to untouched skin (measured: 32-47% of the camera's fine-detail energy left).
  // The loss depends only on where the read falls between texels: the variance of the blend is s = sum of the squared weights. Boosting the
  // fine detail by about 1/sqrt(s) puts it back; reads that land on texel centres (all of the untouched frame) have s = 1 and are left alone.
  vec2 fr = fract(vUv / uTexel - 0.5);
  vec2 q = (1.0 - fr) * (1.0 - fr) + fr * fr;
  // (The 4-tap unsharp mask restores less than its gain on fine grain, so the gain grows faster than y: g = y / (1 - 0.64 y), fitted to the
  // exact gain that restores white grain at offsets from 0.1 to 0.5 texel.)
  float y = inversesqrt(max(q.x * q.y, 0.25)) - 1.0;
  float g = uSharpen * y / (1.0 - 0.64 * y);
  if (g > 0.01) { // textureLod: no derivatives needed
    vec3 blur = 0.25 * (textureLod(uTex, vUv + vec2(uTexel.x, 0.0), 0.0).rgb + textureLod(uTex, vUv - vec2(uTexel.x, 0.0), 0.0).rgb
                      + textureLod(uTex, vUv + vec2(0.0, uTexel.y), 0.0).rgb + textureLod(uTex, vUv - vec2(0.0, uTexel.y), 0.0).rgb);
    c += (c - blur) * g;
  }
  c = clamp(c, 0.0, 1.0);
  // Hybrid 3D: where the warp stretches the camera pixels far beyond what they cover (a surface the camera never saw) the
  // scan texture takes over, matched to the live brightness (vGain).
  if (uUseScan > 0.0 && vFill > 0.0) c = mix(c, clamp(textureLod(uScan, vScanUv, 0.0).rgb * vGain, 0.0, 1.0), vFill);
  // Live skin retouch (Smooth / Even tone sliders), on skin only: eyes, brows and lips have vSkin = 0.
  float amt = max(uSmooth, uTone) * vSkin;
  if (amt > 0.002) {
    vec2 r1 = uRadius * uTexel, r2 = 2.0 * r1, r4 = 4.0 * r1;
    vec3 acc = c; float wsum = 1.0; vec3 wide = vec3(0.0);
    for (int i = 0; i < 8; i++) {
      vec2 d = DIRS[i];
      vec3 s1 = texture(uTex, vUv + d * r1).rgb, s2 = texture(uTex, vUv + d * r2).rgb;
      // Edge-preserving: neighbours that differ a lot in colour (lashes, brows, creases) count little.
      float w1 = exp(-dot(s1 - c, s1 - c) / 0.012), w2 = 0.7 * exp(-dot(s2 - c, s2 - c) / 0.012);
      acc += s1 * w1 + s2 * w2; wsum += w1 + w2;
      wide += texture(uTex, vUv + d * r4).rgb;
    }
    vec3 smoothed = acc / wsum;
    // Frequency separation (how retouchers keep skin real): the smoothing evens out blotches and uneven texture at the filter's scale, then the
    // finest layer (pores, the camera's grain: the pixel minus its 1-texel neighbours) is laid back on top, so smoothed skin does not turn
    // into plastic (note 82).
    vec3 near4 = 0.25 * (textureLod(uTex, vUv + vec2(uTexel.x, 0.0), 0.0).rgb + textureLod(uTex, vUv - vec2(uTexel.x, 0.0), 0.0).rgb
                       + textureLod(uTex, vUv + vec2(0.0, uTexel.y), 0.0).rgb + textureLod(uTex, vUv - vec2(0.0, uTexel.y), 0.0).rgb);
    vec3 fine = c - near4;
    c = mix(c, smoothed, uSmooth * vSkin) + fine * (uSmooth * vSkin * uGrainKeep);
    // Even tone: pull the colour (not the brightness) toward the wider surroundings.
    vec3 mean = wide / 8.0;
    vec3 mn = mean / max(lum(mean), 0.02);
    c = mix(c, lum(c) * mn, uTone * vSkin * 0.8);
    c = clamp(c, 0.0, 1.0);
  }
  vec3 warped = c * vShade;
  // Background pixels (vFace = 0) never show the occlusion mix: skip its two reads.
  if (uUseMask > 0.0 && vFace > 0.0) {
    float occ = uUseMask * vFace * smoothstep(0.35, 0.75, textureLod(uMask, vDstUv, 0.0).r);
    warped = mix(warped, textureLod(uTex, vDstUv, 0.0).rgb, occ);
  }
  // Background keeps still: where the warp maps background onto background (not the person, not the sliver the person
  // vacated) show the untouched frame, so a door frame or the wall does not bend with the jaw. Needs the person mask.
  if (uUsePerson > 0.0 && vFace < 0.5) {
    float pSrc = textureLod(uPerson, vUv, 0.0).r, pDst = textureLod(uPerson, vDstUv, 0.0).r;
    warped = mix(warped, textureLod(uTex, vDstUv, 0.0).rgb, (1.0 - pSrc) * (1.0 - pDst));
  }
  o = vec4(warped, 1.0);
}`;

/** Shader constants, mutable only for the dev inspection harness (docs/mirror-oracle.js). */
// sharpen: strength of the grain-preserving resampling. 1 (the fitted curve as is) keeps 0.99-1.06 of the camera's fine-detail energy in
// moved skin at sensor noise 2-8 grey levels and 0-30 deg turns, against 0.32-0.47 with no correction and 0.49-0.78 with the earlier fixed
// unsharp mask; the picture error against the true render is unchanged (note 82).
// grainKeep: how much of the finest layer the Smooth slider lays back (frequency separation). 0.4 keeps 0.97-1.06 of the camera's
// fine-detail energy at Smooth 0.25-1 (0.60-0.79 without it; 1.0 overshot to 1.3-1.75).
export const LIVE_TUNING = { sharpen: 1, grainKeep: 0.4 };

const SKIN_LUMA_POINTS = [LM.cheekLeft, LM.cheekRight, LM.forehead, LM.noseBridge];

interface DrawWarp {
  vertexCount: number; srcX: Float64Array; srcY: Float64Array; dstX: Float64Array; dstY: Float64Array;
  bandTris: Uint32Array; faceTris: Uint32Array; shade: Float32Array; faceWeight: Float32Array; shift: Float32Array;
  skin: Float32Array; faceWidthPx: number;
  depth: Float32Array; fill?: Float32Array; gain?: Float32Array;
}
interface Mask { data: Uint8Array; width: number; height: number }

/** Hybrid 3D (depth-tested draw + scan fill): off by default, `?hybrid=1` turns it on for comparing with the plain 2D warp. */
// Off by default: on a real webcam face it showed the edited layer along the lower face; ?hybrid=1 turns it on to compare.
const HYBRID_ON = typeof location !== 'undefined' && /[?&]hybrid=1/.test(location.search);

function makeGl(canvas: HTMLCanvasElement) {
  const gl = canvas.getContext('webgl2', { premultipliedAlpha: false, preserveDrawingBuffer: import.meta.env.DEV });
  if (!gl) return null;
  const sh = (type: number, src: string) => {
    const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? 'shader');
    return s;
  };
  const prog = gl.createProgram()!;
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) ?? 'link');
  const mkTex = () => {
    const t = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  };
  const tex = mkTex(), maskTex = mkTex(), personTex = mkTex(), scanTex = mkTex();
  const bufs = { dst: gl.createBuffer()!, src: gl.createBuffer()!, shade: gl.createBuffer()!, face: gl.createBuffer()!, shift: gl.createBuffer()!, skin: gl.createBuffer()!, depth: gl.createBuffer()!, scanUv: gl.createBuffer()!, fill: gl.createBuffer()!, gain: gl.createBuffer()! };
  const idxBuf = gl.createBuffer()!;
  const vao = gl.createVertexArray()!;
  gl.bindVertexArray(vao);
  const attr = (b: WebGLBuffer, name: string, size: number) => {
    const l = gl.getAttribLocation(prog, name);
    if (l < 0) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, gl.FLOAT, false, 0, 0);
  };
  attr(bufs.dst, 'aDst', 2); attr(bufs.src, 'aSrc', 2); attr(bufs.shade, 'aShade', 1); attr(bufs.face, 'aFace', 1); attr(bufs.shift, 'aShift', 1); attr(bufs.skin, 'aSkin', 1);
  attr(bufs.depth, 'aDepth', 1); attr(bufs.scanUv, 'aScanUv', 2); attr(bufs.fill, 'aFill', 1); attr(bufs.gain, 'aGain', 1);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
  const uSize = gl.getUniformLocation(prog, 'uSize'), uTex = gl.getUniformLocation(prog, 'uTex');
  const uMask = gl.getUniformLocation(prog, 'uMask'), uUseMask = gl.getUniformLocation(prog, 'uUseMask'), uTexel = gl.getUniformLocation(prog, 'uTexel');
  const uScan = gl.getUniformLocation(prog, 'uScan'), uUseScan = gl.getUniformLocation(prog, 'uUseScan');
  const uPerson = gl.getUniformLocation(prog, 'uPerson'), uUsePerson = gl.getUniformLocation(prog, 'uUsePerson');
  const uSharpen = gl.getUniformLocation(prog, 'uSharpen'), uGrainKeep = gl.getUniformLocation(prog, 'uGrainKeep');
  const uSmooth = gl.getUniformLocation(prog, 'uSmooth'), uTone = gl.getUniformLocation(prog, 'uTone'), uRadius = gl.getUniformLocation(prog, 'uRadius');
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

  let dst = new Float32Array(0), src = new Float32Array(0), shade = new Float32Array(0), face = new Float32Array(0), shiftA = new Float32Array(0), skinA = new Float32Array(0);
  let idx = new Uint32Array(0);
  let maskSize = '';
  let scanUvA = new Float32Array(0), hasScan = false;
  let depthA = new Float32Array(0), fillA = new Float32Array(0), gainA = new Float32Array(0), scanUvB = new Float32Array(0);
  let maskObj: Mask | null = null, personObj: Mask | null = null, personSize = '';
  let texTime = -1, texW = 0, texH = 0;
  const QUAD = [0, 0, 0, 0, 0, 0, 0, 0]; // scratch for the full-frame quad (no per-frame array)
  const QUAD_IDX = [0, 1, 2, 0, 2, 3];
  return {
    /** The scan texture and its UVs (hybrid 3D): uploaded once. */
    setScan(scan: { uvs: Float32Array; texture: { width: number; height: number; data: Uint8ClampedArray } }) {
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, scanTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, scan.texture.width, scan.texture.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, scan.texture.data);
      scanUvA = new Float32Array(468 * 2);
      for (let i = 0; i < 468; i++) { scanUvA[i * 2] = scan.uvs[i * 2]; scanUvA[i * 2 + 1] = 1 - scan.uvs[i * 2 + 1]; } // v is flipped, like the renderer
      hasScan = true;
      gl.activeTexture(gl.TEXTURE0);
    },
    draw(video: HTMLVideoElement, w: number, h: number, warp: DrawWarp | null, mask: Mask | null, skinAmt: { smooth: number; tone: number } = { smooth: 0, tone: 0 }, person: Mask | null = null) {
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      gl.viewport(0, 0, w, h);
      gl.useProgram(prog); gl.bindVertexArray(vao);
      gl.uniform2f(uSize, w, h); gl.uniform2f(uTexel, 1 / w, 1 / h);
      gl.uniform1f(uSharpen, LIVE_TUNING.sharpen); gl.uniform1f(uGrainKeep, LIVE_TUNING.grainKeep);
      gl.uniform1f(uSmooth, warp ? skinAmt.smooth : 0); gl.uniform1f(uTone, warp ? skinAmt.tone : 0);
      gl.uniform1f(uRadius, warp ? skinRadiusPx(warp.faceWidthPx) : 2);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
      // Upload the camera picture only when the camera delivered a new frame (a 120 Hz screen redraws a 30 fps camera
      // several times), and re-specify the texture only when its size changed.
      if (video.currentTime !== texTime || texW !== w || texH !== h) {
        if (texW !== w || texH !== h) { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video); texW = w; texH = h; }
        else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, video);
        texTime = video.currentTime;
      }
      gl.uniform1i(uTex, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, maskTex);
      // A new mask object is made per segmentation pass (its pixel array may be reused in place), so upload on object change.
      if (mask && mask !== maskObj) {
        const size = `${mask.width}x${mask.height}`;
        if (size !== maskSize) { gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, mask.width, mask.height, 0, gl.RED, gl.UNSIGNED_BYTE, mask.data); maskSize = size; }
        else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, mask.width, mask.height, gl.RED, gl.UNSIGNED_BYTE, mask.data);
        maskObj = mask;
      }
      gl.uniform1i(uMask, 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, personTex);
      if (person && person !== personObj) {
        const size = `${person.width}x${person.height}`;
        if (size !== personSize) { gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, person.width, person.height, 0, gl.RED, gl.UNSIGNED_BYTE, person.data); personSize = size; }
        else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, person.width, person.height, gl.RED, gl.UNSIGNED_BYTE, person.data);
        personObj = person;
      }
      gl.uniform1i(uPerson, 2);
      gl.uniform1f(uUsePerson, warp && person ? 1 : 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.uniform1f(uUseMask, mask ? 1 : 0);
      // Full frame quad (+ warp mesh) in one vertex buffer.
      const V = warp ? warp.vertexCount : 0;
      const total = 4 + V;
      if (dst.length < total * 2) { depthA = new Float32Array(total); fillA = new Float32Array(total); gainA = new Float32Array(total); scanUvB = new Float32Array(total * 2); dst = new Float32Array(total * 2); src = new Float32Array(total * 2); shade = new Float32Array(total); face = new Float32Array(total); shiftA = new Float32Array(total); skinA = new Float32Array(total); }
      QUAD[2] = w; QUAD[4] = w; QUAD[5] = h; QUAD[7] = h;
      for (let i = 0; i < 8; i++) { dst[i] = QUAD[i]; src[i] = QUAD[i]; }
      for (let i = 0; i < 4; i++) { shade[i] = 1; face[i] = 0; shiftA[i] = 0; skinA[i] = 0; depthA[i] = HYBRID_ON ? 0.95 : 0; fillA[i] = 0; gainA[i] = 1; scanUvB[i * 2] = 0; scanUvB[i * 2 + 1] = 0; }
      for (let i = 0; i < V; i++) {
        dst[8 + i * 2] = warp!.dstX[i]; dst[8 + i * 2 + 1] = warp!.dstY[i];
        src[8 + i * 2] = warp!.srcX[i]; src[8 + i * 2 + 1] = warp!.srcY[i];
        shade[4 + i] = warp!.shade[i]; face[4 + i] = warp!.faceWeight[i]; shiftA[4 + i] = warp!.shift[i]; skinA[4 + i] = warp!.skin[i];
        depthA[4 + i] = HYBRID_ON ? warp!.depth[i] : 0;
        const f = hasScan && warp!.fill && i < 468 ? warp!.fill[i] : 0;
        fillA[4 + i] = f; gainA[4 + i] = f > 0 && warp!.gain ? warp!.gain[i] : 1;
        if (i < 468) { scanUvB[(4 + i) * 2] = scanUvA[i * 2]; scanUvB[(4 + i) * 2 + 1] = scanUvA[i * 2 + 1]; } else { scanUvB[(4 + i) * 2] = 0; scanUvB[(4 + i) * 2 + 1] = 0; }
      }
      const up = (b: WebGLBuffer, a: Float32Array, n: number) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, a.subarray(0, n), gl.STREAM_DRAW); };
      up(bufs.dst, dst, total * 2); up(bufs.src, src, total * 2); up(bufs.shade, shade, total); up(bufs.face, face, total); up(bufs.shift, shiftA, total); up(bufs.skin, skinA, total);
      up(bufs.depth, depthA, total); up(bufs.scanUv, scanUvB, total * 2); up(bufs.fill, fillA, total); up(bufs.gain, gainA, total);
      const nB = warp ? warp.bandTris.length : 0, nF = warp ? warp.faceTris.length : 0;
      const nIdx = 6 + nB + nF;
      if (idx.length < nIdx) idx = new Uint32Array(nIdx);
      idx.set(QUAD_IDX);
      if (warp) {
        for (let i = 0; i < nB; i++) idx[6 + i] = warp.bandTris[i] + 4;
        for (let i = 0; i < nF; i++) idx[6 + nB + i] = warp.faceTris[i] + 4;
      }
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx.subarray(0, nIdx), gl.STREAM_DRAW);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, scanTex);
      gl.uniform1i(uScan, 3); gl.uniform1f(uUseScan, hasScan && warp ? 1 : 0);
      gl.activeTexture(gl.TEXTURE0);
      // Depth test on the edited surface (the whole-frame quad and the band are the farthest layer).
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.drawElements(gl.TRIANGLES, nIdx, gl.UNSIGNED_INT, 0);
    },
    // Free the objects but keep the context: the same <canvas> is reused when the camera is switched or "Try again" is
    // pressed, and a context that was force-lost can never be re-created on that element.
    dispose() {
      gl.deleteTexture(tex); gl.deleteTexture(maskTex); gl.deleteTexture(personTex); gl.deleteTexture(scanTex); gl.deleteProgram(prog); gl.deleteVertexArray(vao); gl.deleteBuffer(idxBuf);
      for (const b of Object.values(bufs)) gl.deleteBuffer(b);
    },
  };
}

/** Rolling per-stage timings (ms) for ?perf=1: written to a <pre> twice a second, and logged in dev. */
function makePerf(el: { current: HTMLPreElement | null }) {
  const sums: Record<string, { s: number; n: number }> = {};
  let frames = 0, total = 0, t0 = performance.now();
  return {
    add(stage: string, ms: number) { const e = (sums[stage] ??= { s: 0, n: 0 }); e.s += ms; e.n++; },
    frame(ms: number) {
      frames++; total += ms;
      const now = performance.now();
      if (now - t0 < 500) return;
      const line = (k: string) => `${k.padEnd(10)} ${(sums[k] ? sums[k].s / sums[k].n : 0).toFixed(1)} ms`;
      const text = `camera frames ${(frames / ((now - t0) / 1000)).toFixed(0)} /s   frame ${(total / Math.max(1, frames)).toFixed(1)} ms\n`
        + ['detect', 'luma', 'segment', 'warp', 'draw'].map(line).join('\n');
      if (el.current) el.current.textContent = text;
      if (import.meta.env.DEV) (window as unknown as { __livePerf?: string }).__livePerf = text;
      for (const k of Object.keys(sums)) delete sums[k];
      frames = 0; total = 0; t0 = now;
    },
  };
}

/** Small CPU copy of the frame for reading skin brightness (shading light fit). */
function makeLumSampler() {
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d', { willReadFrequently: true });
  let data: Uint8ClampedArray | null = null, sw = 0, sh = 0, scale = 1;
  return {
    update(video: HTMLVideoElement, w: number, h: number) {
      if (!ctx) return;
      sw = 192; sh = Math.max(2, Math.round((192 * h) / w)); scale = sw / w;
      if (c.width !== sw || c.height !== sh) { c.width = sw; c.height = sh; }
      ctx.drawImage(video, 0, 0, sw, sh);
      data = ctx.getImageData(0, 0, sw, sh).data;
    },
    /** Mean luma (0..1) of the whole small frame (a coarse grid of samples): the room's brightness when no face is found. */
    mean(): number {
      if (!data) return 0.5;
      let s = 0, n = 0;
      for (let i = 0; i < data.length; i += 4 * 7) { s += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]; n++; }
      return n ? s / n / 255 : 0.5;
    },
    /** Mean luma (0..1) of a 3x3 patch at frame pixel (x, y). */
    sample(x: number, y: number): number {
      if (!data) return 0;
      const cx = Math.round(x * scale), cy = Math.round(y * scale);
      let s = 0, n = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const px = Math.min(sw - 1, Math.max(0, cx + dx)), py = Math.min(sh - 1, Math.max(0, cy + dy));
        const i = (py * sw + px) * 4;
        s += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]; n++;
      }
      return s / n / 255;
    },
  };
}

/** Pose / expression inputs that mean "nothing to judge": used while no face is found. */
const NO_FACE: HealthInput = {
  faceFound: false, fitError: 0, yawDeg: 0, pitchDeg: 0, rollDeg: 0, mouthOpenCm: 0, mouthWiden: 1, jitterPx: 0,
  faceWidthPx: 400, frameWidthPx: 1280, edgeMargin: 1, speed: 0, covered: 0, skinLuma: 0.5,
};

function errorKindOf(err: unknown): ErrorKind {
  const name = (err as { name?: string } | null)?.name ?? '';
  if (typeof window !== 'undefined' && !window.isSecureContext) return 'insecure';
  if (name === 'NotAllowedError' || name === 'SecurityError' || name === 'PermissionDeniedError') return 'denied';
  if ((err as { message?: string } | null)?.message === 'model') return 'model';
  return 'unavailable';
}

const ERROR_TEXT: Record<ErrorKind, string> = {
  denied: 'Camera access is off. Allow the camera for this site in your browser settings, then try again.',
  unavailable: "Can't open the camera. Close other apps that use it, then try again.",
  insecure: 'This page needs a secure (https) connection to use the camera.',
  model: "Face tracking couldn't start. Check your connection and try again.",
};

/** When the camera was last reopened automatically after it ended or froze (survives the restart that setAttempt causes). */
let lastCamRestart: number | null = null;

export function LiveMirror({ base, edited: planned, triangles, skin, scan, onClose, looks, onPickLook }: Props) {
  const [intensity, setIntensityState] = useState<LiveIntensity>(() => loadIntensity(safeStorage));
  const setIntensity = (v: LiveIntensity) => { setIntensityState(v); safeStorage.set(INTENSITY_KEY, v); };
  const edited = useMemo(() => scaleEdit(base, planned, LIVE_INTENSITY[intensity]), [base, planned, intensity]);
  const emptyPlan = useMemo(() => planSize(base, planned) < 0.02, [base, planned]);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [stage, setStage] = useState<Stage>('starting');
  const [errorKind, setErrorKind] = useState<ErrorKind>('unavailable');
  const [attempt, setAttempt] = useState(0);
  /** True once the first picture has been drawn (the loading screen goes away then). */
  const [ready, setReady] = useState(false);
  const [step, setStep] = useState<LoadStep>('camera');
  const [maskLoad, setMaskLoad] = useState<{ phase: 'download' | 'init'; fraction: number } | null>(null);
  const [det, setDet] = useState<DetectorProgress>({ phase: 'idle', fraction: 0 });
  const [elapsed, setElapsed] = useState(0);
  const [healthUi, setHealthUi] = useState<{ level: HealthLevel; reason: HealthReason | null }>({ level: 'good', reason: null });
  const [showBefore, setShowBefore] = useState(false);
  const beforeRef = useRef(false);
  beforeRef.current = showBefore;
  // Several cameras (a laptop with an external webcam, a tablet's front and back): the user can switch. Cameras that
  // face away from the user are shown un-mirrored, like a real rear camera.
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);
  const [activeCam, setActiveCam] = useState('');
  const [rear, setRear] = useState(false);
  const deviceIdRef = useRef('');
  const editedRef = useRef(edited);
  editedRef.current = edited;
  const nBase = useMemo(() => vertexNormals(base, triangles, 468), [base, triangles]);
  const nEdit = useMemo(() => vertexNormals(edited, triangles, 468), [edited, triangles]);
  const nEditRef = useRef(nEdit);
  nEditRef.current = nEdit;
  const skinRef = useRef(skin);
  skinRef.current = skin;
  const scanRef = useRef(scan);
  scanRef.current = scan;
  // ?perf=1 shows per-stage timings (ms) and the processed camera fps, to find what limits a phone.
  const showPerf = typeof location !== 'undefined' && new URLSearchParams(location.search).has('perf');
  const perfRef = useRef<HTMLPreElement>(null);

  useEffect(() => subscribeDetectorProgress(setDet), []);
  // Computers: hold Space or B to compare with the before picture, Esc closes.
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.key === 'Escape') { onClose(); return; }
      // Leave Space alone on buttons / the camera picker so the keyboard can still operate them.
      const t = e.target as HTMLElement | null;
      if (t && /^(BUTTON|SELECT|INPUT|TEXTAREA)$/.test(t.tagName)) return;
      if ((e.key === ' ' || e.key.toLowerCase() === 'b') && !e.repeat) { e.preventDefault(); setShowBefore(true); }
    };
    const up = (e: KeyboardEvent) => { if (e.key === ' ' || e.key.toLowerCase() === 'b') setShowBefore(false); };
    const blur = () => setShowBefore(false);
    window.addEventListener('keydown', down); window.addEventListener('keyup', up); window.addEventListener('blur', blur);
    return () => { window.removeEventListener('keydown', down); window.removeEventListener('keyup', up); window.removeEventListener('blur', blur); };
  }, [onClose]);
  const chooseCamera = (id: string) => { deviceIdRef.current = id; setActiveCam(id); setAttempt((n) => n + 1); };
  useEffect(() => {
    if (ready || stage === 'error') return;
    const id = window.setInterval(() => setElapsed((e) => e + 1), 1000);
    return () => window.clearInterval(id);
  }, [ready, stage, attempt]);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let raf = 0, alive = true;
    let gl: ReturnType<typeof makeGl> = null;
    const euro = new SimilaritySmoother(LM.rigid, LIVE_SIM, liveBetaPerPoint(base));
    const lum = makeLumSampler();
    const occ = getOcclusion(); // one engine for the page: re-opening the mirror must not reload it
    const releaseOcc = holdOcclusion(); // not freed by the hidden-tab release while this mirror is open
    const perf = makePerf(perfRef);
    const jitter = new JitterTracker(), speed = new SpeedTracker(), healthSm = new HealthSmoother();
    const neutralMouth = mouthOfModel(base);
    let began = false;
    let releaseLease: (() => void) | null = null;
    let removeLost: (() => void) | null = null;
    const guard = makeMaskGuard(safeLocalStorage(), typeof location !== 'undefined' ? location.search : '');
    let light: Light | null = null;
    let strength = 1; // eased toward 0 / 1 by the compare button and the tracking health
    let missed = 0, lastGoodAt = performance.now();
    let scanLuma: Float32Array | null = null; // hybrid 3D: the scan's brightness at every vertex (once per scan)
    const t0 = performance.now();
    const since = () => `${Math.round(performance.now() - t0)}ms`;
    setStage('starting'); setReady(false); setStep('camera'); setMaskLoad(null); setElapsed(0);
    setHealthUi({ level: 'good', reason: null });
    devLog(`live start attempt=${attempt} ua=${typeof navigator !== 'undefined' ? navigator.userAgent.slice(0, 90) : '?'}`);
    // Leaving the page (closing the tab, switching app) only runs if the page was alive, so it proves the
    // mask did not freeze it. A frozen page cannot run these handlers.
    const settle = () => { if (began) guard.ok(); };
    let onShown: (() => void) | null = null;
    const onVisibility = () => { if (document.visibilityState === 'hidden') settle(); else onShown?.(); };
    document.addEventListener('visibilitychange', onVisibility);
    window.addEventListener('pagehide', settle); // the page is still 'visible' while this fires: no check
    (async () => {
      try {
        releaseLease = leaseVideo();
        const model = acquireVideo();
        model.catch(() => { /* reported below */ });
        if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) throw Object.assign(new Error('insecure'), { name: 'SecurityError' });
        // Ask for 720p: enough pixels for the face on any webcam (tracking accuracy is limited by the landmark model, not
        // the sensor, above ~480p) without the cost of 1080p+ frames. A chosen camera replaces the user-facing default.
        const pick = deviceIdRef.current;
        const sizes = { width: { ideal: 1280 }, height: { ideal: 720 } };
        stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: pick ? { deviceId: { exact: pick }, ...sizes } : { facingMode: 'user', ...sizes } });
        if (!alive) { stream.getTracks().forEach((t) => t.stop()); return; }
        const settings = stream.getVideoTracks()[0]?.getSettings?.();
        // The field of view the scan measured, but only for the camera it was measured with; any other camera keeps the 63 degree default.
        setAssumedVfovDeg(profileFor(stream.getVideoTracks()[0]?.label ?? '', loadCameraProfile(safeStorage)));
        setRear(settings?.facingMode === 'environment');
        // Labels (and a full list) only exist once permission is granted, so list the cameras now.
        void navigator.mediaDevices.enumerateDevices?.().then((all) => {
          if (alive) setCameras(all.filter((d) => d.kind === 'videoinput'));
          if (alive && settings?.deviceId) setActiveCam(settings.deviceId);
        }).catch(() => { /* the picker just stays hidden */ });
        const video = videoRef.current!;
        video.srcObject = stream;
        await video.play();
        if (!alive) return;
        devLog(`live camera ready after ${since()} (${video.videoWidth}x${video.videoHeight})`);
        setStage('loading'); setStep('tracker');
        try { await model; } catch { throw new Error('model'); }
        if (!alive) return;
        devLog(`live tracker ready after ${since()}`);
        gl = makeGl(canvasRef.current!);
        if (!gl) throw new Error('unavailable');
        const sc = scanRef.current;
        if (sc && HYBRID_ON) { gl.setScan(sc); scanLuma = scanLumaPerVertex(sc.texture as never, sc.uvs, 468); }
        // The hands / hair mask model downloads and warms up on the GPU while the loading screen is up (its
        // progress is shown): capped, so a slow device just goes without it. The mirror works without the mask.
        // The guard skips it when the previous run never finished with it (a freeze cannot be caught in-page).
        if (guard.allowed()) {
          setStep('mask');
          guard.begin(); began = true;
          // Wait only a few seconds for it: the mirror goes live without the hand mask and the mask joins
          // when it is ready (the first load is slow on a phone; later openings find it already loaded).
          const loadingMask = occ.load((p) => alive && setMaskLoad(p));
          void loadingMask.then(() => devLog(`live mask ready after ${since()} delegate=${occ.delegate ?? 'none'} failed=${occ.failed}`));
          const raced = await Promise.race([loadingMask.then(() => 'ready' as const), new Promise<'later'>((r) => setTimeout(() => r('later'), MASK_WAIT_MS))]);
          if (raced === 'later') devLog(`live going live without the hand mask for now (${since()}); it joins when ready`);
        } else devLog('live mask skipped by the crash guard');
        if (!alive) return;
        setStep('start'); setStage('live');
        let lastVideoTime = -1, lastFrameAt = 0, frameMsEma = 33, guardSettled = false, firstDrawn = false;
        // The camera can end under us (permission revoked, unplugged, the OS reclaiming it when the app was in the background) or freeze: reopen it
        // once in a while, otherwise show the error card with Try again. A frozen frame must never stay on screen looking live.
        let stallAt = performance.now(), camGone = false;
        const camLost = () => {
          if (!alive || camGone) return; camGone = true;
          devLog('live camera lost (ended or frozen)');
          if (cameraLostAction(Date.now(), lastCamRestart) === 'restart') { lastCamRestart = Date.now(); setAttempt((n) => n + 1); }
          else { stream?.getTracks().forEach((tr2) => tr2.stop()); setErrorKind('unavailable'); setStage('error'); }
        };
        stream.getVideoTracks().forEach((tr2) => tr2.addEventListener('ended', camLost));
        onShown = () => { stallAt = performance.now(); if (stream?.getVideoTracks().some((tr2) => tr2.readyState === 'ended')) camLost(); else if (video.paused) void video.play().catch(() => {}); };
        let lastWarp: ReturnType<typeof computeLiveWarp> | null = null; let lastHealth: HealthInput | null = null;
        let lastUiAt = 0, lastLevel: HealthLevel = 'good', lastReason: HealthReason | null = null, lastTelemetry = performance.now();
        let frames = 0, levelCounts = { good: 0, weak: 0, lost: 0 } as Record<HealthLevel, number>;
        const reasonCounts: Partial<Record<HealthReason, number>> = {};
        let latest = { yaw: 0, pitch: 0, roll: 0, mouth: 0, fit: 0, jit: 0, spd: 0, cov: 0, conf: 1 };
        let failures = 0, lumTick = 0, denoiseOn = false, skinLumaEma = 0.5;
        const denoiser = createDenoiser();
        const tick = () => {
          if (!alive) return;
          raf = requestAnimationFrame(tick);
          // One bad frame (a GPU hiccup in the tracker, a lost GL context) must not freeze the picture silently:
          // a few in a row end in the error screen, where "Try again" restarts everything.
          try { step(); failures = 0; } catch (err) {
            if (failures === 0 || failures === 3) console.warn('[live] frame error', err); // visible, not silent: a failing step also leaves the picture frozen
            if (++failures < 8) return;
            cancelAnimationFrame(raf); alive = false;
            console.error('[live] frame failed', err);
            devLog(`live frame error x${failures}: ${String((err as Error)?.message ?? err).slice(0, 120)}`);
            stream?.getTracks().forEach((t) => t.stop());
            setErrorKind('unavailable'); setStage('error');
          }
        };
        const step = () => {
          if (frameStalled(stallAt, performance.now(), document.visibilityState === 'visible')) { camLost(); return; }
          const w = video.videoWidth, h = video.videoHeight;
          if (!w || !h || video.readyState < 2) return;
          // The screen may refresh faster than the camera: process each camera frame once, and just
          // redraw the previous result otherwise (no duplicate tracking, no wasted warp work).
          if (video.currentTime === lastVideoTime) {
            if (lastWarp === null) return; // no face yet: nothing new to track or draw until the camera delivers a frame
            const t0d = performance.now();
            gl!.draw(video, w, h, lastWarp, occ.mask, liveSkinAmounts(skinRef.current, strength), occ.person);
            perf.add('draw', performance.now() - t0d);
            return;
          }
          lastVideoTime = video.currentTime;
          const now = performance.now();
          stallAt = now;
          const dtMs = lastFrameAt ? Math.min(250, now - lastFrameAt) : FRAME_MS; // the camera frame period: all easing below is in time, not in frames
          if (lastFrameAt) frameMsEma += (Math.min(200, now - lastFrameAt) - frameMsEma) * 0.1;
          lastFrameAt = now;
          const tFrame = now;
          const { landmarks } = unpackResult(detectVideoFrame(denoiseOn ? denoiser.frame(video, w, h) : video, now));
          perf.add('detect', performance.now() - tFrame);
          let warp: ReturnType<typeof computeLiveWarp> | null = null;
          let health: HealthInput = NO_FACE;
          if (landmarks && landmarks.length >= 468 * 3) {
            if (resetOnReturn(missed, now - lastGoodAt)) { euro.reset(); jitter.reset(); speed.reset(); } // the face came back: do not glide in from where it was
            missed = 0; lastGoodAt = now;
            const jitterPx = jitter.update(landmarks, w, h);
            const smooth = euro.filter(landmarks, now, [w, h, w]);
            const t1 = performance.now();
            // The brightness copy (a GPU->CPU read-back of the frame) only feeds the slow light fit and the darkness check: every 3rd camera frame is plenty.
            if (lumTick++ % 3 === 0) lum.update(video, w, h);
            const t1b = performance.now();
            occ.update(video, now, frameMsEma, faceBox(smooth));
            if (!guardSettled && (occ.passes >= 3 || occ.tooSlow)) { guardSettled = true; if (occ.tooSlow) guard.off(); else guard.ok(); }
            perf.add('luma', t1b - t1);
            perf.add('segment', performance.now() - t1b);
            const t2 = performance.now();
            warp = computeLiveWarp(base, editedRef.current, smooth, w, h, triangles, {
              strength,
              shading: { nBase, nEdit: nEditRef.current, sampleLum: lum.sample, prevLight: light },
            });
            perf.add('warp', performance.now() - t2);
            if (scanLuma) { // hybrid 3D: where the warp over-stretches camera pixels, blend in the (brightness-matched) scan
              warp.fill = stretchFill(warp);
              warp.gain = fillGain(warp.fill, warp.srcX, warp.srcY, scanLuma, lum.sample, 468);
            }
            light = warp.light;
            // ---- tracking health: how far can we trust this frame? ----
            const mouth = mouthOfLive(smooth, w, h, warp.pxPerCm, warp.pose.yawDeg, neutralMouth);
            let skinLuma = 0;
            for (const i of SKIN_LUMA_POINTS) skinLuma += lum.sample(smooth[i * 3] * w, smooth[i * 3 + 1] * h);
            skinLuma /= 4;
            skinLumaEma += (skinLuma - skinLumaEma) * 0.1; denoiseOn = denoiseWanted(skinLumaEma, denoiseOn); // dark and noisy frames lose the tracker: see lowLight.ts
            health = {
              faceFound: true, fitError: warp.fitError, yawDeg: warp.pose.yawDeg, pitchDeg: warp.pose.pitchDeg, rollDeg: warp.pose.rollDeg,
              mouthOpenCm: mouth.openCm, mouthWiden: mouth.widen, jitterPx, faceWidthPx: warp.faceWidthPx, frameWidthPx: Math.min(w, h),
              edgeMargin: edgeMargin(faceBox(smooth)), speed: speed.update(smooth, w, h, warp.faceWidthPx, now),
              covered: coveredFraction(occ.mask, smooth), skinLuma,
            };
            latest = { yaw: warp.pose.yawDeg, pitch: warp.pose.pitchDeg, roll: warp.pose.rollDeg, mouth: mouth.openCm, fit: warp.fitError, jit: jitterPx, spd: health.speed, cov: health.covered, conf: 1 };
            if (import.meta.env.DEV) {
              let maxShade = 0;
              for (const v of warp.shade) maxShade = Math.max(maxShade, Math.abs(v - 1));
              (window as unknown as { __live?: unknown }).__live = { maxShiftPx: warp.maxShiftPx, rmsPx: warp.rmsPx, strength, w, h, light, maxShade, mask: !!occ.mask, maskFailed: occ.failed, passes: occ.passes, cost: occ.costMs, tooSlow: occ.tooSlow, delegate: occ.delegate, person: !!occ.person };
            }
          } else {
            missed++; speed.reset();
            // With no face found the skin cannot be measured: the room's brightness decides, so a tracker that lost the face in the dark can get its denoised frame.
            if (missed > 2) { if (lumTick++ % 3 === 0) lum.update(video, w, h); skinLumaEma += (lum.mean() - skinLumaEma) * 0.1; denoiseOn = denoiseWanted(skinLumaEma, denoiseOn); }
            // The tracker can lose the face for a frame or two (a wide mouth, a blink of motion blur). Keep the last good frame's warp and
            // health for up to ~130 ms instead of flashing the unedited face; a real loss still shows after that.
            if (holdLastWarp(missed, now - lastGoodAt) && lastWarp && lastHealth) { warp = lastWarp; health = lastHealth; }
          }
          const hs = healthSm.update(computeHealth(health), dtMs);
          latest.conf = hs.confidence;
          if (import.meta.env.DEV) (window as unknown as { __liveHealth?: unknown }).__liveHealth = { ...latest, level: hs.level, reason: hs.reason, strength, factors: computeHealth(health).factors };
          // The edit fades with the confidence (a failing track shows the real face, not a glitchy one) and
          // comes back more slowly; the compare button still wins.
          const target = (beforeRef.current ? 0 : 1) * editFade(hs.quality);
          strength += (target - strength) * easeFactor(target < strength ? 0.4 : 0.15, dtMs);
          if (hs.level !== lastLevel || hs.reason !== lastReason) {
            if (now - lastUiAt > 250 || hs.level !== lastLevel) { lastUiAt = now; lastLevel = hs.level; lastReason = hs.reason; setHealthUi({ level: hs.level, reason: hs.reason }); }
          }
          frames++; levelCounts[hs.level]++;
          if (hs.reason) reasonCounts[hs.reason] = (reasonCounts[hs.reason] ?? 0) + 1;
          lastWarp = warp; if (warp) lastHealth = health;
          const t3 = performance.now();
          gl!.draw(video, w, h, warp, warp ? occ.mask : null, liveSkinAmounts(skinRef.current, strength), occ.person);
          perf.add('draw', performance.now() - t3);
          if (!firstDrawn) { firstDrawn = true; setReady(true); devLog(`live first picture after ${since()}`); }
          perf.frame(performance.now() - tFrame);
          // Phone telemetry (dev only): once every 2 s, what the tracking looked like.
          if (now - lastTelemetry > 2000) {
            const dt = (now - lastTelemetry) / 1000; lastTelemetry = now;
            const top = Object.entries(reasonCounts).sort((x, y) => (y[1] ?? 0) - (x[1] ?? 0)).slice(0, 2).map(([k, v]) => `${k}:${v}`).join(',');
            devLog(`live fps=${(frames / dt).toFixed(0)} ms/frame=${frameMsEma.toFixed(0)} mask=${occ.mask ? 'on' : occ.tooSlow ? 'slow' : occ.failed ? 'failed' : 'off'}${occ.costMs ? '(' + occ.costMs.toFixed(0) + 'ms)' : ''} ` +
              `good/weak/lost=${levelCounts.good}/${levelCounts.weak}/${levelCounts.lost} why=${top || '-'} conf=${latest.conf.toFixed(2)} ` +
              `yaw=${latest.yaw.toFixed(0)} pitch=${latest.pitch.toFixed(0)} roll=${latest.roll.toFixed(0)} mouth=${latest.mouth.toFixed(1)}cm fit=${latest.fit.toFixed(3)} jit=${latest.jit.toFixed(2)}px spd=${latest.spd.toFixed(2)} cov=${latest.cov.toFixed(2)} strength=${strength.toFixed(2)}`);
            frames = 0; levelCounts = { good: 0, weak: 0, lost: 0 }; for (const k of Object.keys(reasonCounts)) delete reasonCounts[k as HealthReason];
          }
        };
        // The browser may take the GL context away (app backgrounded on a phone): restart cleanly instead of going black.
        const onLost = (e: Event) => { e.preventDefault(); if (alive) setAttempt((n) => n + 1); };
        canvasRef.current!.addEventListener('webglcontextlost', onLost);
        removeLost = () => canvasRef.current?.removeEventListener('webglcontextlost', onLost);
        tick();
      } catch (err) {
        stream?.getTracks().forEach((t) => t.stop()); // do not leave the camera light on behind the error card
        console.error('[live] start failed', err);
        devLog(`live error after ${since()}: ${String((err as Error)?.name ?? '')} ${String((err as Error)?.message ?? err).slice(0, 120)}`);
        // A camera that was picked and is gone (unplugged, in use elsewhere): "Try again" goes back to the default one.
        if (alive && deviceIdRef.current && !stream) { deviceIdRef.current = ''; setActiveCam(''); }
        if (alive) { setErrorKind(errorKindOf(err)); setStage('error'); }
      }
    })();
    return () => {
      alive = false;
      removeLost?.();
      cancelAnimationFrame(raf);
      stream?.getTracks().forEach((t) => t.stop());
      gl?.dispose();
      releaseOcc();
      occ.mask = null; occ.person = null; // the shared engine stays loaded; only this session's picture is dropped
      releaseLease?.();
      document.removeEventListener('visibilitychange', onVisibility);
      window.removeEventListener('pagehide', settle);
      if (began) guard.ok(); // a normal close proves the page did not freeze (only for a marker THIS run wrote)
    };
  }, [base, triangles, nBase, attempt]);

  // ---- what the loading screen says ----------------------------------------------------------------
  const loading = !ready && stage !== 'error';
  const shown = ready && stage !== 'error'; // after the camera is lost the error card is the whole story: no tracking pill or glowing edge behind it
  const stepIndex = step === 'camera' ? 0 : step === 'tracker' ? 1 : step === 'mask' ? 2 : 3;
  const trackerFraction = det.phase === 'download' ? det.fraction : det.phase === 'idle' ? 0 : 1;
  const maskFraction = maskLoad ? (maskLoad.phase === 'download' ? maskLoad.fraction : 1) : 0;
  // One honest bar for the whole start-up: camera 10%, face tracking 60%, skin filter 25%, first picture 5%.
  const overall = step === 'camera' ? 0.04 : step === 'tracker' ? 0.1 + 0.6 * trackerFraction : step === 'mask' ? 0.7 + 0.25 * maskFraction : 0.97;
  const title = step === 'camera' ? tr('Starting camera…')
    : step === 'tracker' ? (det.phase === 'download' ? `${tr('Downloading face tracking…')} ${Math.round(det.fraction * 100)}%` : tr('Preparing face tracking…'))
    : step === 'mask' ? (maskLoad?.phase === 'download' ? `${tr('Downloading skin filter…')} ${Math.round(maskLoad.fraction * 100)}%` : tr('Preparing skin filter…'))
    : tr('Almost there…');
  // The camera request has no time limit (a permission prompt may wait for the user), so after 8 s say what it is waiting for.
  const slowHint = step === 'camera' && elapsed >= 8 ? tr('Waiting for the camera. Allow access if your browser asks, or close other apps that use it.') : elapsed >= 25 ? tr('Still working. Hang on…') : elapsed >= 7 ? tr('First time only: this can take up to a minute on a phone.') : '';
  const stepLabels = [tr('Camera'), tr('Face tracking'), tr('Skin filter')];

  const th = getLang() === 'th';
  const reasonText = healthUi.reason ? (th ? HEALTH_TEXT[healthUi.reason].th : HEALTH_TEXT[healthUi.reason].en) : '';
  const statusText = healthUi.level === 'good' ? tr('Tracking good')
    : !reasonText ? tr('Tracking recovering…')
    : `${healthUi.level === 'weak' ? tr('Weak') : tr('Lost')} · ${reasonText}`;
  const hint = showBefore ? tr('Before') : emptyPlan ? tr('No changes in your plan yet: pick a look on the side')
    : intensity === 'real' ? tr('Your plan, live') : tr('Your plan, shown stronger (×{k})', { k: LIVE_INTENSITY[intensity] });
  const intensityLabels: Record<LiveIntensity, string> = { real: tr('Real'), clear: tr('Clear'), strong: tr('Strong') };

  return (
    <div className={`live-mirror${loading ? ' is-loading' : ''}`} role="dialog" aria-label={tr('Live mirror')}>
      <video ref={videoRef} className="live-mirror__video" playsInline muted />
      <canvas key={attempt} ref={canvasRef} className={`live-mirror__canvas${rear ? ' is-rear' : ''}`} />
      {shown && <div className={`live-mirror__edge is-${healthUi.level}`} aria-hidden="true" />}
      {showPerf && <pre ref={perfRef} className="live-mirror__perf" aria-hidden="true" />}
      <div className="live-mirror__top">
        <span className="live-mirror__hint" aria-live="polite">{shown ? hint : ''}</span>
        <div className="live-mirror__cams">
          {cameras.length > 1 && (
            <select value={activeCam} onChange={(e) => chooseCamera(e.target.value)} aria-label={tr('Camera')}>
              {cameras.map((c, i) => <option key={c.deviceId || i} value={c.deviceId}>{c.label || `${tr('Camera')} ${i + 1}`}</option>)}
            </select>
          )}
          <button type="button" className="icon-btn" onClick={onClose} aria-label={tr('Close')}><IconClose /></button>
        </div>
      </div>
      {shown && (
        <div className={`live-mirror__status is-${healthUi.level}`} role="status" aria-live="polite">
          <i className="live-mirror__dot" aria-hidden="true" />
          <span>{statusText}</span>
        </div>
      )}
      {loading && (
        <div className="live-load" role="status" aria-live="polite">
          <div className="live-load__card">
            <div className="live-load__ring" aria-hidden="true" />
            <p className="live-load__title">{title}</p>
            <div className="live-load__bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(overall * 100)}>
              <div className="live-load__fill" style={{ width: `${Math.max(3, overall * 100)}%` }} />
            </div>
            <ol className="live-load__steps">
              {stepLabels.map((label, i) => (
                <li key={label} className={i < stepIndex ? 'is-done' : i === stepIndex ? 'is-active' : ''}>
                  <i aria-hidden="true" />{label}
                </li>
              ))}
            </ol>
            <p className="live-load__hint">{slowHint}</p>
          </div>
        </div>
      )}
      {stage === 'error' && (
        <div className="live-load" role="alert">
          <div className="live-load__card">
            <p className="live-load__title">{tr('Camera unavailable')}</p>
            <p className="live-load__hint is-shown">{tr(ERROR_TEXT[errorKind])}</p>
            <div className="live-load__actions">
              <button type="button" className="btn btn-primary" onClick={() => setAttempt((n) => n + 1)}>{tr('Try again')}</button>
              <button type="button" className="btn btn-secondary" onClick={onClose}>{tr('Close')}</button>
            </div>
          </div>
        </div>
      )}
      {ready && (
        <div className="live-mirror__side">
          {looks && looks.length > 0 && onPickLook && (
            <div className="live-mirror__looks" role="group" aria-label={tr('Looks')}>
              {looks.map((l) => (
                <button key={l.id} type="button" className={`live-chip${l.active ? ' is-on' : ''}`} aria-pressed={l.active} onClick={() => onPickLook(l.id)}>{l.label}</button>
              ))}
            </div>
          )}
          <div className="live-mirror__intensity" role="radiogroup" aria-label={tr('How strongly to show the change')}>
            {(Object.keys(LIVE_INTENSITY) as LiveIntensity[]).map((k) => (
              <button key={k} type="button" role="radio" aria-checked={intensity === k} className={`live-chip${intensity === k ? ' is-on' : ''}`} onClick={() => setIntensity(k)}>
                {intensityLabels[k]}{k === 'real' ? '' : ` ×${LIVE_INTENSITY[k]}`}
              </button>
            ))}
          </div>
        </div>
      )}
      {ready && (
        <div className="live-mirror__bottom">
          <button type="button" className="btn btn-secondary live-mirror__hold"
            onPointerDown={() => setShowBefore(true)} onPointerUp={() => setShowBefore(false)}
            onPointerLeave={() => setShowBefore(false)} onPointerCancel={() => setShowBefore(false)}
            onContextMenu={(e) => e.preventDefault()}>
            {tr('Hold to see before')}
          </button>
        </div>
      )}
    </div>
  );
}

/** The mirror's WebGL renderer, for dev inspection harnesses only (renders a warped frame from any image source). */
export const makeLiveGlForInspection = makeGl;

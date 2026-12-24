import * as THREE from 'three';
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import { LM } from '../core/landmarks';
import { CANONICAL_POSITIONS, CANONICAL_TRIANGLES } from '../data/canonicalFace';
import { measureOverlay } from '../analysis/metrics';
import { fuseShape } from '../reconstruct/fusion';
import { applySim } from '../reconstruct/align';

interface View { tag: string; index: number; yawDeg: number; pitchDeg: number; toneIndex: number }
interface Capture { subject: number; views: View[]; predicted: { ratio: number } }
interface Landmark { x: number; y: number; z: number }
const width = 640;
const distanceCm = 35;
const tones = [[0.85, 0.66, 0.54], [0.72, 0.52, 0.40], [0.58, 0.40, 0.30], [0.93, 0.78, 0.68]];
const ratioPoints: number[] = [LM.alaRight, LM.alaLeft, LM.eyeInnerRight, LM.eyeInnerLeft];

async function createDetector() {
  const fileset = await FilesetResolver.forVisionTasks('/wasm');
  return FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: '/models/face_landmarker.task', delegate: 'CPU' }, runningMode: 'IMAGE', numFaces: 1,
  });
}

function cropFeatures(image: CanvasImageSource, landmarks: Landmark[], context: CanvasRenderingContext2D,
  imageWidth = width, imageHeight = width) {
  const span = Math.max(0.08, Math.hypot(landmarks[33].x - landmarks[263].x,
    (landmarks[33].y - landmarks[263].y) * imageHeight / imageWidth));
  const features = [];
  for (const { x, y, size } of [
    { x: landmarks[4].x, y: landmarks[4].y, size: 0.62 * span },
    { x: (landmarks[133].x + landmarks[362].x) / 2, y: (landmarks[133].y + landmarks[362].y) / 2, size: 0.9 * span },
  ]) {
    context.clearRect(0, 0, 8, 8);
    context.drawImage(image, (x - size / 2) * imageWidth, y * imageHeight - size * imageWidth / 2,
      size * imageWidth, size * imageWidth, 0, 0, 8, 8);
    const pixels = context.getImageData(0, 0, 8, 8).data;
    for (let i = 0; i < pixels.length; i += 4) features.push((pixels[i] + pixels[i + 1] + pixels[i + 2]) / 765);
  }
  return features;
}

function cropContext() {
  const crop = document.createElement('canvas');
  crop.width = crop.height = 8;
  return crop.getContext('2d', { willReadFrequently: true })!;
}

function observation(landmarks: Landmark[], index: number, imageWidth = width, imageHeight = width) {
  return { landmarks: Float32Array.from(landmarks.slice(0, 468).flatMap(({ x, y, z }) => [x, y, z])),
    width: imageWidth, height: imageHeight, distanceCm, weight: index === 0 ? 1.5 : 1 };
}

function fuseRatio(observations: ReturnType<typeof observation>[]) {
  const fused = fuseShape(observations);
  const widths = measureOverlay(fused.positions).widths;
  const ratio = widths.find(({ id }) => id === 'alar')!.mm / widths.find(({ id }) => id === 'icd')!.mm;
  const endpointIndices = [LM.alaRight, LM.alaLeft, LM.eyeInnerRight, LM.eyeInnerLeft];
  const perView = observations.map((view, index) => {
    const points = view.landmarks;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let landmark = 0; landmark < 468; landmark++) {
      const x = points[landmark * 3] * view.width;
      const y = -points[landmark * 3 + 1] * view.height;
      minX = Math.min(minX, x); maxX = Math.max(maxX, x);
      minY = Math.min(minY, y); maxY = Math.max(maxY, y);
    }
    const faceSpan = Math.max(maxX - minX, maxY - minY, 1);
    const residuals = endpointIndices.flatMap(endpoint => {
      const projected = applySim(fused.alignments[index].sim, fused.positions, endpoint);
      const observedX = points[endpoint * 3] * view.width;
      const observedY = -points[endpoint * 3 + 1] * view.height;
      return [(observedX - projected[0]) / faceSpan * 100,
        (observedY - projected[1]) / faceSpan * 100];
    });
    return { yaw: fused.alignments[index].yawDeg, residuals };
  }).sort((a, b) => a.yaw - b.yaw);
  return {
    ratio,
    yaw: fused.alignments.map(({ yawDeg }) => yawDeg),
    fusionFeatures: [Math.log(Math.max(ratio, 1e-8)), ...perView.flatMap(({ residuals }) => residuals)],
  };
}

function subsetStudy(observations: ReturnType<typeof observation>[], detected: number[]) {
  const full = fuseRatio(observations);
  // Keep oblique views for depth, while reducing the influence of their more foreshortened landmarks.
  const poseWeighted = fuseRatio(observations.map((view, i) => ({
    ...view, weight: Math.max(0.25, Math.cos(full.yaw[i] * Math.PI / 180) ** 2),
  }))).ratio;
  const subsets = [];
  for (let mask = 1; mask < (1 << observations.length) - 1; mask++) {
    const kept = detected.map((_, index) => index).filter(index => mask & (1 << index));
    if (kept.length < 3) continue;
    const subset = fuseRatio(kept.map(index => observations[index]));
    subsets.push({ views: kept.map(index => detected[index]), ratio: subset.ratio,
      yawSpan: Math.max(...kept.map(index => full.yaw[index])) - Math.min(...kept.map(index => full.yaw[index])) });
  }
  const fourView = subsets.filter(subset => subset.views.length === 4);
  const hypotheses = [full.ratio, ...fourView.map(subset => subset.ratio)].sort((a, b) => a - b);
  const midpoint = Math.floor(hypotheses.length / 2);
  const ensemble = (hypotheses[midpoint] + hypotheses[Math.ceil(hypotheses.length / 2) - 1]) / 2;
  return { ratio: full.ratio, detected, yaw: full.yaw, ensemble, poseWeighted, subsets };
}

export async function detectExactRatioFrames(subsets = false) {
  const { rows } = await (await fetch('/__ratio_manifest')).json() as { rows: Capture[] };
  const detector = await createDetector();
  const context = cropContext();
  const output = [];
  for (const { subject } of rows) {
    const observations = [];
    const features = [];
    const missing: number[] = [];
    const sha256 = [];
    const timings = { detectionMs: 0, cropsMs: 0, fusionMs: 0 };
    for (let view = 0; view < 5; view++) {
      const response = await fetch(`/__ratio_frames/${subject}/${view}`);
      if (!response.ok) throw new Error(`Could not load replay frame ${subject}/${view}`);
      const bytes = await response.arrayBuffer();
      const digest = await crypto.subtle.digest('SHA-256', bytes);
      sha256.push(Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join(''));
      const image = await createImageBitmap(new Blob([bytes], { type: 'image/png' }));
      try {
        const started = performance.now();
        const points = detector.detect(image).faceLandmarks[0];
        timings.detectionMs += performance.now() - started;
        if (!points) { missing.push(view); continue; }
        observations.push(observation(points, view, image.width, image.height));
        const cropStarted = performance.now();
        features.push(cropFeatures(image, points, context, image.width, image.height));
        timings.cropsMs += performance.now() - cropStarted;
      } finally {
        image.close();
      }
    }
    if (subsets) {
      const detected = [0, 1, 2, 3, 4].filter(view => !missing.includes(view));
      const study = detected.length >= 4 ? subsetStudy(observations, detected) : null;
      output.push({ subject, sha256, missing, study });
      continue;
    }
    if (missing.length) { output.push({ subject, sha256, missing }); continue; }
    const started = performance.now();
    const { ratio, fusionFeatures } = fuseRatio(observations);
    timings.fusionMs = performance.now() - started;
    output.push({ subject, sha256, ratio, features, fusionFeatures, timings,
      landmarks: observations.map(view => Array.from(view.landmarks)) });
  }
  detector.close();
  const response = await fetch('/__ratio_exact', { method: 'POST', body: JSON.stringify({ rows: output }) });
  if (!response.ok) throw new Error(await response.text());
}

function lights(variants: number, count: number) {
  let seed = 1234567;
  const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  return Array.from({ length: count }, () => Array.from({ length: variants }, () => {
    random();
    const pitch = (random() - 0.5) * 12;
    const tone = Math.floor(random() * tones.length);
    return { pitch, tone, light: [(random() - 0.5) * 1.6, 0.2 + random() * 0.8, 0.6 + random()] as const };
  }));
}

function editWidth(base: Float32Array, amount: number, indices: number[], radius: number) {
  const edited = base.slice();
  for (let i = 0; i < base.length; i += 3) {
    if (ratioPoints.includes(i / 3) && !indices.includes(i / 3)) continue;
    for (const [side, index] of indices.entries()) {
      const j = index * 3;
      const d = Math.hypot(base[i] - base[j], base[i + 1] - base[j + 1], base[i + 2] - base[j + 2]);
      const weight = Math.max(0, 1 - (d / radius) ** 2) ** 2;
      edited[i] += weight * amount * (side === 0 ? -0.5 : 0.5);
    }
  }
  return edited;
}

const configuration = [
  { name: 'base', amount: 0, indices: ratioPoints.slice(0, 2), radius: 1.25, light: false },
  { name: 'nose-narrow', amount: -0.3, indices: ratioPoints.slice(0, 2), radius: 1.25, light: false },
  { name: 'nose-wide', amount: 0.3, indices: ratioPoints.slice(0, 2), radius: 1.25, light: false },
  { name: 'eyes-narrow', amount: -0.3, indices: ratioPoints.slice(2), radius: 0.85, light: false },
  { name: 'eyes-wide', amount: 0.3, indices: ratioPoints.slice(2), radius: 0.85, light: false },
  { name: 'light', amount: 0, indices: ratioPoints.slice(0, 2), radius: 1.25, light: true },
];

export async function renderRatioTrainingData() {
  const status = document.getElementById('out')!;
  const manifest = await (await fetch('/__ratio_manifest')).json() as { rows: Capture[] };
  const cached = await (await fetch('/__ratio_landmarks')).json() as Record<number, number[][]>;
  const all = new Float32Array(await (await fetch('/__ratio_reference')).arrayBuffer());
  const frontalLights = lights(5, all.length / 1404), sideLights = lights(2, all.length / 1404);
  const detector = await createDetector();
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setSize(width, width);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x8a8f95);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x887766, 1));
  const key = new THREE.DirectionalLight(0xffffff, 1.6);
  scene.add(key);
  const camera = new THREE.PerspectiveCamera(45, 1, 5, 200);
  camera.position.set(0, 0, distanceCm);
  camera.lookAt(0, 0, 0);
  const context = cropContext();
  const indices = Array.from(CANONICAL_TRIANGLES);
  const output = [];

  for (const { subject, views, predicted } of manifest.rows) {
    const original = all.slice(subject * 1404, (subject + 1) * 1404);
    const cx = original.filter((_, i) => i % 3 === 0).reduce((a, b) => a + b, 0) / 468;
    const cy = original.filter((_, i) => i % 3 === 1).reduce((a, b) => a + b, 0) / 468;
    const variants = [];
    const images: string[] = [];
    for (const variant of configuration) {
      const positions = editWidth(original, variant.amount, variant.indices, variant.radius);
      const widths = measureOverlay(positions).widths;
      const reference = widths.find(({ id }) => id === 'alar')!.mm / widths.find(({ id }) => id === 'icd')!.mm;
      const observations = [];
      const viewFeatures = [];
      const replayedLandmarks = [];
      for (const [viewIndex, view] of views.entries()) {
        const settings = (viewIndex === 0 ? frontalLights : sideLights)[subject]
          .find(({ pitch, tone }) => pitch === view.pitchDeg && tone === view.toneIndex);
        if (!settings) throw new Error(`Cannot reproduce original render ${subject}/${view.tag}/${view.index}`);
        const a = view.yawDeg * Math.PI / 180, b = view.pitchDeg * Math.PI / 180;
        const rot = new Float32Array(positions.length);
        for (let i = 0; i < positions.length; i += 3) {
          const x = positions[i] - cx, y = positions[i + 1] - cy, z = positions[i + 2];
          const z1 = -Math.sin(a) * x + Math.cos(a) * z;
          rot[i] = Math.cos(a) * x + Math.sin(a) * z;
          rot[i + 1] = Math.cos(b) * y - Math.sin(b) * z1;
          rot[i + 2] = Math.sin(b) * y + Math.cos(b) * z1;
        }
        const color = new Float32Array(1404);
        for (let i = 0; i < 468; i++) color.set(tones[view.toneIndex], i * 3);
        const paint = (vertices: readonly number[], rgb: number[]) => {
          for (const vertex of vertices) color.set(rgb.map((v, channel) => v * tones[view.toneIndex][channel] / tones[0][channel]), vertex * 3);
        };
        paint([...LM.eyeLeft, ...LM.eyeRight], [0.12, 0.08, 0.07]);
        paint([...LM.browLeft, ...LM.browRight], [0.25, 0.16, 0.12]);
        paint(LM.lipsOuter, [0.62, 0.28, 0.33]);
        key.position.set(...settings.light);
        if (variant.light) key.position.x *= -1;
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.BufferAttribute(rot, 3));
        geometry.setAttribute('color', new THREE.BufferAttribute(color, 3));
        geometry.setIndex(indices);
        geometry.computeVertexNormals();
        const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8, metalness: 0, side: THREE.DoubleSide });
        const mesh = new THREE.Mesh(geometry, material);
        scene.add(mesh);
        renderer.render(scene, camera);
        if (variant.name === 'base') images.push(renderer.domElement.toDataURL('image/png').split(',')[1]);
        const detected = detector.detect(renderer.domElement).faceLandmarks[0];
        const frozen = cached[subject][viewIndex];
        const landmarks = variant.name === 'base'
          ? Array.from({ length: 468 }, (_, i) => ({ x: frozen[i * 3], y: frozen[i * 3 + 1], z: frozen[i * 3 + 2] }))
          : detected;
        if (variant.name === 'base') replayedLandmarks.push(detected?.slice(0, 468).flatMap(({ x, y, z }) => [x, y, z]) ?? null);
        scene.remove(mesh);
        geometry.dispose();
        material.dispose();
        if (!landmarks) break;
        viewFeatures.push(cropFeatures(renderer.domElement, landmarks, context));
        observations.push(observation(landmarks, viewIndex));
      }
      if (observations.length !== 5) continue;
      const estimates = measureOverlay(fuseShape(observations).positions).widths;
      variants.push({ name: variant.name, reference, prediction: estimates.find(({ id }) => id === 'alar')!.mm / estimates.find(({ id }) => id === 'icd')!.mm, features: viewFeatures,
        ...(variant.name === 'base' ? { replayedLandmarks } : {}),
      });
    }
    if (images.length === 5) {
      const saved = await fetch(`/__ratio_images/${subject}`, { method: 'POST', body: JSON.stringify(images) });
      if (!saved.ok) throw new Error(await saved.text());
    }
    output.push({ subject, frozenPrediction: predicted.ratio, variants });
    status.textContent = `${output.length} / ${manifest.rows.length} rendered`;
  }
  const response = await fetch('/__ratio_training', { method: 'POST', body: JSON.stringify({ configuration, canonical: Array.from(CANONICAL_POSITIONS), rigid: LM.rigid, ratioPoints, output }) });
  if (!response.ok) throw new Error(await response.text());
  status.textContent = 'RATIO DATA COMPLETE';
}

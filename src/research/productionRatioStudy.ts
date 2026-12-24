import { measureOverlay } from '../analysis/metrics';
import type { CapturedView, ScanResult } from '../core/types';
import { distanceFromTransform, reconstruct, viewQualities } from '../reconstruct/reconstruct';
import { fuseShape } from '../reconstruct/fusion';
import { applySim } from '../reconstruct/align';
import { setAssumedVfovDeg } from '../cameraModel';
import { THIN_PRIOR_DEPTH, thaiProfilePrior } from '../reconstruct/populationPrior';
import { LM } from '../core/landmarks';
import { correctAppNativeRatio } from './appNativeRatioCorrection';
import { detectPhoto } from '../scan/photo';
import { makeScanResult } from '../scan/views';
import { captureAppearanceFeatures, predictPhoneCapture } from './captureAppearance';
import { classifyCaptureViews } from './captureRouter';
import { correctCaptureRoutedRatio } from './captureRoutedRatioCorrection';
import { captureImageCropFeatures } from './captureImageCropFeatures';
import { correctCaptureImageCropRatio } from './captureImageCropCorrection';
import { correctCaptureExpertRatio } from './captureExpertRatioCorrection';

export async function measureProductionScan(scan: ScanResult) {
  // Geometry is calculated before baking. Reduce only the unrelated texture cost.
  const model = await reconstruct(scan, undefined, { textureSize: 64, maxBakeViews: 1, delight: false, sharpen: false });
  const widths = measureOverlay(model.positions).widths;
  const [nose, eyes] = ['alar', 'icd'].map(id => widths.find(width => width.id === id)!.mm);
  const ratio = nose / eyes;
  let fusionFeatures: number[] | undefined;
  if (scan.source === 'scan' && scan.views.length === 5) {
    // Recreate the geometry stage with the same view weighting and profile-prior rule as reconstruct().
    // reconstruct() leaves the accepted FOV in the camera model, which fuseShape uses for iris distance.
    setAssumedVfovDeg(model.stats.cameraVfovDeg);
    const views = scan.views;
    const quality = viewQualities(views);
    const ref = scan.frontalIndex;
    const observations = views.map((view, index) => ({
      landmarks: view.landmarks,
      width: view.frameWidth ?? view.image.width,
      height: view.frameHeight ?? view.image.height,
      weight: quality[index] * (index === ref ? 1.5 : 1),
      distanceCm: distanceFromTransform(view.transform) ?? undefined,
    }));
    const yawSpan = Math.max(...views.map(view => view.yawDeg)) - Math.min(...views.map(view => view.yawDeg));
    const thinProfile = views.length < 3 || yawSpan < 20;
    const fused = fuseShape(observations, {
      perspective: true,
      ...(thinProfile ? { priorShape: thaiProfilePrior(), priorDepth: THIN_PRIOR_DEPTH } : {}),
    });
    const fusedWidths = measureOverlay(fused.positions).widths;
    const fusedRatio = fusedWidths.find(width => width.id === 'alar')!.mm /
      fusedWidths.find(width => width.id === 'icd')!.mm;
    if (Math.abs(fusedRatio - ratio) > 1e-6) {
      throw new Error(`research feature fusion diverged from reconstruct(): ${fusedRatio} vs ${ratio}`);
    }
    const endpoints = [LM.alaRight, LM.alaLeft, LM.eyeInnerRight, LM.eyeInnerLeft];
    const perView = observations.map((view, index) => {
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (let point = 0; point < 468; point++) {
        const x = view.landmarks[point * 3] * view.width;
        const y = -view.landmarks[point * 3 + 1] * view.height;
        minX = Math.min(minX, x); maxX = Math.max(maxX, x);
        minY = Math.min(minY, y); maxY = Math.max(maxY, y);
      }
      const span = Math.max(maxX - minX, maxY - minY, 1);
      const residuals = endpoints.flatMap(point => {
        const projected = applySim(fused.alignments[index].sim, fused.positions, point);
        return [(view.landmarks[point * 3] * view.width - projected[0]) / span * 100,
          (-view.landmarks[point * 3 + 1] * view.height - projected[1]) / span * 100];
      });
      return { yaw: fused.alignments[index].yawDeg, residuals };
    }).sort((a, b) => a.yaw - b.yaw);
    fusionFeatures = [Math.log(Math.max(ratio, 1e-8)), ...perView.flatMap(view => view.residuals)];
  }
  return { ratio, widths: [nose, eyes], angles: model.stats.yawRangeDeg, fusionFeatures,
    ...(fusionFeatures ? { correctedRatio: correctAppNativeRatio(ratio, fusionFeatures) } : {}) };
}

export async function runProductionRatioStudy() {
  const response = await fetch('/__ratio_manifest');
  if (!response.ok) throw new Error('Cannot read the exact-photo manifest');
  const { rows } = await response.json() as { rows: { subject: number }[] };
  const output = [];
  for (const { subject } of rows) {
    const views: CapturedView[] = [];
    const detectedViewYaws: { inputIndex: number; yawDeg: number }[] = [];
    const appearanceImages = [];
    const missing: number[] = [];
    const sha256 = [];
    let front: ScanResult | null = null;
    for (let index = 0; index < 5; index++) {
      const photo = await fetch(`/__ratio_frames/${subject}/${index}`);
      if (!photo.ok) throw new Error(`Cannot read the frozen photo ${subject}/${index}`);
      const bytes = await photo.arrayBuffer();
      const digest = await crypto.subtle.digest('SHA-256', bytes);
      sha256.push(Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join(''));
      const scan = await detectPhoto(new Blob([bytes], { type: 'image/png' }));
      if (index === 0) front = scan;
      if (scan === null) missing.push(index);
      else {
        views.push(scan.views[0]);
        detectedViewYaws.push({ inputIndex: index, yawDeg: scan.views[0].yawDeg });
        appearanceImages.push(scan.views[0].image);
      }
    }
    const estimates: Record<string, Awaited<ReturnType<typeof measureProductionScan>>> = {};
    if (front !== null) estimates['Single upload'] = await measureProductionScan(front);
    if (views.length === 5) {
      estimates['Five views, photo settings'] = await measureProductionScan(makeScanResult(views, 'photo')!);
      estimates['Five views, scan settings'] = await measureProductionScan(makeScanResult(views, 'scan')!);
    }
    const routerScan = views.length === 5 ? makeScanResult(views, 'scan') : null;
    const router = routerScan ? classifyCaptureViews(views, routerScan.frontalIndex) : undefined;
    const appRatio = estimates['Five views, scan settings']?.ratio;
    const routedRatioCandidate = router?.ok && appRatio !== undefined
      ? correctCaptureRoutedRatio(appRatio, router.phoneProbability) : undefined;
    const imageCropFeatures = views.length === 5 ? captureImageCropFeatures(views) : undefined;
    const imageCropRatioCandidate = appRatio !== undefined && imageCropFeatures
      ? correctCaptureImageCropRatio(appRatio, imageCropFeatures) : undefined;
    const appearanceFeatures = router?.ok ? router.features : appearanceImages.length === 5
      ? captureAppearanceFeatures(appearanceImages) : undefined;
    const phoneProbability = appearanceFeatures
      ? router?.ok ? router.phoneProbability : predictPhoneCapture(appearanceFeatures) : undefined;
    const captureExpertCandidate = appRatio !== undefined && imageCropFeatures && phoneProbability !== undefined
      ? correctCaptureExpertRatio(appRatio, imageCropFeatures, phoneProbability) : undefined;
    output.push({ subject, sha256, missing, estimates,
      detectedViewYaws,
      ...(appearanceFeatures ? {
        appearanceFeatures,
        captureDomainPhoneProbability: phoneProbability,
      } : {}),
      ...(routedRatioCandidate ? { routedRatioCandidate } : {}),
      ...(imageCropFeatures ? { imageCropFeatures } : {}),
      ...(imageCropRatioCandidate ? { imageCropRatioCandidate } : {}),
      ...(captureExpertCandidate ? { captureExpertCandidate } : {}),
      ...(router ? { captureRouterSelection: router.ok ? {
        selectedInputIndices: router.views.map((view) => views.indexOf(view)),
        selectedYaws: router.views.map((view) => view.yawDeg),
      } : { reason: router.reason } } : {}),
      fusionFeatures: estimates['Five views, scan settings']?.fusionFeatures });
    const status = document.getElementById('out');
    if (status) status.textContent = `Replayed subject ${subject}`;
  }
  const result = await fetch('/__ratio_exact', { method: 'POST', body: JSON.stringify({ rows: output }) });
  if (!result.ok) throw new Error(await result.text());
}

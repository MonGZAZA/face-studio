import { detectPhoto } from '../scan/photo';
import { makeScanResult } from '../scan/views';
import { classifyCaptureViews } from './captureRouter';
import { measureProductionScan } from './productionRatioStudy';

/** Replay a sequential public head-turn clip through the live-scan selector. */
export async function runLiveVideoSelectionStudy() {
  const manifestResponse = await fetch('/__live_manifest');
  if (!manifestResponse.ok) throw new Error('Cannot read the live-video frame manifest');
  const { frames } = await manifestResponse.json() as { frames: number[] };
  const views = [];
  const sourceFrames = new Map<string, number>();
  const rejectedFrames: number[] = [];
  for (const frame of frames) {
    const response = await fetch(`/__live_frame/${frame}`);
    if (!response.ok) throw new Error(`Cannot read live-video frame ${frame}`);
    const scan = await detectPhoto(new Blob([await response.arrayBuffer()], { type: 'image/png' }));
    if (!scan?.views[0]) { rejectedFrames.push(frame); continue; }
    const view = scan.views[0];
    views.push(view);
    sourceFrames.set(view.id, frame);
  }
  const routed = classifyCaptureViews(views);
  const result = {
    frameCount: frames.length,
    detectedFrameCount: views.length,
    detectedYaws: views.map((view) => ({ frame: sourceFrames.get(view.id), yaw: view.yawDeg })),
    rejectedFrames,
    selection: routed.ok ? {
      phoneProbability: routed.phoneProbability,
      selectedFrames: routed.views.map((view) => sourceFrames.get(view.id)),
      selectedYaws: routed.views.map((view) => view.yawDeg),
    } : { reason: routed.reason },
    estimate: routed.ok
      ? await measureProductionScan(makeScanResult(routed.views, 'scan')!)
      : null,
  };
  const response = await fetch('/__live_result', { method: 'POST', body: JSON.stringify(result) });
  if (!response.ok) throw new Error(await response.text());
}

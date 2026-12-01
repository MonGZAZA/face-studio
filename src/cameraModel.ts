/**
 * The camera the app believes took the picture. MediaPipe assumes a 63 degree vertical field of view; real cameras differ (a wide front
 * camera is 75-90). The scan estimates the real value from the face itself (reconstruct/focal.ts); the app then uses it for distances
 * (from the iris size) and for the live mirror's perspective. Until a trusted estimate exists it stays 63.
 */
export const DEFAULT_VFOV_DEG = 63;
let vfov = DEFAULT_VFOV_DEG;

export function getAssumedVfovDeg(): number { return vfov; }
/** Sets the assumed vertical field of view; ignores values outside what a phone / webcam lens can be. */
export function setAssumedVfovDeg(deg: number | null | undefined): void {
  vfov = typeof deg === 'number' && Number.isFinite(deg) && deg >= 35 && deg <= 110 ? deg : DEFAULT_VFOV_DEG;
}
/** Focal length in pixels of a frame this tall for the assumed field of view. */
export function focalPxForHeight(height: number, deg: number = vfov): number {
  return height / 2 / Math.tan((deg * Math.PI) / 360);
}

/** What the scan learned about the camera, remembered between visits and used again only for the same camera. */
export interface CameraProfile { vfovDeg: number; label: string }
const KEY = 'chom.cameraProfile';
export function loadCameraProfile(storage: { get(key: string): string | null } | null): CameraProfile | null {
  try {
    const v = JSON.parse(storage?.get(KEY) ?? 'null') as CameraProfile | null;
    return v && typeof v.vfovDeg === 'number' && typeof v.label === 'string' && v.vfovDeg >= 35 && v.vfovDeg <= 110 ? v : null;
  } catch { return null; }
}
export function saveCameraProfile(storage: { set(key: string, value: string): void } | null, p: CameraProfile): void {
  try { storage?.set(KEY, JSON.stringify(p)); } catch { /* storage unavailable */ }
}
/** The field of view to use for the camera that is open now: the saved one only when it is the camera the scan was made with. */
export function profileFor(label: string, saved: CameraProfile | null): number {
  return saved && label && saved.label === label ? saved.vfovDeg : DEFAULT_VFOV_DEG;
}

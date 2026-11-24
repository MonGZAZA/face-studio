/** Inline stroke icons (24px grid, currentColor). Hand-drawn to match the CHOM line style. */
import type { SVGProps } from 'react';
import type { FeatureId } from '../core/types';

type P = SVGProps<SVGSVGElement> & { size?: number };

function Svg({ size = 24, children, ...rest }: P) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.7}
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false" {...rest}>
      {children}
    </svg>
  );
}

export const IconBack = (p: P) => <Svg {...p}><path d="M15 5l-7 7 7 7" /></Svg>;
export const IconClose = (p: P) => <Svg {...p}><path d="M6 6l12 12M18 6L6 18" /></Svg>;
export const IconUndo = (p: P) => <Svg {...p}><path d="M9 14L4 9l5-5" /><path d="M4 9h10a6 6 0 010 12h-3" /></Svg>;
export const IconRedo = (p: P) => <Svg {...p}><path d="M15 14l5-5-5-5" /><path d="M20 9H10a6 6 0 000 12h3" /></Svg>;
export const IconReset = (p: P) => <Svg {...p}><path d="M3 12a9 9 0 109-9 9.5 9.5 0 00-6.7 2.8L3 8" /><path d="M3 3v5h5" /></Svg>;
export const IconShare = (p: P) => <Svg {...p}><path d="M12 3v12" /><path d="M7 8l5-5 5 5" /><path d="M5 13v6a2 2 0 002 2h10a2 2 0 002-2v-6" /></Svg>;
export const IconCamera = (p: P) => <Svg {...p}><path d="M4 8h3l2-3h6l2 3h3a1 1 0 011 1v10a1 1 0 01-1 1H4a1 1 0 01-1-1V9a1 1 0 011-1z" /><circle cx="12" cy="13.5" r="3.6" /></Svg>;
export const IconUpload = (p: P) => <Svg {...p}><rect x="3" y="4" width="18" height="16" rx="3" /><circle cx="9" cy="10" r="1.8" /><path d="M21 16l-5-5-8 9" /></Svg>;
export const IconLock = (p: P) => <Svg {...p}><rect x="5" y="11" width="14" height="10" rx="2.5" /><path d="M8 11V8a4 4 0 018 0v3" /></Svg>;
export const IconSparkle = (p: P) => <Svg {...p}><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z" /><path d="M19 16l.7 1.8 1.8.7-1.8.7L19 21l-.7-1.8-1.8-.7 1.8-.7z" /></Svg>;
export const IconWand = (p: P) => <Svg {...p}><path d="M4 20L15 9" /><path d="M14 4v2M19 9h2M17.5 5.5l1.4-1.4M13 9l2 2" /><path d="M19 13v1M10 4h1" /></Svg>;
export const IconBrush = (p: P) => <Svg {...p}><circle cx="12" cy="12" r="7.5" strokeDasharray="2.6 2.4" /><circle cx="12" cy="12" r="2.2" /></Svg>;
export const IconCompare = (p: P) => <Svg {...p}><path d="M12 3v18" /><path d="M8 6H5a1 1 0 00-1 1v10a1 1 0 001 1h3" /><path d="M16 6h3a1 1 0 011 1v10a1 1 0 01-1 1h-3" strokeDasharray="2 2" /></Svg>;
export const IconSplit = (p: P) => <Svg {...p}><rect x="3" y="4" width="18" height="16" rx="3" /><path d="M12 4v16" /><path d="M9 10l-2 2 2 2M15 10l2 2-2 2" /></Svg>;
export const IconCube = (p: P) => <Svg {...p}><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z" /><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5" /></Svg>;
export const IconPhoto = (p: P) => <Svg {...p}><rect x="3" y="5" width="18" height="14" rx="3" /><circle cx="12" cy="11" r="3" /><path d="M7 19c1-2.6 3-4 5-4s4 1.4 5 4" /></Svg>;
export const IconInfo = (p: P) => <Svg {...p}><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 7.6v.2" /></Svg>;
export const IconCheck = (p: P) => <Svg {...p}><path d="M5 12.5l4.5 4.5L19 7.5" /></Svg>;
export const IconLeaf = (p: P) => <Svg {...p}><path d="M5 19c0-8 5-13 14-14-1 9-6 14-14 14z" /><path d="M5 19l7-7" /></Svg>;
export const IconRotate = (p: P) => <Svg {...p}><path d="M4 12a8 8 0 0113.7-5.7L20 8.5" /><path d="M20 4v4.5h-4.5" /><path d="M20 12a8 8 0 01-13.7 5.7L4 15.5" /><path d="M4 20v-4.5h4.5" /></Svg>;

// --- Feature icons ------------------------------------------------------------------------

const FaceIcon = (p: P) => <Svg {...p}><path d="M12 3c4.2 0 7 3.2 7 7.5 0 5-3.4 10.5-7 10.5S5 15.5 5 10.5C5 6.2 7.8 3 12 3z" /><path d="M9.5 15.5c1.4 1 3.6 1 5 0" /></Svg>;
const EyeIcon = (p: P) => <Svg {...p}><path d="M2.5 12S6 6 12 6s9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6z" /><circle cx="12" cy="12" r="2.8" /></Svg>;
const BrowIcon = (p: P) => <Svg {...p}><path d="M3.5 13c2.5-4 7.5-5.5 12-4.2 2 .6 3.6 1.6 5 3" /><path d="M6 17.5c1.6-.9 3.6-1.4 6-1.4" opacity={0.55} /></Svg>;
const NoseIcon = (p: P) => <Svg {...p}><path d="M12 3c-.3 4.5-1.5 8-3.6 10.6-1 1.3-.8 3.4 1 3.9 1 .3 1.8 0 2.6-.7.8.7 1.6 1 2.6.7 1.8-.5 2-2.6 1-3.9" /></Svg>;
const LipsIcon = (p: P) => <Svg {...p}><path d="M2.5 12c2-3 4.2-4.6 6.2-4.6 1.4 0 2.3.9 3.3.9s1.9-.9 3.3-.9c2 0 4.2 1.6 6.2 4.6-2.4 3.6-5.6 5.6-9.5 5.6S4.9 15.6 2.5 12z" /><path d="M2.5 12h19" /></Svg>;
const JawIcon = (p: P) => <Svg {...p}><path d="M4.5 5v5c0 3.4 1.8 6.6 4.4 8.4 1.9 1.3 4.3 1.3 6.2 0 2.6-1.8 4.4-5 4.4-8.4V5" /></Svg>;
const AnalysisIcon = (p: P) => <Svg {...p}><path d="M4 20L20 4" /><path d="M7 17l1.5 1.5M10 14l1.5 1.5M13 11l1.5 1.5M16 8l1.5 1.5" /><circle cx="6" cy="6" r="2" /></Svg>;
const SkinIcon = (p: P) => <Svg {...p}><path d="M12 3.5c3 3.7 6 7 6 10.4a6 6 0 01-12 0c0-3.4 3-6.7 6-10.4z" /><path d="M9.5 14.5a2.6 2.6 0 002.5 2.5" /></Svg>;

export function FeatureIcon({ feature, ...p }: P & { feature: FeatureId | 'looks' | 'analysis' }) {
  switch (feature) {
    case 'face': return <FaceIcon {...p} />;
    case 'eyes': return <EyeIcon {...p} />;
    case 'brows': return <BrowIcon {...p} />;
    case 'nose': return <NoseIcon {...p} />;
    case 'lips': return <LipsIcon {...p} />;
    case 'jaw': return <JawIcon {...p} />;
    case 'skin': return <SkinIcon {...p} />;
    case 'looks': return <IconSparkle {...p} />;
    case 'analysis': return <AnalysisIcon {...p} />;
  }
}

/** CHOM monogram: a stylised face contour in a rose-gold ring. */
export function ChomMark({ size = 56 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden="true">
      <defs>
        <linearGradient id="chomRing" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#ECD2A0" />
          <stop offset="0.55" stopColor="#D2928A" />
          <stop offset="1" stopColor="#AB534A" />
        </linearGradient>
      </defs>
      <circle cx="32" cy="32" r="29" fill="none" stroke="url(#chomRing)" strokeWidth="2.4" />
      <path d="M32 13c8 0 13 6 13 14 0 9.5-6.4 20-13 20s-13-10.5-13-20c0-8 5-14 13-14z" fill="none" stroke="url(#chomRing)" strokeWidth="2.2" />
      <path d="M32 24c-.4 4-1.4 7-3 9 1.6 1.2 4.4 1.2 6 0" fill="none" stroke="#E4BAB5" strokeWidth="1.8" strokeLinecap="round" />
      <path d="M27.5 39.5c2.6 1.6 6.4 1.6 9 0" fill="none" stroke="#E4BAB5" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

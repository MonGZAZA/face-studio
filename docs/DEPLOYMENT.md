# Deploying CHOM Face Studio: hosting, headers and what leaves the device

The app is a static single-page site (`npm run build` -> `dist/`). It has no backend of its own.

## What leaves the device

Measured by reading every network call in `src/` and checking the production bundle (`src/privacy.test.ts` keeps this true):

- **Requests the app makes:** same-origin files only (`/models/*`, `/wasm/*`, `/assets/*`, `/demo/*`), plus Google Fonts (`fonts.googleapis.com`, `fonts.gstatic.com`) for the Mitr and Noto Sans Thai faces.
- **Face data:** camera frames, photos, landmarks and the 3D model stay in the browser (detection runs in WebAssembly / WebGL on the device). The dev-only upload endpoints (`/__dev/*`, used by `npm run dev:phone`) are compiled out of production builds (tested).
- **Analytics:** `track()` keeps coarse events (a choice, a count) in an in-memory buffer of 200. Nothing is sent anywhere unless the host calls `setAnalyticsSink(fn)`; the property names are allow-listed by test (no image, landmark, thumbnail, name, free text).
- **Stored on the device (localStorage):** the language, the consent record (version + timestamp), "tour done", the studio's head / hair view choices, the mask guard flag. No face data.
- **Hand-off to the CHOM website** (`src/chom/bridge.ts`): only after the user agrees in the studio, a `chom:look` message (procedure ids, slider values, a small preview image) is posted with `postMessage` to the configured CHOM origin only (`VITE_CHOM_WEB_ORIGIN`), never to `*`.

## Headers to set on the host

Derived from reading the code and the bundle. **Not tested on a real host**: try them in report-only mode first (`Content-Security-Policy-Report-Only`).

```
Content-Security-Policy:
  default-src 'self';
  script-src 'self' 'wasm-unsafe-eval';
  worker-src 'self' blob:;
  style-src 'self' 'unsafe-inline' https://fonts.googleapis.com;
  font-src https://fonts.gstatic.com;
  img-src 'self' data: blob:;
  media-src 'self' blob:;
  connect-src 'self';
  manifest-src 'self';
  base-uri 'self';
  form-action 'none';
  frame-ancestors 'self' https://<the CHOM website origin>;   # only if it embeds the studio in an iframe on /scan
Permissions-Policy: camera=(self), microphone=(), geolocation=(), payment=()
Referrer-Policy: no-referrer
X-Content-Type-Options: nosniff
```

(`'wasm-unsafe-eval'` is required by MediaPipe's WebAssembly; `'unsafe-inline'` for styles because React sets inline `style` attributes.) If the CHOM website embeds the studio, `Permissions-Policy` on the embedding page must also delegate the camera: `<iframe allow="camera">`.

## Caching and content types

- `/assets/*` (hashed): `Cache-Control: public, max-age=31536000, immutable`.
- `/models/*`, `/wasm/*`: long cache (1 year); they are not hashed, so rename the file or bump the service worker `VERSION` in `public/sw.js` if one is ever replaced.
- `/index.html`, `/sw.js`, `/manifest.webmanifest`: `Cache-Control: no-cache` so a release is picked up.
- `.wasm` must be served as `application/wasm`; `.task` and `.tflite` as `application/octet-stream`.
- Serve over **HTTPS**: the camera and the service worker need a secure context (`localhost` excepted).
- Compression: gzip or brotli for JS / CSS / wasm (the two wasm files are 14.7 MB raw each; a browser fetches one).

## Installing as an app

`public/manifest.webmanifest` + PNG icons (192, 512, 512 maskable, 180 apple-touch) are checked by `src/pwaManifest.test.ts`. The manifest locks `orientation: portrait` (phones); change it if landscape tablets are the main clinic device.

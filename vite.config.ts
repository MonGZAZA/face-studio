import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// `npm run dev:phone` (scripts/dev-phone.mjs) serves HTTPS/1.1 on the LAN so a phone can use its camera.
export default defineConfig(() => ({
  // BASE_PATH=/face-studio/ for GitHub Pages (.github/workflows/pages.yml); '/' everywhere else. Public files go through src/basePath.ts.
  base: process.env.BASE_PATH || '/',
  plugins: [react()],
  server: {
    port: 5173,
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Resource-Policy': 'same-origin',
    },
  },
  preview: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Resource-Policy': 'same-origin',
    },
  },
  build: {
    // The only chunk over 500 kB is three.js itself (~540 kB minified, ~133 kB gzip). It is
    // lazy-loaded with the studio and prefetched on the welcome screen, so it is not a real problem.
    chunkSizeWarningLimit: 600,
    rolldownOptions: {
      output: {
        // three.js gets its own long-cacheable vendor chunk, separate from the studio code.
        codeSplitting: { groups: [{ name: 'three', test: /[\/]node_modules[\/]three[\/]/ }] },
      },
    },
  },
  // Several suites build full reconstructions / skin engines; under a parallel run on a busy machine a
  // single test can exceed vitest's 5 s default without anything being wrong.
  // Timing assertions measure local reconstruction/photometric work. Parallel test files contend for CPU
  // and report false regressions, so the default full run stays serial and reflects per-test latency.
  test: { environment: 'node', include: ['src/**/*.test.ts'], testTimeout: 60_000, hookTimeout: 120_000, maxWorkers: 1 },
}));

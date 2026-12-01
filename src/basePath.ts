/**
 * URL of a file in `public/` under the site's base path: '/' on a root host, '/face-studio/' on GitHub Pages (`vite build --base`).
 * Every public asset (models, wasm, demo faces, the service worker) goes through this, so the app runs from any sub-path.
 */
export function publicUrl(path: string): string {
  const base = import.meta.env?.BASE_URL ?? '/';
  return (base.endsWith('/') ? base : base + '/') + path.replace(/^\/+/, '');
}

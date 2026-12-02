import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import './fonts';
import './styles.css';
import { publicUrl } from './basePath';
import { installChunkReload } from './chunkReload';

installChunkReload();

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

// Offline support (production builds only: the dev server's module graph must not be cached).
if (import.meta.env.PROD && 'serviceWorker' in navigator && window.isSecureContext) {
  const register = () => navigator.serviceWorker.register(publicUrl('sw.js'), { scope: import.meta.env.BASE_URL }).catch((err) => console.warn('Service worker registration failed', err));
  if (document.readyState === 'complete') void register();
  else window.addEventListener('load', () => void register(), { once: true });
}

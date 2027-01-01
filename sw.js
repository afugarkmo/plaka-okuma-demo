const CACHE_NAME = 'kmo-alpr-demo-shell-v5';
const MODEL_CACHE_NAME = 'kmo-alpr-models-v3';

const SHELL_ASSETS = [
  './',
  './index.html',
  './style.css',
  './alpr_engine.js',
  './demo_app.js',
  './manifest.json',
  './icon.svg'
];

self.addEventListener('install', (event) => {
  self.skipWaiting();
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) =>
      Promise.allSettled(
        SHELL_ASSETS.map((u) => cache.add(u).catch((err) => console.warn('SW skip:', u, err)))
      )
    )
  );
});

self.addEventListener('activate', (event) => {
  const keep = [CACHE_NAME, MODEL_CACHE_NAME];
  event.waitUntil(
    caches.keys()
      .then((names) =>
        Promise.all(names.map((n) => (keep.indexOf(n) === -1 ? caches.delete(n) : null)))
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  const url = new URL(event.request.url);

  // Never intercept cross-origin requests (ort WASM, HuggingFace fallback, heic-to CDN)
  if (url.origin !== self.location.origin) return;

  // Let Cache API inside alpr_engine.js manage .onnx files directly (or serve from model cache offline)
  if (url.pathname.endsWith('.onnx')) {
    event.respondWith(
      caches.open(MODEL_CACHE_NAME).then(async (cache) => {
        const hit = await cache.match(event.request);
        if (hit) return hit;
        const resp = await fetch(event.request);
        if (resp && resp.ok) cache.put(event.request, resp.clone()).catch(() => {});
        return resp;
      })
    );
    return;
  }

  // Network-first for HTML/JS/CSS so updates arrive quickly while remaining offline-safe
  if (
    event.request.mode === 'navigate' ||
    url.pathname.endsWith('.html') ||
    url.pathname.endsWith('.js') ||
    url.pathname.endsWith('.css')
  ) {
    event.respondWith(
      fetch(event.request, { cache: 'no-cache' })
        .then((resp) => {
          if (resp && resp.ok) {
            const clone = resp.clone();
            caches.open(CACHE_NAME).then((c) => c.put(event.request, clone)).catch(() => {});
          }
          return resp;
        })
        .catch(() => caches.match(event.request))
    );
    return;
  }

  // Cache-first for static assets
  event.respondWith(
    caches.match(event.request).then((hit) => hit || fetch(event.request))
  );
});

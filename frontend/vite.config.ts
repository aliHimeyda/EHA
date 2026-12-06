/// <reference types="vitest/config" />
import { createReadStream, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath, URL } from 'node:url';
import { defineConfig, loadEnv, searchForWorkspaceRoot, type Plugin } from 'vite';

/** Alperen'in burun deformasyon paketi (bağımsız klasör, kopyalanmadan kullanılır). */
const noseEditorDir = fileURLToPath(new URL('../nose-editor/src/nose', import.meta.url));

/**
 * "Kamerayla çek" için MediaPipe WASM dosyaları. Kopyalanmaz: geliştirmede doğrudan npm paketinden
 * sunulur, üretim derlemesinde `mediapipe/wasm/` altına yazılır. Böylece sürüm paketle aynı kalır
 * ve çevrimdışı demoda hiçbir dosya CDN'den indirilmez. Yüz modeli `public/mediapipe/` içindedir.
 */
function mediapipeWasm(): Plugin {
  const dir = fileURLToPath(new URL('./node_modules/@mediapipe/tasks-vision/wasm', import.meta.url));
  // FilesetResolver yalnızca bu ikisini (SIMD destekli / desteksiz) ister.
  const files = ['vision_wasm_internal.js', 'vision_wasm_internal.wasm', 'vision_wasm_nosimd_internal.js', 'vision_wasm_nosimd_internal.wasm'];
  const type = (name: string) => (name.endsWith('.wasm') ? 'application/wasm' : 'text/javascript');
  let base = '/';
  return {
    name: 'eha-mediapipe-wasm',
    configResolved(resolved) {
      base = resolved.base;
    },
    configureServer(server) {
      server.middlewares.use(`${base}mediapipe/wasm`, (req, res, next) => {
        const name = (req.url ?? '').split('?')[0]!.replace(/^\//, '');
        if (!files.includes(name)) return next();
        res.setHeader('Content-Type', type(name));
        res.setHeader('Cache-Control', 'no-cache');
        createReadStream(join(dir, name)).pipe(res);
      });
    },
    generateBundle() {
      for (const name of files) this.emitFile({ type: 'asset', fileName: `mediapipe/wasm/${name}`, source: readFileSync(join(dir, name)) });
    },
  };
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  // Telefon aynı yerel ağdan Vite sunucusuna bağlanır; API istekleri bu sunucu üzerinden
  // FastAPI'ye aktarılır. Böylece telefonda CORS ayarı gerekmez.
  const apiTarget = env.API_PROXY_TARGET || 'http://127.0.0.1:8000';
  // HTTPS tüneli (ngrok): telefonda kamera yalnızca güvenli bağlantıda açılır. Vite tanımadığı
  // alan adlarını reddeder; ngrok'un alt alan adlarına ve DEV_ALLOWED_HOSTS ile verilenlere izin
  // verilir (baştaki nokta tüm alt alan adlarını kapsar). HMR ayarı gerekmez: istemci sayfanın
  // protokolünü (wss) ve portunu (443) kullanır.
  const allowedHosts = [
    '.ngrok-free.app',
    '.ngrok-free.dev',
    '.ngrok.app',
    '.ngrok.dev',
    '.ngrok.io',
    ...(env.DEV_ALLOWED_HOSTS ?? '')
      .split(',')
      .map((host) => host.trim())
      .filter(Boolean),
  ];

  return {
    plugins: [mediapipeWasm()],
    resolve: {
      alias: {
        '@nose-editor': noseEditorDir,
        '@': fileURLToPath(new URL('./src', import.meta.url)),
      },
    },
    server: {
      host: true,
      port: 5173,
      strictPort: true,
      allowedHosts,
      // Proje kökünün dışındaki nose-editor dosyaları geliştirme sunucusunda da okunabilsin.
      fs: { allow: [searchForWorkspaceRoot(process.cwd()), noseEditorDir] },
      proxy: {
        '/api': {
          target: apiTarget,
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/api/, ''),
          // FastAPI kapalıysa Vite varsayılan olarak 500 döner ve arayüz bunu "üretim hatası" sanar.
          // 502 ile yanıtlayınca istemci doğru şekilde "Sunucuya ulaşılamadı" (NETWORK_ERROR) gösterir.
          configure: (proxy) => {
            proxy.on('error', (_error, _req, res) => {
              if ('writeHead' in res && !res.headersSent && !res.writableEnded) {
                res.writeHead(502, { 'Content-Type': 'text/plain' }).end('API sunucusuna ulaşılamadı');
              }
            });
          },
        },
      },
    },
    build: {
      target: 'es2022',
      chunkSizeWarningLimit: 1200,
    },
    test: {
      include: ['src/**/*.test.ts'],
      environment: 'node',
    },
  };
});

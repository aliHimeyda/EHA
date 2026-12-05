import { fileURLToPath, URL } from 'node:url';
import { defineConfig, loadEnv } from 'vite';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  // Telefon aynı yerel ağdan Vite sunucusuna bağlanır; API istekleri bu sunucu üzerinden
  // FastAPI'ye aktarılır. Böylece telefonda CORS ayarı gerekmez.
  const apiTarget = env.API_PROXY_TARGET || 'http://127.0.0.1:8000';

  return {
    resolve: {
      alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
    },
    server: {
      host: true,
      port: 5173,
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
  };
});

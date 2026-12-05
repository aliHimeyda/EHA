/** Ortam ayarları (.env.example dosyasına bakın). */
const env = import.meta.env;

const trimSlash = (value: string): string => value.replace(/\/+$/, '');

export const config = {
  appTitle: '3B Burun Simülasyonu',
  apiBaseUrl: trimSlash(env.VITE_API_BASE_URL ?? '/api'),
  /**
   * demo: fotoğraflar sunucuya gönderilmez; yükleme animasyonu tam süre oynar ve
   * src/data içindeki örnek model (ya da VITE_SAMPLE_GLB_URL) açılır. api: gerçek backend.
   */
  reconstructionSource: env.VITE_RECONSTRUCTION_SOURCE === 'api' ? 'api' : 'demo',
  sampleGlbUrl: (env.VITE_SAMPLE_GLB_URL as string | undefined)?.trim() || null,
  noseRigUrl: (env.VITE_NOSE_RIG_URL as string | undefined) || '/rig/nose_rig_v1.json',
  enableVideo: env.VITE_ENABLE_VIDEO === 'true',
  samplePhotosBase: (env.VITE_SAMPLE_PHOTOS_BASE as string | undefined) || '/samples/',
  isDev: env.DEV,
} as const;

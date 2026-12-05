/** Ortam ayarları (.env.example dosyasına bakın). */
const env = import.meta.env;

const trimSlash = (value: string): string => value.replace(/\/+$/, '');

export const config = {
  appTitle: '3B Burun Simülasyonu',
  apiBaseUrl: trimSlash(env.VITE_API_BASE_URL ?? '/api'),
  /** Boşsa nose-editor paketindeki rig kullanılır; doluysa önce bu dosya denenir. */
  noseRigUrl: (env.VITE_NOSE_RIG_URL as string | undefined)?.trim() || null,
  enableVideo: env.VITE_ENABLE_VIDEO === 'true',
  samplePhotosBase: (env.VITE_SAMPLE_PHOTOS_BASE as string | undefined) || '/samples/',
  isDev: env.DEV,
} as const;

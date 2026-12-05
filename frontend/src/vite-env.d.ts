/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string;
  readonly VITE_RECONSTRUCTION_SOURCE?: 'demo' | 'api';
  readonly VITE_SAMPLE_GLB_URL?: string;
  readonly VITE_NOSE_RIG_URL?: string;
  readonly VITE_ENABLE_VIDEO?: string;
  readonly VITE_SAMPLE_PHOTOS_BASE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}

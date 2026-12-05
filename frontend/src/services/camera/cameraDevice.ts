import { CAPTURE_CONFIG } from './captureConfig';

export type CameraErrorKind = 'insecure' | 'unsupported' | 'denied' | 'not-found' | 'busy' | 'model' | 'unknown';

export const CAMERA_ERROR_COPY: Record<CameraErrorKind, { title: string; message: string; retry: boolean }> = {
  insecure: {
    title: 'Güvenli bağlantı gerekli',
    message: 'Tarayıcı kamerayı yalnızca HTTPS ya da localhost üzerinden açar.',
    retry: false,
  },
  unsupported: { title: 'Kamera desteklenmiyor', message: 'Bu tarayıcı kameraya erişim sağlamıyor.', retry: false },
  denied: {
    title: 'Kamera izni verilmedi',
    message: 'Adres çubuğundaki kamera simgesinden izin verip yeniden deneyebilirsiniz.',
    retry: true,
  },
  'not-found': { title: 'Kamera bulunamadı', message: 'Bu cihazda kullanılabilir bir kamera yok.', retry: true },
  busy: { title: 'Kamera açılamadı', message: 'Kamera başka bir uygulama tarafından kullanılıyor olabilir.', retry: true },
  model: { title: 'Yüz takibi başlatılamadı', message: 'Yüz takip modeli yüklenemedi.', retry: true },
  unknown: { title: 'Kamera açılamadı', message: 'Beklenmeyen bir sorun oluştu.', retry: true },
};

export class CameraError extends Error {
  constructor(
    readonly kind: CameraErrorKind,
    options?: { cause?: unknown },
  ) {
    super(CAMERA_ERROR_COPY[kind].message, options);
    this.name = 'CameraError';
  }
}

/** Kamera açılmadan önce bilinen engeller (izin istenmez). */
export function cameraPrecheck(): CameraErrorKind | null {
  if (!window.isSecureContext) return 'insecure';
  if (!navigator.mediaDevices?.getUserMedia) return 'unsupported';
  return null;
}

/** Ön kamerayı yalnızca görüntü olarak açar (mikrofon istenmez). */
export async function openCamera(): Promise<MediaStream> {
  const blocked = cameraPrecheck();
  if (blocked) throw new CameraError(blocked);
  try {
    return await navigator.mediaDevices.getUserMedia({ video: { ...CAPTURE_CONFIG.video }, audio: false });
  } catch (error) {
    throw new CameraError(classify(error), { cause: error });
  }
}

function classify(error: unknown): CameraErrorKind {
  const name = error instanceof DOMException || error instanceof Error ? error.name : '';
  switch (name) {
    case 'NotAllowedError':
    case 'SecurityError':
    case 'PermissionDeniedError':
      return 'denied';
    case 'NotFoundError':
    case 'DevicesNotFoundError':
    case 'OverconstrainedError':
      return 'not-found';
    case 'NotSupportedError':
      return 'unsupported';
    case 'NotReadableError':
    case 'TrackStartError':
    case 'AbortError':
      return 'busy';
    default:
      return 'unknown';
  }
}

export function stopStream(stream: MediaStream | null): void {
  stream?.getTracks().forEach((track) => track.stop());
}

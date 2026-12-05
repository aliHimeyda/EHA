import type { ApiErrorEnvelope, CaptureFiles, ErrorCode, ReconstructionResult, SourceSlot } from '@/contracts';
import { config } from '@/config';
import { AppError } from '@/core/errors';
import { uuidV4 } from '@/services/uuid';
import demoGlbUrl from '@/data/95_real_person.glb?url';

export type ReconstructionPhase = 'uploading' | 'processing' | 'downloading';

export interface ReconstructionRequestOptions {
  signal?: AbortSignal;
  onPhase?: (phase: ReconstructionPhase) => void;
  onUploadProgress?: (fraction: number) => void;
}

export interface ReconstructionResponse extends ReconstructionResult {
  /** 'sample': backend yerine örnek GLB (src/data ya da VITE_SAMPLE_GLB_URL) kullanıldı */
  source: 'api' | 'sample';
}

/** Form alanlarının sabit sırası (sözleşme §2). */
const FORM_ORDER: readonly (keyof CaptureFiles)[] = ['front', 'right_45', 'left_45', 'right_90', 'left_90', 'video'];
const ERROR_CODES = new Set<ErrorCode>([
  'MISSING_INPUT', 'INVALID_IMAGE', 'UNSUPPORTED_INPUT', 'FACE_NOT_FOUND', 'WRONG_VIEW',
  'IMAGE_BLURRED', 'INSUFFICIENT_GEOMETRY', 'GPU_UNAVAILABLE', 'BUILD_FAILED',
]);
const SOURCE_SLOTS = new Set<SourceSlot>(['front', 'right_45', 'left_45', 'right_90', 'left_90', 'video']);
/** Yarışma kuralı: bir kişinin modeli en fazla 10 dakikada çıkmalı. */
const REQUEST_TIMEOUT_MS = 10 * 60 * 1000;

/** Sözleşme §6: genel giriş noktası. */
export function requestReconstruction(files: CaptureFiles, signal?: AbortSignal): Promise<ReconstructionResult> {
  return requestReconstructionWithProgress(files, { signal });
}

/** Aynı istek; ilerleme aşamalarını da bildirir (Model hazırlanıyor ekranı için). */
export function requestReconstructionWithProgress(
  files: CaptureFiles,
  options: ReconstructionRequestOptions = {},
): Promise<ReconstructionResponse> {
  if (config.reconstructionSource === 'demo' || config.sampleGlbUrl) {
    return loadSampleReconstruction(config.sampleGlbUrl ?? demoGlbUrl, options);
  }

  const form = new FormData();
  for (const key of FORM_ORDER) {
    const file = files[key];
    if (file) form.append(key, file, file.name); // seçilmemiş isteğe bağlı alan formdan çıkarılır
  }

  return new Promise<ReconstructionResponse>((resolve, reject) => {
    const { signal } = options;
    if (signal?.aborted) {
      reject(new DOMException('İstek iptal edildi.', 'AbortError'));
      return;
    }

    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${config.apiBaseUrl}/reconstructions`);
    xhr.responseType = 'arraybuffer';
    xhr.timeout = REQUEST_TIMEOUT_MS;

    const onAbort = () => xhr.abort();
    signal?.addEventListener('abort', onAbort, { once: true });
    const cleanup = () => signal?.removeEventListener('abort', onAbort);

    options.onPhase?.('uploading');
    xhr.upload.addEventListener('progress', (event) => {
      if (event.lengthComputable) options.onUploadProgress?.(event.loaded / event.total);
    });
    xhr.upload.addEventListener('load', () => options.onPhase?.('processing'));
    xhr.addEventListener('readystatechange', () => {
      if (xhr.readyState === XMLHttpRequest.HEADERS_RECEIVED && xhr.status === 200) options.onPhase?.('downloading');
    });

    xhr.addEventListener('load', () => {
      cleanup();
      const body = xhr.response as ArrayBuffer | null;
      if (xhr.status === 200 && body) {
        const reconstructionId = xhr.getResponseHeader('X-Reconstruction-Id')?.trim().toLowerCase();
        if (!reconstructionId) {
          reject(new AppError({
            code: 'BUILD_FAILED',
            message: 'Sunucu yanıtında X-Reconstruction-Id başlığı yok. CORS ayarında başlık açılmış olmalı.',
            httpStatus: 200,
          }));
          return;
        }
        resolve({ reconstructionId, originalGlb: body, source: 'api' });
        return;
      }
      reject(parseErrorResponse(xhr.status, body));
    });
    xhr.addEventListener('error', () => {
      cleanup();
      reject(new AppError({ code: 'NETWORK_ERROR' }));
    });
    xhr.addEventListener('timeout', () => {
      cleanup();
      reject(new AppError({ code: 'NETWORK_ERROR', message: 'Sunucu 10 dakika içinde yanıt vermedi.' }));
    });
    xhr.addEventListener('abort', () => {
      cleanup();
      reject(new DOMException('İstek iptal edildi.', 'AbortError'));
    });

    xhr.send(form);
  });
}

function parseErrorResponse(status: number, body: ArrayBuffer | null): AppError {
  let envelope: unknown = null;
  try {
    if (body && body.byteLength > 0) envelope = JSON.parse(new TextDecoder().decode(body));
  } catch {
    envelope = null;
  }

  if (isApiErrorEnvelope(envelope)) {
    const { code, message, field, reconstruction_id } = envelope.error;
    return new AppError({ code, message, field, reconstructionId: reconstruction_id, httpStatus: status });
  }

  // Sözleşme dışı yanıt (ör. ters vekil sunucunun 502 sayfası)
  const code: ErrorCode = status === 503 ? 'GPU_UNAVAILABLE' : status === 415 ? 'UNSUPPORTED_INPUT' : 'BUILD_FAILED';
  if (status === 0 || status === 502 || status === 504) return new AppError({ code: 'NETWORK_ERROR', httpStatus: status });
  return new AppError({ code, httpStatus: status });
}

function isApiErrorEnvelope(value: unknown): value is ApiErrorEnvelope {
  if (!value || typeof value !== 'object' || !('error' in value)) return false;
  const error = (value as { error: unknown }).error;
  if (!error || typeof error !== 'object') return false;
  const e = error as Record<string, unknown>;
  return (
    typeof e.code === 'string' &&
    ERROR_CODES.has(e.code as ErrorCode) &&
    typeof e.message === 'string' &&
    (e.field === null || (typeof e.field === 'string' && SOURCE_SLOTS.has(e.field as SourceSlot)))
  );
}

/** Demo modunda her aşamanın ekranda kalma süresi (ms): animasyon baştan sona izlenebilsin. */
const DEMO_PHASE_MS: Record<ReconstructionPhase, number> = { uploading: 1800, processing: 4200, downloading: 2400 };

/** İptal edilebilir bekleme. */
function wait(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new DOMException('İstek iptal edildi.', 'AbortError'));
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('İstek iptal edildi.', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

/**
 * Backend hazır değilken: örnek GLB'yi "üretilmiş model" gibi döndürür.
 * Dosya arka planda hemen indirilir; aşamalar ise gerçek bir üretim gibi sırayla ilerler.
 */
async function loadSampleReconstruction(
  url: string,
  options: ReconstructionRequestOptions,
): Promise<ReconstructionResponse> {
  const { signal } = options;
  const download = (async () => {
    let response: Response;
    try {
      response = await fetch(url, { signal });
    } catch (error) {
      if (signal?.aborted) throw error;
      throw new AppError({ code: 'NETWORK_ERROR', cause: error });
    }
    if (!response.ok) {
      throw new AppError({ code: 'SAMPLE_NOT_FOUND', message: `Örnek GLB bulunamadı: ${url}`, httpStatus: response.status });
    }
    return response.arrayBuffer();
  })();
  // Hata, sırası gelince aşağıda ele alınır; erken reddedilirse "işlenmemiş" uyarısı çıkmasın.
  download.catch(() => undefined);

  options.onPhase?.('uploading');
  await wait(DEMO_PHASE_MS.uploading, signal);
  options.onPhase?.('processing');
  await wait(DEMO_PHASE_MS.processing, signal);
  options.onPhase?.('downloading');
  const [originalGlb] = await Promise.all([download, wait(DEMO_PHASE_MS.downloading, signal)]);
  return { reconstructionId: uuidV4(), originalGlb, source: 'sample' };
}

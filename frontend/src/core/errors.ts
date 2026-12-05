import type { ErrorCode, SourceSlot } from '@/contracts';

/** İstemcinin kendi saptadığı hatalar (API sözlüğüne ek). */
export type ClientErrorCode =
  | 'NETWORK_ERROR'
  | 'MODEL_LOAD_FAILED'
  | 'EDITOR_INIT_FAILED'
  | 'SAMPLE_NOT_FOUND'
  | 'UNEXPECTED';

export type AppErrorCode = ErrorCode | ClientErrorCode;

export interface AppErrorInit {
  code: AppErrorCode;
  message?: string;
  field?: SourceSlot | null;
  reconstructionId?: string | null;
  httpStatus?: number | null;
  cause?: unknown;
}

interface CatalogEntry {
  /** Kart veya kutu başlığı */
  title: string;
  /** Yükleme kartındaki kısa rozet */
  badge: string;
  /** Sunucu mesaj göndermezse kullanılacak Türkçe açıklama */
  message: string;
  /** Aynı fotoğraflarla yeniden denemek anlamlı mı? */
  retryable: boolean;
}

export const ERROR_CATALOG: Record<AppErrorCode, CatalogEntry> = {
  MISSING_INPUT: { title: 'Eksik fotoğraf', badge: 'Eksik', message: 'Bu açı için fotoğraf yüklenmedi.', retryable: false },
  INVALID_IMAGE: { title: 'Fotoğraf açılamadı', badge: 'Geçersiz dosya', message: 'Fotoğraf açılamadı. Başka bir fotoğraf seçin.', retryable: false },
  UNSUPPORTED_INPUT: { title: 'Dosya biçimi desteklenmiyor', badge: 'Desteklenmiyor', message: 'Bu dosya biçimi desteklenmiyor. JPEG veya PNG fotoğraf seçin.', retryable: false },
  FACE_NOT_FOUND: { title: 'Yüz bulunamadı', badge: 'Yüz bulunamadı', message: 'Fotoğrafta yüz bulunamadı. Yüz kadrajın büyük bölümünü kaplamalı.', retryable: false },
  WRONG_VIEW: { title: 'Fotoğraf açısı uygun değil', badge: 'Poz hatası', message: 'Fotoğrafın açısı beklenen pozla uyuşmuyor.', retryable: false },
  IMAGE_BLURRED: { title: 'Fotoğraf bulanık', badge: 'Bulanık', message: 'Fotoğraf bulanık görünüyor. Telefonu sabit tutarak yeniden çekin.', retryable: false },
  INSUFFICIENT_GEOMETRY: { title: 'Yeterli 3B bilgi çıkarılamadı', badge: 'Yetersiz', message: 'Fotoğraflardan yeterli 3B bilgi çıkarılamadı. Eşit ışıkta yeniden çekmeyi deneyin.', retryable: false },
  GPU_UNAVAILABLE: { title: 'GPU kullanılamıyor', badge: 'GPU', message: 'Sunucudaki GPU şu an kullanılamıyor. Biraz sonra tekrar deneyin.', retryable: true },
  BUILD_FAILED: { title: 'Beklenmeyen üretim hatası', badge: 'Hata', message: 'Model oluşturulurken beklenmeyen bir hata oluştu.', retryable: true },
  NETWORK_ERROR: { title: 'Sunucuya ulaşılamadı', badge: 'Bağlantı', message: 'Sunucuya ulaşılamadı. Bilgisayarın ve telefonun aynı ağda olduğunu kontrol edin.', retryable: true },
  MODEL_LOAD_FAILED: { title: '3B model açılamadı', badge: 'Model', message: 'Üretilen 3B model tarayıcıda açılamadı.', retryable: true },
  EDITOR_INIT_FAILED: { title: 'Düzenleme modülü başlatılamadı', badge: 'Editör', message: 'Burun düzenleme modülü bu modelle başlatılamadı.', retryable: false },
  SAMPLE_NOT_FOUND: { title: 'Örnek dosya bulunamadı', badge: 'Örnek', message: 'Örnek dosyalar bulunamadı.', retryable: false },
  UNEXPECTED: { title: 'Beklenmeyen hata', badge: 'Hata', message: 'Beklenmeyen bir hata oluştu.', retryable: true },
};

export class AppError extends Error {
  readonly code: AppErrorCode;
  readonly field: SourceSlot | null;
  readonly reconstructionId: string | null;
  readonly httpStatus: number | null;

  constructor(init: AppErrorInit) {
    super(init.message?.trim() || ERROR_CATALOG[init.code].message, { cause: init.cause });
    this.name = 'AppError';
    this.code = init.code;
    this.field = init.field ?? null;
    this.reconstructionId = init.reconstructionId ?? null;
    this.httpStatus = init.httpStatus ?? null;
  }

  get title(): string {
    return ERROR_CATALOG[this.code].title;
  }

  get badge(): string {
    return ERROR_CATALOG[this.code].badge;
  }

  get retryable(): boolean {
    return ERROR_CATALOG[this.code].retryable;
  }
}

export function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError';
}

import { router } from '@/app/router';
import type { GuidedSlot } from '@/services/camera/captureConfig';

/** Sayfaya geçerken iletilen istek: yalnızca bu alan(lar) yeniden çekilir ("Yeniden çek"). */
let pendingExplicit: readonly GuidedSlot[] | undefined;
/** Kamera sayfası uygulama içinden açıldıysa çıkışta tarayıcı geçmişinde geri gidilir. */
let openedFromApp = false;

/**
 * "Kamerayla çek" sayfasını açar. Kamera izni ve modeller ancak sayfa açılınca istenir.
 * `explicit`: yalnızca bu alan(lar) çekilir.
 */
export function openCameraCapture(explicit?: readonly GuidedSlot[]): void {
  pendingExplicit = explicit?.length ? [...explicit] : undefined;
  openedFromApp = true;
  router.navigate('/camera');
}

/** Sayfa kurulurken bir kez okunur. */
export function takeCameraRequest(): readonly GuidedSlot[] | undefined {
  const explicit = pendingExplicit;
  pendingExplicit = undefined;
  return explicit;
}

/** Yükleme ekranına dön (İptal, Esc, Çekimleri kullan). */
export function leaveCamera(): void {
  if (openedFromApp && history.length > 1) {
    openedFromApp = false;
    history.back();
    return;
  }
  openedFromApp = false;
  router.navigate('/upload', { replace: true });
}

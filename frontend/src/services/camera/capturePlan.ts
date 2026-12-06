import { GUIDED_ORDER, isRequiredSlot, type GuidedSlot } from './captureConfig';
import type { CaptureStage } from './captureGate';

/**
 * Kamera paneli açılırken hangi açıların çekileceği.
 * - `explicit`: kullanıcı belirli bir alanı yeniden çekmek istedi ("Yeniden çek").
 * - Zorunlu açılardan biri eksikse: eksik olan tüm açılar (zorunlu + isteğe bağlı).
 * - Zorunlu üçü doluysa kullanıcıya seçtirilir; eksik isteğe bağlı açılar önceden seçili gelir.
 */
export function initialTargets(
  filled: Record<GuidedSlot, boolean>,
  explicit?: readonly GuidedSlot[],
): { targets: GuidedSlot[]; needsChoice: boolean; suggested: GuidedSlot[] } {
  if (explicit?.length) return { targets: orderSlots(explicit), needsChoice: false, suggested: [] };
  const missing = GUIDED_ORDER.filter((slot) => !filled[slot]);
  if (missing.some(isRequiredSlot)) return { targets: missing, needsChoice: false, suggested: [] };
  return { targets: [], needsChoice: true, suggested: missing };
}

/** Sabit çekim sırası (GUIDED_ORDER): ön → sağ çapraz → sol çapraz → sol profil → sağ profil → alt. */
export function orderSlots(slots: readonly GuidedSlot[]): GuidedSlot[] {
  return GUIDED_ORDER.filter((slot) => slots.includes(slot));
}

/**
 * Sıradaki aşama. Ön bu oturumda çekilmeyecekse çaprazlardan önce nötr bakış ölçülür
 * (`calibrate`); bu ölçüm hiçbir alana yazılmaz. Hepsi bittiyse null.
 */
export function nextStage(targets: readonly GuidedSlot[], captured: ReadonlySet<GuidedSlot>, hasNeutral: boolean): CaptureStage | null {
  const remaining = orderSlots(targets).filter((slot) => !captured.has(slot));
  const next = remaining[0];
  if (!next) return null;
  if (next !== 'front' && !hasNeutral) return 'calibrate';
  return next;
}

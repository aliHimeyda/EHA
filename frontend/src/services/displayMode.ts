/**
 * Görünüm modu: kişinin 3B yüzeyinin hangi taşıyıcıyla gösterileceği. Sunucuya `X-EHA-Display`
 * başlığıyla gider (sözleşme alanı değildir); seçilmemişse sunucunun EHA_DISPLAY ayarı geçerlidir.
 */
export type DisplayMode = 'direct' | 'flame' | 'remesh' | 'ict';

export interface DisplayModeOption {
  value: DisplayMode;
  label: string;
  hint: string;
}

export const DISPLAY_MODES: readonly DisplayModeOption[] = [
  { value: 'direct', label: 'V20.2 yüzeyi', hint: 'Yalnız ölçülen yüzey, köşe rengi (A durumu)' },
  { value: 'flame', label: 'FLAME taşıyıcı', hint: 'Temiz FLAME ağı + FLAME UV dokusu' },
  { value: 'remesh', label: 'Şablonsuz ağ', hint: 'Yüzey yeniden örülür, UV kişi başına (~40 sn ek)' },
  { value: 'ict', label: 'ICT-FaceKit', hint: 'ICT ağı + ICT UV dokusu, en keskin doku' },
];

const STORAGE_KEY = 'eha.displayMode';

export function isDisplayMode(value: unknown): value is DisplayMode {
  return typeof value === 'string' && DISPLAY_MODES.some((m) => m.value === value);
}

/** Son seçilen ya da son üretimde sunucunun kullandığı mod; hiç yoksa null (sunucu ayarı). */
export function getDisplayMode(): DisplayMode | null {
  try {
    const stored = globalThis.localStorage?.getItem(STORAGE_KEY);
    return isDisplayMode(stored) ? stored : null;
  } catch {
    return null;
  }
}

export function setDisplayMode(mode: DisplayMode): void {
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, mode);
  } catch {
    /* gizli sekme / depolama kapalı: seçim yalnız bu istekte geçerli olur */
  }
}

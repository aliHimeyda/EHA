import type { NoseToolId, SourceSlot, StandardView } from '@/contracts';

/** Altı standart görünüm — düğme sırası tasarımdaki gibidir. */
export const VIEW_ORDER: readonly StandardView[] = ['front', 'right_45', 'right_90', 'left_45', 'left_90', 'base'];

export const VIEW_CATALOG: Record<StandardView, { label: string; short: string }> = {
  front: { label: 'Ön (0°)', short: 'Ön' },
  right_45: { label: 'Sağ çapraz (+45°)', short: 'Sağ çapraz' },
  right_90: { label: 'Sağ profil (+90°)', short: 'Sağ profil' },
  left_45: { label: 'Sol çapraz (−45°)', short: 'Sol çapraz' },
  left_90: { label: 'Sol profil (−90°)', short: 'Sol profil' },
  base: { label: 'Alt görünüm', short: 'Alt' },
};

export const FREE_VIEW_LABEL = 'Serbest açı';

export const viewLabel = (view: StandardView | 'free'): string =>
  view === 'free' ? FREE_VIEW_LABEL : VIEW_CATALOG[view].label;

interface SlotCopy {
  title: string;
  mobileTitle: string;
  hint: string;
  mobileHint: string;
  alt: string;
}

export const SLOT_COPY: Record<SourceSlot, SlotCopy> = {
  front: {
    title: 'Ön',
    mobileTitle: 'Ön (0°)',
    hint: 'Zorunlu · Yüz kameraya dönük (0°)',
    mobileHint: 'Yüz kameraya dönük',
    alt: 'Ön açı fotoğraf önizlemesi',
  },
  right_45: {
    title: 'Sağ çapraz (~45°)',
    mobileTitle: 'Sağ çapraz (~45°)',
    hint: 'Zorunlu · Baş sağa ~45° dönük',
    mobileHint: 'Baş sağa ~45° dönük',
    alt: 'Sağ çapraz fotoğraf önizlemesi',
  },
  left_45: {
    title: 'Sol çapraz (~45°)',
    mobileTitle: 'Sol çapraz (~45°)',
    hint: 'Zorunlu · Baş sola ~45° dönük',
    mobileHint: 'Baş sola ~45° dönük',
    alt: 'Sol çapraz fotoğraf önizlemesi',
  },
  right_90: {
    title: 'Sağ profil (+90°)',
    mobileTitle: 'Sağ profil (+90°)',
    hint: 'Burun profilini netleştirir',
    mobileHint: 'Burun profilini netleştirir',
    alt: 'Sağ profil fotoğraf önizlemesi',
  },
  left_90: {
    title: 'Sol profil (−90°)',
    mobileTitle: 'Sol profil (−90°)',
    hint: 'Burun profilini netleştirir',
    mobileHint: 'Burun profilini netleştirir',
    alt: 'Sol profil fotoğraf önizlemesi',
  },
  base: {
    title: 'Basal (burun tabanı)',
    mobileTitle: 'Basal (burun tabanı)',
    hint: 'Baş iyice geride, burun ucu kaş hizasında; iki delik ve aradaki köprü net görünür',
    mobileHint: 'Burun ucu kaş hizasında, iki delik görünür',
    alt: 'Basal fotoğraf önizlemesi',
  },
  video: {
    title: 'Kısa video (5–10 sn)',
    mobileTitle: 'Kısa video (5–10 sn)',
    hint: 'Sağdan sola yavaş dönüş',
    mobileHint: 'Sağdan sola yavaş dönüş',
    alt: 'Kısa video',
  },
};

/** Arayüze özgü araç bilgileri (etiket, birim, aralık TOOL_SPECS'ten gelir). */
export const TOOL_UI: Record<NoseToolId, { short: string; step: number }> = {
  dorsal_hump: { short: 'Kemer', step: 0.5 },
  tip_projection: { short: 'Uç çıkıklığı', step: 0.5 },
  tip_rotation: { short: 'Uç kalkıklığı', step: 1 },
  tip_width: { short: 'Uç genişliği', step: 0.5 },
  alar_base_width: { short: 'Kanat tabanı', step: 0.5 },
  bridge_width: { short: 'Sırt genişliği', step: 0.5 },
};

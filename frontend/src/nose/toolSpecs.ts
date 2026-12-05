import type { NoseParameters, NoseToolId, ToolSpec } from '@/contracts';

/**
 * Tek konfigürasyon kaynağı (sözleşme §5). Sahibi Alperen'dir; sıra sabit dışa aktarma sırasıdır.
 * Arayüz kaydırıcıları, etiketleri, birimleri ve otomatik kamerayı yalnızca buradan üretir.
 */
export const TOOL_SPECS: readonly ToolSpec[] = Object.freeze([
  { id: 'dorsal_hump', label: 'Burun sırtı kemeri', unit: 'mm', min: -4, max: 2, defaultView: 'right_90' },
  { id: 'tip_projection', label: 'Burun ucu çıkıklığı', unit: 'mm', min: -4, max: 4, defaultView: 'right_90' },
  { id: 'tip_rotation', label: 'Burun ucu kalkıklığı', unit: 'deg', min: -15, max: 15, defaultView: 'right_90' },
  { id: 'tip_width', label: 'Burun ucu genişliği', unit: 'mm', min: -3, max: 1, defaultView: 'front' },
  { id: 'alar_base_width', label: 'Kanat tabanı genişliği', unit: 'mm', min: -4, max: 2, defaultView: 'base' },
  { id: 'bridge_width', label: 'Burun sırtı genişliği', unit: 'mm', min: -2, max: 2, defaultView: 'front' },
] satisfies ToolSpec[]);

export const ZERO_PARAMETERS: Readonly<NoseParameters> = Object.freeze({
  dorsal_hump: 0,
  tip_projection: 0,
  tip_rotation: 0,
  tip_width: 0,
  alar_base_width: 0,
  bridge_width: 0,
});

export const NOSE_TOOL_IDS: readonly NoseToolId[] = TOOL_SPECS.map((spec) => spec.id);

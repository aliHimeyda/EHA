import type { NoseParameters, NoseToolId, ToolSpec } from '@/contracts';
import { TOOL_IDS, TOOL_SPECS as NOSE_TOOL_SPECS, ZERO_PARAMETERS as NOSE_ZERO_PARAMETERS } from '@nose-editor/index';

/**
 * Tek konfigürasyon kaynağı (sözleşme §5): Alperen'in nose-editor paketi.
 * Arayüz kaydırıcıları, etiketleri, birimleri ve otomatik kamerayı yalnızca buradan üretir.
 */
export const TOOL_SPECS: readonly ToolSpec[] = NOSE_TOOL_SPECS;

export const ZERO_PARAMETERS: Readonly<NoseParameters> = NOSE_ZERO_PARAMETERS;

export const NOSE_TOOL_IDS: readonly NoseToolId[] = TOOL_IDS;

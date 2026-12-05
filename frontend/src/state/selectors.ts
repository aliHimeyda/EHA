import type { NoseParameters, NoseToolId, ToolSpec } from '@/contracts';
import { REQUIRED_PHOTO_SLOTS } from '@/contracts';
import { TOOL_SPECS } from '@/nose';
import type { AppState } from './appState';

export const readyRequiredCount = (s: AppState): number =>
  REQUIRED_PHOTO_SLOTS.filter((slot) => s.capture[slot].status === 'ready').length;

export const canStartReconstruction = (s: AppState): boolean =>
  readyRequiredCount(s) === REQUIRED_PHOTO_SLOTS.length &&
  !Object.values(s.capture).some((slot) => slot.status === 'preparing' || slot.status === 'error') &&
  s.reconstruction.status !== 'running';

export const toolSpec = (id: NoseToolId): ToolSpec => TOOL_SPECS.find((spec) => spec.id === id)!;

/** Sıfırdan farklı araçlar, tablo sırasıyla. */
export const changedTools = (parameters: NoseParameters): ToolSpec[] =>
  TOOL_SPECS.filter((spec) => parameters[spec.id] !== 0);

/** Özet gösterilecek araç: seçili araç değişmişse o, değilse ilk değişen araç. */
export const primaryChangedTool = (s: AppState): ToolSpec | null => {
  const changed = changedTools(s.editor.parameters);
  return changed.find((spec) => spec.id === s.editor.activeTool) ?? changed[0] ?? null;
};

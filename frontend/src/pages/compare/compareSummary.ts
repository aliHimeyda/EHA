import type { AppState } from '@/state/appState';
import { changedTools, primaryChangedTool } from '@/state/selectors';
import { formatToolValue } from '@/shared/format';

/** Başlık rozeti, panel etiketleri ve perde etiketi için ortak metinler. */
export function compareSummary(state: AppState) {
  const count = changedTools(state.editor.parameters).length;
  const primary = primaryChangedTool(state);
  const value = primary ? formatToolValue(state.editor.parameters[primary.id], primary.unit) : null;

  if (count === 0) {
    return { header: 'Değişiklik yok', compact: 'Değişiklik yok', before: 'Orijinal', after: 'Değişiklik yok', afterLabel: 'Sonrası' };
  }
  if (count === 1 && primary && value) {
    return {
      header: `${primary.label}: ${value}`,
      compact: value,
      before: formatToolValue(0, primary.unit),
      after: value,
      afterLabel: `Sonrası (${value})`,
    };
  }
  return { header: `${count} değişiklik`, compact: `${count} değişiklik`, before: 'Orijinal', after: `${count} değişiklik`, afterLabel: 'Sonrası' };
}

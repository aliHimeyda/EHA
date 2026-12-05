import type { ToolSpec, Unit } from '@/contracts';

const MINUS = '−';

const sign = (value: number): string => (value > 0 ? '+' : value < 0 ? MINUS : '');

/** "+2,0 mm", "−4,5 mm", "0,0 mm", "+5°" */
export function formatToolValue(value: number, unit: Unit): string {
  const abs = Math.abs(value);
  if (unit === 'deg') return `${sign(value)}${abs.toFixed(0)}°`;
  return `${sign(value)}${abs.toFixed(1).replace('.', ',')} mm`;
}

/** Kaydırıcı uç etiketleri: "−4 mm", "+2 mm", "−15°" */
export function formatBound(value: number, unit: Unit): string {
  const text = `${sign(value)}${String(Math.abs(value)).replace('.', ',')}`;
  return unit === 'deg' ? `${text}°` : `${text} mm`;
}

export const zeroLabel = (unit: Unit): string => (unit === 'deg' ? '0°' : '0');

/** Sıfır çizgisinin kaydırıcı üzerindeki yüzde konumu. */
export const zeroTickPercent = (spec: ToolSpec): number => ((0 - spec.min) / (spec.max - spec.min)) * 100;

/** 84 sn → "01:24" */
export function formatElapsed(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  return `${String(Math.floor(total / 60)).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`;
}

/** 14 900 000 → "14,2 MB" */
export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KB', 'MB', 'GB'];
  let value = bytes / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return `${value.toFixed(1).replace('.', ',')} ${units[unit]}`;
}

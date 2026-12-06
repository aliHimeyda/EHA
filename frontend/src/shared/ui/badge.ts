import { h, cx } from '@/core/dom';

export type BadgeTone = 'success' | 'error' | 'neutral' | 'secondary' | 'primary' | 'studio' | 'studio-accent';

const TONES: Record<BadgeTone, string> = {
  success: 'bg-success-container text-on-success-container',
  error: 'bg-light-error-container text-light-on-error-container',
  neutral: 'bg-light-surface-container text-light-on-surface-variant',
  secondary: 'bg-light-secondary-container text-light-on-secondary-container',
  primary: 'bg-light-primary text-light-on-primary',
  /** Gece stüdyosu: sakin durum ve vurgulu (değişmiş, seçili) durum. */
  studio: 'bg-white/[0.05] text-studio-muted ring-1 ring-inset ring-white/[0.08]',
  'studio-accent': 'bg-stage-accent/[0.12] text-stage-accent ring-1 ring-inset ring-stage-accent/30',
};

/** Durum noktası rengi: metnin yanında rengi tek başına bırakmayan ikinci işaret. */
const DOTS: Record<BadgeTone, string> = {
  success: 'bg-success',
  error: 'bg-light-error',
  neutral: 'bg-light-outline',
  secondary: 'bg-light-primary',
  primary: 'bg-light-on-primary',
  studio: 'bg-studio-faint',
  'studio-accent': 'bg-stage-accent',
};

export const badgeClass = (tone: BadgeTone, extra = 'px-2 py-0.5 rounded-full font-label text-label-md'): string =>
  cx('inline-flex items-center gap-1.5 whitespace-nowrap transition-colors duration-state-change', extra, TONES[tone]);

/** Yuvarlak durum rozeti ("Hazır", "Poz hatası", "1 değişiklik"…). `dot`: başta küçük durum noktası. */
export function badge(text: string, tone: BadgeTone, extra?: string, options: { dot?: boolean } = {}): HTMLSpanElement {
  const el = h('span', { class: badgeClass(tone, extra) });
  if (options.dot) el.appendChild(h('span', { class: cx('w-1.5 h-1.5 rounded-full shrink-0', DOTS[tone]), 'aria-hidden': 'true' }));
  el.appendChild(document.createTextNode(text));
  return el;
}

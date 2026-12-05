import { h, svg, icon } from '@/core/dom';

export type ScannerState = 'running' | 'ready' | 'error';

/**
 * İşlem ekranının odak görseli: kafa taslağının üzerinde gezinen tarama çizgisi ve
 * çevresinde dönen yörünge. Hazır olunca yeşil onaya, hata olunca sarsılan uyarıya döner.
 */
export function headScanner(state: ScannerState): HTMLElement {
  if (state === 'error') {
    return h(
      'div',
      { class: 'w-20 h-20 rounded-full bg-light-error-container text-light-error flex items-center justify-center animate-shake', 'aria-hidden': 'true' },
      icon('priority_high', 'text-[36px]'),
    );
  }
  if (state === 'ready') {
    return h(
      'div',
      { class: 'w-20 h-20 rounded-full bg-success-container text-success flex items-center justify-center animate-pop-in', 'aria-hidden': 'true' },
      icon('check', 'text-[38px]'),
    );
  }

  const root = svg('svg', { viewBox: '0 0 96 96', class: 'w-24 h-24 overflow-visible', 'aria-hidden': 'true', fill: 'none' });
  root.append(
    svg('circle', { cx: 48, cy: 48, r: 44, stroke: 'currentColor', class: 'text-light-surface-container-highest', 'stroke-width': 2 }),
    // Dönen yörünge yayı
    svg(
      'g',
      { class: '[transform-box:fill-box] origin-center animate-[spin_2.2s_linear_infinite] text-light-primary' },
      svg('circle', { cx: 48, cy: 48, r: 44, stroke: 'currentColor', 'stroke-width': 2.5, 'stroke-linecap': 'round', 'stroke-dasharray': '46 230' }),
    ),
    svg(
      'g',
      { class: '[transform-box:fill-box] origin-center animate-[spin_3.4s_linear_infinite_reverse] text-light-secondary' },
      svg('circle', { cx: 48, cy: 48, r: 36, stroke: 'currentColor', 'stroke-width': 1.25, 'stroke-dasharray': '2 6', opacity: 0.6 }),
    ),
    // Kafa taslağı
    svg(
      'g',
      { stroke: 'currentColor', 'stroke-width': 1.75, 'stroke-linecap': 'round', class: 'text-light-on-surface-variant' },
      svg('ellipse', { cx: 48, cy: 44, rx: 15, ry: 19 }),
      svg('path', { d: 'M48 40 L48 50 M45 50 L51 50' }),
      svg('path', { d: 'M34 72 C34 63, 62 63, 62 72' }),
    ),
    svg('circle', { cx: 42, cy: 40, r: 1.4, fill: 'currentColor', class: 'text-light-on-surface-variant' }),
    svg('circle', { cx: 54, cy: 40, r: 1.4, fill: 'currentColor', class: 'text-light-on-surface-variant' }),
  );

  // Tarama çizgisi (SVG üstünde HTML katmanı: gradyan + yumuşak parıltı)
  return h(
    'div',
    { class: 'relative w-24 h-24 text-light-primary' },
    root,
    h(
      'div',
      { class: 'absolute left-1/2 top-1/2 -translate-x-1/2 -mt-1 w-12 pointer-events-none', 'aria-hidden': 'true' },
      h('div', { class: 'scan-line h-[3px] rounded-full bg-gradient-to-r from-transparent via-light-primary to-transparent shadow-[0_0_12px_2px_rgb(14_90_107/0.35)]' }),
    ),
  );
}

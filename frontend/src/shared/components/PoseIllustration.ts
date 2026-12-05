import type { PhotoSlot } from '@/contracts';
import { svg } from '@/core/dom';

/** Yön oku rengi: kapsayıcıda --pose-accent ile değiştirilebilir (koyu stüdyoda açık petrol). */

/** Çekim için sade örnek poz çizimi (yükleme ekranı). Sol çapraz, sağın aynasıdır. */
export function poseIllustration(slot: PhotoSlot, size: 'lg' | 'sm'): SVGSVGElement {
  const large = size === 'lg';
  const viewBox = large ? '0 0 120 140' : '0 0 80 100';
  const width = large ? 120 : 80;
  const className = large ? 'w-24 h-28 text-light-on-surface-variant' : 'w-12 h-14 text-light-on-surface-variant';

  const root = svg('svg', {
    viewBox,
    class: className,
    fill: 'none',
    stroke: 'currentColor',
    'stroke-width': 1.5,
    'aria-hidden': 'true',
  });

  const parts = slot === 'front' ? frontParts(large) : slot === 'base' ? baseParts(large) : turnedParts(large);
  if (slot === 'left_45' || slot === 'left_90') {
    root.appendChild(svg('g', { transform: `translate(${width} 0) scale(-1 1)` }, parts));
  } else {
    parts.forEach((part) => root.appendChild(part));
  }
  return root;
}

function frontParts(large: boolean): SVGElement[] {
  if (large) {
    return [
      svg('ellipse', { cx: 60, cy: 64, rx: 30, ry: 40 }),
      svg('path', { d: 'M60 52 L60 72 M54 72 L66 72', 'stroke-linecap': 'round' }),
      svg('circle', { cx: 48, cy: 54, r: 2, fill: 'currentColor' }),
      svg('circle', { cx: 72, cy: 54, r: 2, fill: 'currentColor' }),
      svg('path', { d: 'M38 124 C38 106, 82 106, 82 124', 'stroke-linecap': 'round' }),
    ];
  }
  return [
    svg('ellipse', { cx: 40, cy: 46, rx: 20, ry: 26 }),
    svg('path', { d: 'M40 40 L40 52 M36 52 L44 52', 'stroke-linecap': 'round' }),
    svg('circle', { cx: 32, cy: 40, r: 1.5, fill: 'currentColor' }),
    svg('circle', { cx: 48, cy: 40, r: 1.5, fill: 'currentColor' }),
  ];
}

function turnedParts(large: boolean): SVGElement[] {
  if (large) {
    return [
      svg('ellipse', { cx: 62, cy: 64, rx: 30, ry: 40 }),
      svg('path', { d: 'M74 52 L88 68 L74 74', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }),
      svg('circle', { cx: 72, cy: 54, r: 2.5, fill: 'currentColor' }),
      svg('path', { d: 'M40 124 C40 106, 84 106, 84 124', 'stroke-linecap': 'round' }),
      svg('path', { d: 'M94 36 L108 36 M103 31 L108 36 L103 41', style: 'stroke: var(--pose-accent, #0E5A6B)', 'stroke-width': 2.2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }),
    ];
  }
  return [
    svg('ellipse', { cx: 42, cy: 46, rx: 20, ry: 26 }),
    svg('path', { d: 'M50 38 L60 48 L50 54', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }),
    svg('path', { d: 'M62 24 L74 24 M70 20 L74 24 L70 28', style: 'stroke: var(--pose-accent, #0E5A6B)', 'stroke-width': 2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }),
  ];
}

/** Alt açı: baş geriye yatık, çene yukarıda; burun deliklerinin görüldüğü bakış. */
function baseParts(large: boolean): SVGElement[] {
  if (large) {
    return [
      svg('ellipse', { cx: 60, cy: 70, rx: 30, ry: 34 }),
      svg('path', { d: 'M52 66 Q60 56 68 66 Q60 72 52 66 Z', 'stroke-linejoin': 'round' }),
      svg('circle', { cx: 56.5, cy: 66, r: 1.6, fill: 'currentColor' }),
      svg('circle', { cx: 63.5, cy: 66, r: 1.6, fill: 'currentColor' }),
      svg('path', { d: 'M48 86 Q60 94 72 86', 'stroke-linecap': 'round' }),
      svg('path', { d: 'M38 124 C38 108, 82 108, 82 124', 'stroke-linecap': 'round' }),
      svg('path', { d: 'M60 30 L60 14 M55 19 L60 14 L65 19', style: 'stroke: var(--pose-accent, #0E5A6B)', 'stroke-width': 2.2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }),
    ];
  }
  return [
    svg('ellipse', { cx: 40, cy: 52, rx: 20, ry: 22 }),
    svg('path', { d: 'M34 49 Q40 42 46 49 Q40 53 34 49 Z', 'stroke-linejoin': 'round' }),
    svg('path', { d: 'M32 62 Q40 67 48 62', 'stroke-linecap': 'round' }),
    svg('path', { d: 'M40 24 L40 12 M36 16 L40 12 L44 16', style: 'stroke: var(--pose-accent, #0E5A6B)', 'stroke-width': 2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }),
  ];
}

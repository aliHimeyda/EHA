import { h, cx } from '@/core/dom';
import { prefersReducedMotion } from '@/core/breakpoint';

/** İmlecin çevresinde belirginleşen noktaların yarıçapı (px). */
const LIT_RADIUS = 100;

export interface AmbientBackdropOptions {
  /** Açık ekranlar ya da koyu 3B sahne. */
  tone?: 'light' | 'dark';
  /**
   * fixed: tüm pencereyi kaplar (açık sayfalar).
   * absolute: en yakın konumlu üst öğeyi kaplar; üst öğe `isolate` olmalı.
   */
  placement?: 'fixed' | 'absolute';
}

/**
 * Arka plan: minicik gri noktalardan oluşan ızgara ve noktaların arkasında imleci
 * yumuşakça izleyen ışık dairesi. İmlecin hemen çevresindeki noktalar belirginleşir.
 * Etkileşimi engellemez; az hareket tercihinde ışık gecikmesiz konumlanır.
 */
export function ambientBackdrop(options: AmbientBackdropOptions = {}): HTMLElement {
  const { tone = 'light', placement = 'fixed' } = options;

  const glow = h('div', { class: 'dot-field__glow' });
  const lit = h('div', { class: 'dot-field__lit' });
  const root = h(
    'div',
    {
      class: cx('dot-field inset-0 -z-10 overflow-hidden pointer-events-none', placement === 'fixed' ? 'fixed' : 'absolute', `dot-field--${tone}`),
      'aria-hidden': 'true',
    },
    glow,
    h('div', { class: 'dot-field__dots' }),
    lit,
  );

  const reduced = prefersReducedMotion();
  let target: { x: number; y: number } | null = null;
  let current: { x: number; y: number } | null = null;
  let frame = 0;

  const paint = (x: number, y: number): void => {
    glow.style.transform = `translate3d(${x}px, ${y}px, 0)`;
    // Parlak noktalar alttaki ızgarayla tam üst üste gelsin diye desen kökün başlangıcına hizalanır.
    const ox = Math.round(x - LIT_RADIUS);
    const oy = Math.round(y - LIT_RADIUS);
    lit.style.transform = `translate3d(${ox}px, ${oy}px, 0)`;
    lit.style.backgroundPosition = `${-ox}px ${-oy}px`;
  };

  const step = (): void => {
    frame = 0;
    if (!root.isConnected || !target) return;
    if (!current || reduced) current = { ...target };
    else {
      current.x += (target.x - current.x) * 0.14;
      current.y += (target.y - current.y) * 0.14;
    }
    paint(current.x, current.y);
    if (Math.abs(target.x - current.x) > 0.3 || Math.abs(target.y - current.y) > 0.3) frame = requestAnimationFrame(step);
  };

  const onMove = (event: PointerEvent): void => {
    if (!root.isConnected) {
      // Sayfa değiştiyse dinleyici kendini kaldırır.
      window.removeEventListener('pointermove', onMove);
      document.documentElement.removeEventListener('pointerleave', onLeave);
      return;
    }
    const rect = root.getBoundingClientRect();
    target = { x: event.clientX - rect.left, y: event.clientY - rect.top };
    root.classList.add('is-tracking');
    if (!frame) frame = requestAnimationFrame(step);
  };
  function onLeave(): void {
    root.classList.remove('is-tracking');
  }

  window.addEventListener('pointermove', onMove, { passive: true });
  document.documentElement.addEventListener('pointerleave', onLeave);

  // İmleç gelmeden önce ışık üst orta bölgede dinlenir.
  requestAnimationFrame(() => {
    if (!root.isConnected || target) return;
    const rect = root.getBoundingClientRect();
    current = { x: rect.width / 2, y: rect.height * 0.32 };
    paint(current.x, current.y);
  });

  return root;
}

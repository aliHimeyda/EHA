import { h } from '@/core/dom';

/**
 * Bölümlü seçicide (görünüm, karşılaştırma biçimi) seçili öğenin arkasında kayan gösterge.
 * Seçim değişince gösterge yeni öğeye kayar; kap boyutu değişince (yazı tipi yüklenmesi,
 * pencere boyutu) yeniden hizalanır. Kap `relative` olmalıdır.
 */
export function slidingIndicator(container: HTMLElement, className: string): { move: (target: HTMLElement | null) => void; dispose: () => void } {
  const indicator = h('span', {
    class: `absolute top-0 left-0 pointer-events-none ${className}`,
    'aria-hidden': 'true',
    style: { opacity: '0' },
  });
  container.prepend(indicator);
  let target: HTMLElement | null = null;
  let placed = false;

  const place = (animate: boolean) => {
    if (!target || !target.isConnected || target.offsetWidth === 0) {
      indicator.style.opacity = '0';
      return;
    }
    indicator.style.transition = animate && placed
      ? 'transform 280ms cubic-bezier(0.16, 1, 0.3, 1), width 280ms cubic-bezier(0.16, 1, 0.3, 1), height 280ms cubic-bezier(0.16, 1, 0.3, 1), opacity 140ms ease-out'
      : 'none';
    indicator.style.width = `${target.offsetWidth}px`;
    indicator.style.height = `${target.offsetHeight}px`;
    indicator.style.transform = `translate(${target.offsetLeft}px, ${target.offsetTop}px)`;
    indicator.style.opacity = '1';
    placed = true;
  };

  const observer = new ResizeObserver(() => place(false));
  observer.observe(container);

  return {
    move(next) {
      target = next;
      // İlk yerleşim, düğmeler DOM'a takıldıktan sonra bir karede yapılır.
      if (!placed) requestAnimationFrame(() => place(false));
      else place(true);
    },
    dispose: () => observer.disconnect(),
  };
}

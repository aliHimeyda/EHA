import type { CompareMode } from '@/contracts';
import { Component } from '@/core/component';
import { h, icon, cx } from '@/core/dom';
import { compareActions } from '@/state/actions';
import { appStore } from '@/state/appState';
import { viewLabel } from '@/shared/catalog';
import { ViewportHost, linkViewports } from '@/shared/components/ViewportHost';
import { compareSummary } from './compareSummary';
import { prefersReducedMotion } from '@/core/breakpoint';

/** Ayırıcı tanıtım hareketi oturum başına bir kez oynar. */
let wipeIntroPlayed = false;

type Layout = 'desktop' | 'mobile';

/**
 * Öncesi/sonrası sahnesi (F8, F9). İki kip de aynı kamerayı, ışığı ve yakınlığı kullanır:
 *  - yan yana: iki görünüm, kameraları birbirine bağlı
 *  - perdeli: tek görünüm, ayırıcının solunda öncesi, sağında sonrası
 */
export class CompareStage extends Component<{ mode: CompareMode; layout: Layout }> {
  protected render(): HTMLElement {
    return this.props.mode === 'wipe' ? this.renderWipe() : this.renderSideBySide();
  }

  // ------------------------------------------------------------ Yan yana

  private renderSideBySide(): HTMLElement {
    const mobile = this.props.layout === 'mobile';
    const before = this.child(new ViewportHost({ mode: 'original', className: 'absolute inset-0' }));
    const after = this.child(new ViewportHost({ mode: 'edited', className: 'absolute inset-0' }));
    before.whenReady((a) => after.whenReady((b) => this.own(linkViewports(a, b))));

    const beforeValue = h('span', { class: 'font-mono text-mono-sm tabular-nums text-studio-faint' });
    const afterValue = h('span', { class: 'font-mono text-mono-sm tabular-nums text-stage-accent' });
    const afterMobileLabel = h('span', { class: 'font-label text-label-md font-semibold text-stage-accent truncate' });
    this.own(
      appStore.select(
        (s) => compareSummary(s),
        (summary) => {
          beforeValue.textContent = summary.before;
          afterValue.textContent = summary.after;
          afterMobileLabel.textContent = summary.afterLabel;
        },
        { equals: (a, b) => a.after === b.after && a.before === b.before && a.afterLabel === b.afterLabel },
      ),
    );

    if (mobile) {
      return h(
        'section',
        { 'aria-label': 'Yan yana karşılaştırma', class: 'flex-1 grid grid-cols-2 gap-3 items-center' },
        h(
          'figure',
          { class: 'flex flex-col gap-2 animate-slide-in-left' },
          plate(before.element, false, 'rounded-xl'),
          h('figcaption', { class: 'px-0.5 font-label text-label-md font-semibold text-studio-text' }, 'Öncesi'),
        ),
        h(
          'figure',
          { class: 'flex flex-col gap-2 min-w-0 animate-slide-in-right [animation-delay:60ms]' },
          plate(after.element, true, 'rounded-xl'),
          h('figcaption', { class: 'px-0.5 flex min-w-0' }, afterMobileLabel),
        ),
      );
    }

    const caption = (title: string, detail: string, value: HTMLElement, accent: boolean) =>
      h(
        'figcaption',
        { class: 'flex items-baseline justify-between gap-4 px-1' },
        h(
          'span',
          { class: 'flex items-baseline gap-2.5 min-w-0' },
          accent ? h('span', { class: 'w-1.5 h-1.5 rounded-full bg-stage-accent self-center shrink-0', 'aria-hidden': 'true' }) : null,
          h('span', { class: 'font-title text-[17px] leading-6 font-medium text-studio-text' }, title),
          h('span', { class: 'font-body text-body-sm text-studio-muted truncate' }, detail),
        ),
        value,
      );

    return h(
      'section',
      { 'aria-label': 'Yan yana karşılaştırma', class: 'flex-1 grid grid-cols-1 md:grid-cols-2 gap-6 lg:gap-8 max-w-[1040px] w-full mx-auto items-center py-2' },
      h(
        'figure',
        { class: 'flex flex-col gap-3.5 animate-slide-in-left' },
        plate(before.element, false, 'rounded-2xl'),
        caption('Öncesi', 'Orijinal 3B kafa', beforeValue, false),
      ),
      h(
        'figure',
        { class: 'flex flex-col gap-3.5 animate-slide-in-right [animation-delay:60ms]' },
        plate(after.element, true, 'rounded-2xl'),
        caption('Sonrası', 'Düzenlenen 3B kafa', afterValue, true),
      ),
    );
  }

  // ------------------------------------------------------------ Perdeli

  private renderWipe(): HTMLElement {
    const mobile = this.props.layout === 'mobile';
    const viewport = this.child(new ViewportHost({ mode: 'wipe', className: 'absolute inset-0' }));
    const box = h('div', {
      class: cx(
        'relative w-full aspect-square studio-pedestal ring-1 ring-white/[0.1] rounded-2xl shadow-float overflow-hidden isolate select-none animate-rise-in',
        !mobile && 'max-w-[560px]',
      ),
    });

    const afterLabel = h('span', {
      class: cx('absolute top-3 right-3 z-10 rounded-md bg-stage-accent text-stage-ink font-label text-label-md font-semibold pointer-events-none', mobile ? 'px-2 py-0.5' : 'px-2.5 py-1'),
    });
    this.own(appStore.select((s) => (mobile ? 'Sonrası' : compareSummary(s).afterLabel), (text) => (afterLabel.textContent = text)));

    // Ayırıcı: yalnızca tutamak sürüklenir; modelin geri kalanı döndürülebilir kalır.
    const divider = h(
      'div',
      { class: 'group absolute top-0 bottom-0 w-10 -translate-x-1/2 cursor-ew-resize z-20 touch-none flex justify-center', 'aria-hidden': 'true' },
      h('div', { class: 'w-px h-full bg-stage-accent/90 shadow-[0_0_0_1px_rgb(0_0_0/0.25)]' }),
      h(
        'div',
        {
          class:
            'absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-10 h-10 rounded-full bg-stage-accent text-stage-ink border-2 border-white/70 shadow-float flex items-center justify-center transition-transform duration-state-change ease-out group-hover:scale-110 group-active:scale-95',
        },
        icon('arrow_range', 'text-[22px]'),
      ),
    );
    const range = h('input', {
      type: 'range',
      min: 5,
      max: 95,
      value: appStore.get().compare.split,
      class: 'sr-only',
      'aria-label': 'Perdeli karşılaştırma ayırıcısı',
      onInput: () => compareActions.setSplit(Number(range.value)),
    });
    this.own(
      appStore.select(
        (s) => s.compare.split,
        (split) => {
          divider.style.left = `${split}%`;
          if (Number(range.value) !== split) range.value = String(split);
        },
      ),
    );

    // İlk açılışta ayırıcı bir kez sağa sola gezer: "bu çizgi sürüklenir" der.
    if (!wipeIntroPlayed && !prefersReducedMotion()) {
      wipeIntroPlayed = true;
      let cancelled = false;
      const cancel = () => (cancelled = true);
      box.addEventListener('pointerdown', cancel, { once: true });
      this.own(cancel);
      const keys = [50, 34, 66, 50];
      const segment = 520;
      let start = 0;
      const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
      const step = (now: number) => {
        if (cancelled) return;
        if (!start) start = now;
        const elapsed = now - start;
        const index = Math.floor(elapsed / segment);
        if (index >= keys.length - 1) {
          compareActions.setSplit(50);
          return;
        }
        const t = ease((elapsed % segment) / segment);
        compareActions.setSplit(keys[index]! + (keys[index + 1]! - keys[index]!) * t);
        requestAnimationFrame(step);
      };
      window.setTimeout(() => requestAnimationFrame(step), 650);
    }

    const moveTo = (clientX: number) => {
      const rect = box.getBoundingClientRect();
      if (rect.width > 0) compareActions.setSplit(((clientX - rect.left) / rect.width) * 100);
    };
    divider.addEventListener('pointerdown', (event) => {
      event.preventDefault();
      divider.setPointerCapture(event.pointerId);
      range.focus({ preventScroll: true });
      moveTo(event.clientX);
    });
    divider.addEventListener('pointermove', (event) => {
      if (divider.hasPointerCapture(event.pointerId)) moveTo(event.clientX);
    });

    box.append(
      viewport.element,
      h(
        'span',
        { class: cx('absolute top-3 left-3 z-10 rounded-md bg-studio-bg/70 backdrop-blur-md ring-1 ring-white/[0.1] text-studio-text font-label text-label-md font-semibold pointer-events-none', mobile ? 'px-2 py-0.5' : 'px-2.5 py-1') },
        'Öncesi',
      ),
      afterLabel,
      divider,
      range,
    );

    const content: Node[] = [box];
    if (mobile) {
      const caption = h('p', { class: 'font-body text-body-sm text-studio-muted mt-3 text-center' });
      this.own(appStore.select((s) => s.view.view, (view) => (caption.textContent = `${viewLabel(view)} · Çizgiyi sürükleyerek farkı inceleyin`)));
      content.push(caption);
    }

    return h('section', { 'aria-label': 'Perdeli karşılaştırma', class: cx('flex-1 flex flex-col items-center justify-center', !mobile && 'py-2') }, content);
  }
}

/** Karşılaştırma levhası: fotoğraf levhalarıyla aynı malzeme ve vizör köşeleri; "sonrası" petrol ışıkta. */
function plate(viewport: HTMLElement, accent: boolean, radius: string): HTMLElement {
  return h(
    'div',
    {
      class: cx(
        'relative w-full aspect-square overflow-hidden isolate studio-pedestal ring-1',
        radius,
        accent ? 'ring-stage-accent/40 shadow-[0_28px_60px_-34px_rgb(124_202_216/0.55)]' : 'ring-white/[0.1] shadow-float',
      ),
    },
    viewport,
    h('span', { class: cx('vf-corners absolute inset-2.5', !accent && 'vf-corners--muted'), 'aria-hidden': 'true' }),
  );
}

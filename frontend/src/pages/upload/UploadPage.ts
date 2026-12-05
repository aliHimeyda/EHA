import { REQUIRED_PHOTO_SLOTS } from '@/contracts';
import { Component } from '@/core/component';
import { breakpoints } from '@/core/breakpoint';
import { h, setClass } from '@/core/dom';
import { startReconstruction } from '@/services/reconstructionFlow';
import { appStore } from '@/state/appState';
import { canStartReconstruction, readyRequiredCount } from '@/state/selectors';
import { ambientBackdrop } from '@/shared/components/AmbientBackdrop';
import { FlowStepper } from '@/shared/components/FlowStepper';
import { button, updateButton } from '@/shared/ui/button';
import { badge, badgeClass } from '@/shared/ui/badge';
import { MobilePhotoSlotCard } from './MobilePhotoSlotCard';
import { OptionalCapturesDesktop, OptionalCapturesMobile } from './OptionalCaptures';
import { PhotoSlotCard } from './PhotoSlotCard';
import { fillSamplePhotos } from './uploadController';

const TOTAL = REQUIRED_PHOTO_SLOTS.length;

/** Liste olarak gelen öğeler sırayla, kısa aralıklarla belirir. */
const stagger = (el: HTMLElement, index: number, className = 'animate-rise-in'): HTMLElement =>
  h('div', { class: `${className} flex flex-col`, style: { animationDelay: `${80 + index * 70}ms` } }, el);

/** 1. adım — Fotoğraf yükleme (F1, F2). */
export class UploadPage extends Component {
  protected render(): HTMLElement {
    return breakpoints.isMobile ? this.renderMobile() : this.renderDesktop();
  }

  /** Üç fotoğraf hazır olunca ana eylem etkinleşir ve ara ara parlayarak dikkat çeker. */
  private createButton(className: string): HTMLElement {
    const btn = button({
      variant: 'primary',
      icon: '3d_rotation',
      label: '3B modeli oluştur',
      className,
      onClick: () => void startReconstruction(),
    });
    this.own(
      appStore.select(canStartReconstruction, (enabled) => updateButton(btn, { disabled: !enabled, className: enabled ? `${className} btn-attention` : className })),
    );
    return btn;
  }

  private sampleButton(className: string): HTMLElement {
    return button({
      variant: 'ghost',
      icon: 'auto_fix_high',
      iconClass: 'text-title-md text-light-primary transition-transform duration-surface-enter ease-out-expo group-hover/btn:rotate-12',
      label: 'Örnek fotoğrafları doldur',
      labelClass: 'font-label text-label-md',
      className,
      onClick: () => void fillSamplePhotos(),
    });
  }

  // ------------------------------------------------------------ Masaüstü

  private renderDesktop(): HTMLElement {
    const progress = h('span', { class: 'font-label text-label-md text-light-on-surface tabular-nums' });
    // Üç parçalı ölçer: her hazır fotoğraf bir parçayı doldurur.
    const segments = REQUIRED_PHOTO_SLOTS.map(() => h('span', { class: 'relative w-5 h-1.5 rounded-full bg-light-surface-container-highest overflow-hidden' }, h('span')));
    this.own(
      appStore.select(readyRequiredCount, (count) => {
        progress.textContent = `${count} / ${TOTAL} zorunlu fotoğraf hazır`;
        segments.forEach((segment, i) =>
          setClass(
            segment.firstElementChild as HTMLElement,
            `absolute inset-0 origin-left rounded-full transition-[transform,background-color] duration-[600ms] ease-out-expo ${i < count ? 'scale-x-100' : 'scale-x-0'} ${count === TOTAL ? 'bg-success' : 'bg-light-primary'}`,
          ),
        );
      }),
    );

    return h(
      'div',
      { class: 'relative min-h-screen flex flex-col' },
      ambientBackdrop(),
      h(
        'main',
        { class: 'flex-1 max-w-5xl w-full mx-auto px-6 pt-6 pb-12 flex flex-col gap-8' },
        h('div', { class: 'flex justify-center' }, this.child(new FlowStepper({ active: '/upload', tone: 'light' })).element),
        h(
          'div',
          { class: 'flex flex-col md:flex-row md:items-end justify-between gap-5 animate-rise-in [animation-delay:40ms]' },
          h(
            'div',
            null,
            h('h1', { class: 'font-display text-display-md text-light-on-surface' }, 'Üç açıdan fotoğraf yükleyin'),
            h(
              'p',
              { class: 'font-body text-body-md text-light-on-surface-variant mt-2 max-w-[60ch]' },
              'Aynı kişinin eşit ışıkta, gözlüksüz ve saçları yüzünden uzak çekilmiş üç fotoğrafı ile dokulu 3B kafa modeli oluşturulur.',
            ),
          ),
          h(
            'div',
            { class: 'flex flex-col items-start md:items-end gap-2 shrink-0' },
            h(
              'div',
              { class: 'inline-flex items-center gap-3 px-3.5 py-2 rounded-full bg-light-surface border border-light-outline-variant shadow-card' },
              h('span', { class: 'flex items-center gap-1', 'aria-hidden': 'true' }, segments),
              progress,
            ),
            this.sampleButton('px-2.5 py-1 -mr-1'),
          ),
        ),
        h(
          'section',
          { 'aria-label': 'Zorunlu fotoğraflar', class: 'grid grid-cols-1 md:grid-cols-3 gap-5' },
          REQUIRED_PHOTO_SLOTS.map((slot, i) => stagger(this.child(new PhotoSlotCard({ slot })).element, i)),
        ),
        stagger(this.child(new OptionalCapturesDesktop()).element, 3),
        h(
          'div',
          { class: 'flex items-center justify-between gap-4 pt-5 border-t border-light-outline-variant animate-rise-in [animation-delay:360ms]' },
          h('p', { class: 'font-body text-body-sm text-light-on-surface-variant' }, 'Üç zorunlu fotoğraf tamamlandığında 3B model oluşturma eylemi etkinleşir.'),
          this.createButton('shrink-0 gap-2 px-6 py-3 rounded-md'),
        ),
      ),
    );
  }

  // ------------------------------------------------------------ Mobil

  private renderMobile(): HTMLElement {
    const counter = badge('', 'secondary', 'px-2.5 py-1 rounded-full font-label text-label-md tabular-nums');
    this.own(
      appStore.select(readyRequiredCount, (count) => {
        counter.textContent = `${count} / ${TOTAL} hazır`;
        counter.className = badgeClass(count === TOTAL ? 'success' : 'secondary', 'px-2.5 py-1 rounded-full font-label text-label-md tabular-nums animate-bump');
      }),
    );

    return h(
      'div',
      { class: 'relative' },
      ambientBackdrop(),
      h(
        'div',
        { class: 'min-h-[100dvh] flex flex-col max-w-md mx-auto' },
        h(
          'main',
          { class: 'flex-1 px-4 pt-4 flex flex-col gap-4 pb-28' },
          h('div', { class: 'flex justify-center' }, this.child(new FlowStepper({ active: '/upload', tone: 'light', compact: true })).element),
          h(
            'div',
            { class: 'flex items-start justify-between gap-3 mt-2 animate-rise-in [animation-delay:40ms]' },
            h(
              'div',
              null,
              h('h1', { class: 'font-display text-display-md-mobile text-light-on-surface' }, 'Fotoğrafları yükleyin'),
              h('p', { class: 'font-body text-body-md text-light-on-surface-variant mt-1' }, 'Galeriden seçebilir veya kamerayla çekebilirsiniz.'),
            ),
            h('div', { class: 'pt-1.5 shrink-0' }, counter),
          ),
          h('div', { class: '-mt-2 animate-rise-in [animation-delay:60ms]' }, this.sampleButton('px-2 py-1 -ml-2')),
          REQUIRED_PHOTO_SLOTS.map((slot, i) => stagger(this.child(new MobilePhotoSlotCard({ slot })).element, i)),
          stagger(this.child(new OptionalCapturesMobile()).element, 3),
        ),
        h(
          'div',
          {
            class: 'fixed bottom-0 left-0 right-0 max-w-md mx-auto bg-light-surface shadow-sheet border-t border-light-outline-variant p-3 z-20 rounded-t-xl',
            style: { paddingBottom: 'max(12px, env(safe-area-inset-bottom))' },
          },
          this.createButton('w-full gap-2 px-4 py-3.5 rounded-md'),
        ),
      ),
    );
  }
}

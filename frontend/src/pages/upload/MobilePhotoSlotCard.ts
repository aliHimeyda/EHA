import type { PhotoSlot } from '@/contracts';
import { Component } from '@/core/component';
import { h, icon, replaceContent, setClass } from '@/core/dom';
import { appStore, type SlotState } from '@/state/appState';
import { SLOT_COPY } from '@/shared/catalog';
import { poseIllustration } from '@/shared/components/PoseIllustration';
import { badge } from '@/shared/ui/badge';
import { button } from '@/shared/ui/button';
import { chooseFile } from './uploadController';

/** Mobil fotoğraf kartı: hazırsa küçük önizleme, değilse "Kamerayla çek / Galeriden seç". */
export class MobilePhotoSlotCard extends Component<{ slot: PhotoSlot }> {
  protected render(): HTMLElement {
    const article = h('article', { dataset: { slot: this.props.slot } });
    this.own(appStore.select((s) => s.capture[this.props.slot], (state) => this.paint(article, state)));
    return article;
  }

  private paint(article: HTMLElement, state: SlotState): void {
    const { slot } = this.props;
    const copy = SLOT_COPY[slot];
    article.dataset.state = state.status;

    if (state.status === 'ready' && state.previewUrl) {
      setClass(article, 'bg-light-surface border border-light-outline-variant rounded-lg shadow-card p-3.5 flex items-center gap-3.5 animate-fade-in');
      replaceContent(
        article,
        h('img', { src: state.previewUrl, alt: copy.alt, class: 'w-16 h-20 rounded-md object-cover border border-light-outline-variant shrink-0 animate-photo-reveal' }),
        h(
          'div',
          { class: 'flex-1 min-w-0' },
          h('div', { class: 'flex items-center justify-between gap-2' }, h('h2', { class: 'font-title text-title-md text-light-on-surface' }, copy.mobileTitle), badge('Hazır', 'success', undefined, { dot: true })),
          h('p', { class: 'font-body text-body-sm text-light-on-surface-variant mt-0.5' }, copy.mobileHint),
          h(
            'div',
            { class: 'flex items-center gap-2 mt-2' },
            h(
              'button',
              {
                type: 'button',
                class:
                  'inline-flex items-center gap-1 px-3 py-1.5 rounded bg-light-surface border border-light-outline-variant shadow-card font-label text-label-md text-light-on-surface active:bg-light-surface-container active:translate-y-px transition-[background-color,transform] duration-state-change',
                onClick: () => void chooseFile(slot),
              },
              icon('swap_horiz', 'text-body-md text-light-on-surface-variant'),
              'Değiştir',
            ),
          ),
        ),
      );
      return;
    }

    const isError = state.status === 'error';
    const preparing = state.status === 'preparing';
    setClass(article, `bg-light-surface border ${isError ? 'border-light-error/60' : 'border-light-outline-variant'} rounded-lg shadow-card p-3.5 flex flex-col gap-3.5`);

    const dot = { dot: true };
    const statusBadge = isError ? badge('Hata', 'error', undefined, dot) : preparing ? badge('Hazırlanıyor', 'secondary', undefined, dot) : badge('Bekleniyor', 'neutral', undefined, dot);
    const text = isError
      ? h('p', { class: 'font-body text-body-sm text-light-error mt-1' }, state.error?.message ?? '')
      : h('p', { class: 'font-body text-body-sm text-light-on-surface-variant mt-1' }, copy.mobileHint);

    replaceContent(
      article,
      h(
        'div',
        { class: 'flex items-start gap-3.5' },
        h(
          'div',
          { class: `w-16 h-20 rounded-md bg-light-surface-container-low border-[1.5px] border-dashed ${isError ? 'border-light-error/60' : 'border-light-outline-variant'} flex items-center justify-center shrink-0` },
          preparing ? icon('progress_activity', 'text-headline-md text-light-primary animate-spin') : poseIllustration(slot, 'sm'),
        ),
        h(
          'div',
          { class: 'flex-1 min-w-0' },
          h('div', { class: 'flex items-center justify-between gap-2' }, h('h2', { class: 'font-title text-title-md text-light-on-surface' }, copy.mobileTitle), statusBadge),
          text,
        ),
      ),
      h(
        'div',
        { class: 'grid grid-cols-2 gap-2.5' },
        button({
          variant: 'primary',
          icon: 'photo_camera',
          label: 'Kamerayla çek',
          labelClass: 'font-label text-label-md',
          className: 'px-3 py-2',
          disabled: preparing,
          onClick: () => void chooseFile(slot, 'camera'),
        }),
        button({
          variant: 'secondary',
          icon: 'photo_library',
          label: 'Galeriden seç',
          labelClass: 'font-label text-label-md',
          className: 'px-3 py-2',
          disabled: preparing,
          onClick: () => void chooseFile(slot, 'gallery'),
        }),
      ),
    );
  }
}

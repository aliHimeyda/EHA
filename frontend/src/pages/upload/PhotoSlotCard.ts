import type { PhotoSlot } from '@/contracts';
import { Component } from '@/core/component';
import { h, icon, replaceContent, setClass } from '@/core/dom';
import { captureActions } from '@/state/actions';
import { appStore, type SlotState } from '@/state/appState';
import { SLOT_COPY } from '@/shared/catalog';
import { poseIllustration } from '@/shared/components/PoseIllustration';
import { badge } from '@/shared/ui/badge';
import { button } from '@/shared/ui/button';
import { chooseFile, dropFile } from './uploadController';

const ARTICLE = 'h-full bg-light-surface border rounded-lg p-4 flex flex-col gap-3.5 shadow-card hover:-translate-y-0.5 transition-[box-shadow,border-color,transform] duration-surface-enter ease-out-expo';
const PREVIEW_BASE = 'slot-preview relative aspect-[3/4] rounded-md bg-light-surface-container-low overflow-hidden flex items-center justify-center';
/** Sürüklenen dosya kartın üzerindeyken */
const DRAG_OVER = ['ring-2', 'ring-light-primary', 'ring-offset-2', 'ring-offset-light-background', 'shadow-raised'];

/** Masaüstü zorunlu fotoğraf kartı: boş / hazırlanıyor / hazır / hata. */
export class PhotoSlotCard extends Component<{ slot: PhotoSlot }> {
  protected render(): HTMLElement {
    const { slot } = this.props;
    const article = h('article', {
      dataset: { slot },
      class: ARTICLE,
      onDragover: (event: DragEvent) => {
        event.preventDefault();
        article.classList.add(...DRAG_OVER);
      },
      onDragleave: () => article.classList.remove(...DRAG_OVER),
      onDrop: (event: DragEvent) => {
        article.classList.remove(...DRAG_OVER);
        dropFile(slot, event);
      },
    });
    this.own(appStore.select((s) => s.capture[slot], (state) => this.paint(article, state)));
    return article;
  }

  private paint(article: HTMLElement, state: SlotState): void {
    const { slot } = this.props;
    const copy = SLOT_COPY[slot];
    const isError = state.status === 'error';
    setClass(article, `${ARTICLE} ${isError ? 'border-light-error/60' : state.status === 'ready' ? 'border-light-outline-variant hover:shadow-raised' : 'border-light-outline-variant'}`);
    article.dataset.state = state.status;

    // Başlık ve durum aynı satırda; açıklama tam genişlikte: üç kart aynı yükseklikte kalır.
    const header = h(
      'header',
      { class: 'flex flex-col gap-0.5' },
      h('div', { class: 'flex items-center justify-between gap-2' }, h('h2', { class: 'font-title text-title-md text-light-on-surface truncate' }, copy.title), this.statusBadge(state)),
      h('p', { class: 'font-body text-body-sm text-light-on-surface-variant' }, copy.hint),
    );

    replaceContent(article, header, this.preview(state), this.footer(state));
  }

  private statusBadge(state: SlotState): HTMLElement {
    switch (state.status) {
      case 'ready':
        return badge('Hazır', 'success', undefined, { dot: true });
      case 'error':
        return badge(state.error?.badge ?? 'Hata', 'error', undefined, { dot: true });
      case 'preparing':
        return badge('Hazırlanıyor', 'secondary', undefined, { dot: true });
      default:
        return badge('Bekleniyor', 'neutral', undefined, { dot: true });
    }
  }

  private preview(state: SlotState): HTMLElement {
    const { slot } = this.props;
    const open = () => void chooseFile(slot);

    if (state.status === 'ready' && state.previewUrl) {
      return h(
        'div',
        { class: `${PREVIEW_BASE} border border-light-outline-variant` },
        h('img', { src: state.previewUrl, alt: SLOT_COPY[slot].alt, class: 'w-full h-full object-cover animate-photo-reveal' }),
      );
    }

    if (state.status === 'preparing') {
      return h(
        'div',
        { class: `${PREVIEW_BASE} border border-light-outline-variant flex-col gap-3 p-4 text-center` },
        h('span', { class: 'sweep-light', 'aria-hidden': 'true' }),
        icon('progress_activity', 'relative text-headline-md text-light-primary animate-spin'),
        h('p', { class: 'font-body text-body-sm text-light-on-surface-variant' }, 'Fotoğraf hazırlanıyor'),
      );
    }

    const isError = state.status === 'error';
    return h(
      'button',
      {
        type: 'button',
        'aria-label': `${SLOT_COPY[slot].title} fotoğrafı seç`,
        class: `group ${PREVIEW_BASE} w-full border-[1.5px] border-dashed ${isError ? 'border-light-error/60 bg-light-error-container/30' : 'border-light-outline-variant hover:border-light-primary hover:bg-light-primary-soft'} flex-col p-4 text-center gap-3 cursor-pointer transition-[background-color,border-color] duration-surface-enter ease-out-expo`,
        onClick: open,
      },
      h('span', { class: 'group-hover:animate-float' }, poseIllustration(slot, 'lg')),
      isError
        ? h(
            'div',
            { class: 'w-full p-2.5 rounded bg-light-error-container text-light-on-error-container text-left flex items-start gap-2' },
            icon('error', 'text-title-md shrink-0 mt-0.5'),
            h('p', { class: 'font-body text-body-sm' }, state.error?.message ?? ''),
          )
        : h(
            'p',
            { class: 'font-body text-body-sm text-light-on-surface-variant group-hover:text-light-primary transition-colors duration-state-change' },
            'Galeriden fotoğraf seçin',
          ),
    );
  }

  private footer(state: SlotState): HTMLElement {
    const { slot } = this.props;
    const footer = h('footer', { class: 'flex items-center justify-between gap-2 pt-1' });

    if (state.status === 'error') {
      footer.appendChild(
        button({
          variant: 'primary',
          icon: 'upload',
          label: 'Doğru fotoğrafı seç',
          labelClass: 'font-label text-label-md',
          className: 'flex-1 px-3 py-2',
          onClick: () => void chooseFile(slot),
        }),
      );
      return footer;
    }

    const hasFile = state.status === 'ready';
    footer.append(
      button({
        variant: 'secondary',
        icon: hasFile ? 'swap_horiz' : 'upload',
        iconClass: 'text-title-md text-light-on-surface-variant',
        label: hasFile ? 'Değiştir' : 'Fotoğraf seç',
        labelClass: 'font-label text-label-md',
        className: 'flex-1 px-3 py-2',
        disabled: state.status === 'preparing',
        onClick: () => void chooseFile(slot),
      }),
    );
    if (hasFile) {
      footer.appendChild(
        h(
          'button',
          {
            type: 'button',
            'aria-label': `${SLOT_COPY[slot].title} fotoğrafı kaldır`,
            title: 'Fotoğrafı kaldır',
            class:
              'w-9 h-9 rounded bg-light-surface text-light-on-surface-variant border border-light-outline-variant shadow-card hover:text-light-error hover:border-light-error/50 hover:bg-light-error-container/50 active:translate-y-px flex items-center justify-center transition-[background-color,border-color,color,transform] duration-state-change',
            onClick: () => captureActions.clear(slot),
          },
          icon('delete', 'text-title-md'),
        ),
      );
    }
    return footer;
  }
}

import { REQUIRED_PHOTO_SLOTS, type PhotoSlot, type SourceSlot } from '@/contracts';
import { Component } from '@/core/component';
import { cx, h, icon, replaceContent } from '@/core/dom';
import { openCameraCapture } from '@/pages/camera/openCamera';
import { captureActions } from '@/state/actions';
import { appStore, type SlotState } from '@/state/appState';
import { SLOT_COPY } from '@/shared/catalog';
import { poseIllustration } from '@/shared/components/PoseIllustration';
import { chooseFile, dropFile } from './uploadController';

/** Ölçü olarak açı (levha altında). */
const ANGLE: Record<SourceSlot, string> = { front: '0°', right_45: '45°', left_45: '45°', right_90: '90°', left_90: '90°', base: '↑', video: '' };
/** Levha başlığı: açı ayrıca yazıldığı için parantez içi atılır. */
export const plateTitle = (slot: SourceSlot): string => SLOT_COPY[slot].title.replace(/\s*\(.*\)$/, '');
const isGuided = (slot: SourceSlot): slot is PhotoSlot => slot !== 'video';

export type PlateVariant = 'feature' | 'compact' | 'row';

export interface PhotoPlateProps {
  slot: SourceSlot;
  /**
   * feature: masaüstü zorunlu açı (büyük levha, altında başlık ve eylemler).
   * compact: telefon (küçük levha, simge eylemler).
   * row: masaüstü isteğe bağlı açı (küçük levha + metin + eylem yan yana).
   */
  variant: PlateVariant;
  optional?: boolean;
}

const ACTION =
  'inline-flex items-center gap-1.5 rounded-md font-label text-label-md text-studio-muted hover:text-studio-text hover:bg-white/[0.06] active:translate-y-px disabled:opacity-40 disabled:pointer-events-none transition-[background-color,color,transform] duration-state-change';
const ICON_ACTION =
  'w-9 h-9 rounded-full flex items-center justify-center text-studio-muted bg-white/[0.04] ring-1 ring-white/[0.08] hover:text-studio-text active:bg-white/[0.1] active:translate-y-px transition-[background-color,color,transform] duration-state-change';

/**
 * Fotoğraf levhası: stüdyoda ışık alan bir baskı gibi. Boşken poz çizimi ve vizör köşeleri,
 * dolunca fotoğraf banyodan çıkar gibi belirir. Durumlar: boş / hazırlanıyor / hazır (denetleniyor,
 * kural uyarısı) / hata. Boş levhanın tamamı dosya seçme düğmesidir; dosya sürükleyip bırakılabilir.
 */
export class PhotoPlate extends Component<PhotoPlateProps> {
  protected render(): HTMLElement {
    const { slot, variant, optional } = this.props;
    const article = h('article', {
      dataset: optional ? { slot, optionalSlot: slot } : { slot },
      class: variant === 'row' ? 'flex items-center gap-4 min-w-0' : 'flex flex-col gap-3 min-w-0',
      onDragover: (event: DragEvent) => {
        event.preventDefault();
        article.dataset.drag = 'true';
        this.paint(article, appStore.get().capture[slot]);
      },
      onDragleave: () => {
        delete article.dataset.drag;
        this.paint(article, appStore.get().capture[slot]);
      },
      onDrop: (event: DragEvent) => {
        delete article.dataset.drag;
        dropFile(slot, event);
      },
    });
    this.own(appStore.select((s) => s.capture[slot], (state) => this.paint(article, state)));
    return article;
  }

  private paint(article: HTMLElement, state: SlotState): void {
    const { variant } = this.props;
    article.dataset.state = state.status;
    article.dataset.warning = state.warning?.kind ?? '';
    const plate = this.plate(state, article.dataset.drag === 'true');
    if (variant === 'row') {
      replaceContent(article, h('div', { class: 'w-[68px] shrink-0' }, plate), this.rowText(state), this.rowAction(state));
    } else {
      replaceContent(article, plate, this.caption(state), variant === 'feature' ? this.featureActions(state) : this.compactActions(state));
    }
  }

  // ---------------------------------------------------------------- Levha

  private plate(state: SlotState, dragging: boolean): HTMLElement {
    const { slot, variant } = this.props;
    const copy = SLOT_COPY[slot];
    const small = variant !== 'feature';
    const issue = state.status === 'error' ? 'error' : state.warning ? 'warning' : null;
    const frameClass = cx(
      'group relative block w-full aspect-[3/4] overflow-hidden isolate',
      variant === 'feature' ? 'rounded-2xl' : 'rounded-xl',
      'bg-studio-plate bg-[radial-gradient(ellipse_90%_60%_at_50%_0%,rgb(124_202_216/0.08),transparent_70%)]',
      'ring-1 transition-[box-shadow,transform] duration-surface-enter ease-out-expo',
      dragging
        ? 'ring-2 ring-stage-accent shadow-[0_24px_60px_-24px_rgb(124_202_216/0.6)]'
        : issue === 'error'
          ? 'ring-studio-warn/70'
          : issue === 'warning'
            ? 'ring-studio-caution/70'
            : state.status === 'ready'
              ? 'ring-white/[0.1] shadow-[0_30px_60px_-30px_rgb(0_0_0/0.9)]'
              : 'ring-white/[0.07]',
    );

    if (state.status === 'ready' && (state.previewUrl || slot === 'video')) {
      return h(
        'div',
        { class: frameClass },
        state.previewUrl
          ? h('img', { src: state.previewUrl, alt: copy.alt, class: 'absolute inset-0 w-full h-full object-cover animate-photo-reveal' })
          : h('span', { class: 'absolute inset-0 flex items-center justify-center text-studio-muted' }, icon('videocam', 'text-headline-lg')),
        state.checking ? h('span', { class: 'sweep-light', 'aria-hidden': 'true' }) : null,
      );
    }

    if (state.status === 'preparing') {
      return h(
        'div',
        { class: cx(frameClass, 'flex flex-col items-center justify-center gap-2 text-center') },
        h('span', { class: 'sweep-light', 'aria-hidden': 'true' }),
        icon('progress_activity', cx('relative text-stage-accent animate-spin', small ? 'text-title-md' : 'text-headline-md')),
        small ? null : h('p', { class: 'relative font-body text-body-sm text-studio-muted' }, 'Fotoğraf hazırlanıyor'),
      );
    }

    // Boş ya da hatalı: levhanın tamamı dosya seçer.
    const illustration = isGuided(slot) ? poseIllustration(slot, variant === 'feature' ? 'lg' : 'sm') : null;
    illustration?.setAttribute(
      'class',
      cx(
        'relative transition-[color,transform] duration-surface-enter ease-out-expo group-hover:-translate-y-0.5',
        variant === 'feature' ? 'w-24 h-28' : variant === 'row' ? 'w-9 h-11' : 'w-12 h-14',
        issue === 'error' ? 'text-studio-warn-text' : 'text-studio-faint group-hover:text-studio-muted',
      ),
    );
    return h(
      'button',
      {
        type: 'button',
        'aria-label': `${copy.title} için fotoğraf seç`,
        class: cx(frameClass, 'flex flex-col items-center justify-center gap-3 text-center cursor-pointer hover:ring-white/[0.16] hover:-translate-y-0.5 active:translate-y-0'),
        onClick: () => void chooseFile(slot),
      },
      h('span', { class: 'plate-scan', 'aria-hidden': 'true' }),
      h('span', {
        class: cx(
          'vf-corners',
          variant === 'feature' ? 'absolute inset-4 group-hover:inset-3' : 'absolute inset-2 [--vf-len:9px]',
          issue === 'error' ? '[--vf-color:rgb(255_107_97/0.6)]' : '[--vf-color:rgb(156_169_175/0.35)] group-hover:[--vf-color:rgb(124_202_216/0.7)]',
        ),
        'aria-hidden': 'true',
      }),
      illustration ?? icon('videocam', 'relative text-headline-md text-studio-faint'),
      variant === 'row'
        ? null
        : h(
            'span',
            { class: cx('relative flex flex-col items-center gap-0.5', variant === 'compact' && 'sr-only') },
            h('span', { class: 'font-label text-label-lg text-studio-text' }, 'Fotoğraf seç'),
            h('span', { class: 'font-body text-label-md text-studio-faint' }, 'ya da sürükleyip bırakın'),
          ),
    );
  }

  // ---------------------------------------------------------------- Metin

  private status(state: SlotState): HTMLElement {
    const dot = (tone: string) => h('span', { class: cx('w-1.5 h-1.5 rounded-full shrink-0', tone), 'aria-hidden': 'true' });
    const wrap = (tone: string, text: string, dotTone: string) => h('span', { class: cx('inline-flex items-center gap-1.5 font-label text-label-md whitespace-nowrap', tone) }, dot(dotTone), text);
    if (state.status === 'error') return wrap('text-studio-warn-text', state.error?.badge ?? 'Hata', 'bg-studio-warn');
    if (state.status === 'preparing') return wrap('text-studio-muted', 'Hazırlanıyor', 'bg-studio-muted animate-pulse');
    if (state.status === 'ready') {
      if (state.checking) return wrap('text-studio-muted', 'Denetleniyor', 'bg-stage-accent animate-pulse');
      if (state.warning) return wrap('text-studio-caution', state.warning.title, 'bg-studio-caution');
      return wrap('text-stage-accent', 'Hazır', 'bg-stage-accent');
    }
    return wrap('text-studio-faint', this.props.optional ? 'İsteğe bağlı' : 'Bekleniyor', 'bg-studio-line-strong');
  }

  /** Kural uyarısı ya da hata metni. */
  private notice(state: SlotState): HTMLElement | null {
    if (state.status === 'error' && state.error) {
      return h('p', { class: 'flex items-start gap-1.5 font-body text-body-sm text-studio-warn-text' }, icon('error', 'text-body-md mt-px shrink-0'), state.error.message);
    }
    if (state.status === 'ready' && state.warning) {
      return h('p', { class: 'flex items-start gap-1.5 font-body text-body-sm text-studio-caution', role: 'status' }, icon('warning', 'text-body-md mt-px shrink-0'), state.warning.message);
    }
    return null;
  }

  private caption(state: SlotState): HTMLElement {
    const { slot, variant } = this.props;
    const copy = SLOT_COPY[slot];
    if (variant === 'compact') {
      return h(
        'div',
        { class: 'flex flex-col gap-1 min-w-0 px-0.5' },
        h(
          'h2',
          { class: 'flex items-baseline gap-1.5 font-label text-label-lg text-studio-text leading-tight' },
          ANGLE[slot] ? h('span', { class: 'font-mono text-mono-sm text-studio-faint' }, ANGLE[slot]) : null,
          h('span', { class: 'truncate' }, plateTitle(slot)),
        ),
        this.status(state),
      );
    }
    return h(
      'div',
      { class: 'flex flex-col gap-1.5 px-0.5' },
      h(
        'div',
        { class: 'flex items-baseline justify-between gap-3' },
        h(
          'h2',
          { class: 'flex items-baseline gap-2 font-title text-[17px] leading-6 font-medium tracking-[-0.01em] text-studio-text min-w-0' },
          ANGLE[slot] ? h('span', { class: 'font-mono text-mono-md text-studio-faint' }, ANGLE[slot]) : null,
          h('span', { class: 'truncate' }, plateTitle(slot)),
        ),
        this.status(state),
      ),
      this.notice(state) ?? h('p', { class: 'font-body text-body-sm text-studio-muted' }, copy.mobileHint),
    );
  }

  private rowText(state: SlotState): HTMLElement {
    const { slot } = this.props;
    return h(
      'div',
      { class: 'flex-1 min-w-0 flex flex-col gap-1' },
      h('h3', { class: 'font-label text-label-lg text-studio-text truncate' }, SLOT_COPY[slot].title),
      this.notice(state) ??
        h('p', { class: 'font-body text-body-sm text-studio-muted' }, state.status === 'ready' ? `Eklendi · ${state.file?.name ?? ''}` : SLOT_COPY[slot].hint),
    );
  }

  // ---------------------------------------------------------------- Eylemler

  private featureActions(state: SlotState): HTMLElement {
    const { slot } = this.props;
    const row = h('div', { class: 'flex items-center gap-1 -ml-2 min-h-[36px]' });
    if (state.status !== 'ready') {
      if (state.status === 'error') row.append(this.textAction('upload', 'Başka fotoğraf seç', () => void chooseFile(slot)));
      return row;
    }
    row.append(this.textAction('swap_horiz', 'Değiştir', () => void chooseFile(slot)));
    const guided = REQUIRED_PHOTO_SLOTS.find((required) => required === slot);
    if (guided) row.append(this.textAction('photo_camera', 'Yeniden çek', () => openCameraCapture([guided]), { retakeSlot: slot }));
    row.append(
      h(
        'button',
        {
          type: 'button',
          'aria-label': `${SLOT_COPY[slot].title} fotoğrafını kaldır`,
          title: 'Fotoğrafı kaldır',
          class: cx(ACTION, 'ml-auto w-9 h-9 justify-center hover:text-studio-warn-text'),
          onClick: () => captureActions.clear(slot),
        },
        icon('delete', 'text-title-md'),
      ),
    );
    return row;
  }

  private compactActions(state: SlotState): HTMLElement | null {
    const { slot } = this.props;
    // Dar sütunda uzun metin yerine durum başlığı; ayrıntı yükleme ekranındaki not listesinde.
    if (state.status !== 'ready') return null;
    const guided = REQUIRED_PHOTO_SLOTS.find((required) => required === slot);
    return h(
      'div',
      { class: 'flex flex-col gap-2' },
      h(
        'div',
        { class: 'flex items-center gap-1.5' },
        h('button', { type: 'button', 'aria-label': `${SLOT_COPY[slot].title} fotoğrafını değiştir`, class: ICON_ACTION, onClick: () => void chooseFile(slot) }, icon('swap_horiz', 'text-title-md')),
        guided
          ? h(
              'button',
              { type: 'button', dataset: { retakeSlot: slot }, 'aria-label': `${SLOT_COPY[slot].title} kamerayla yeniden çek`, class: ICON_ACTION, onClick: () => openCameraCapture([guided]) },
              icon('photo_camera', 'text-title-md'),
            )
          : null,
        h(
          'button',
          { type: 'button', 'aria-label': `${SLOT_COPY[slot].title} fotoğrafını kaldır`, class: ICON_ACTION, onClick: () => captureActions.clear(slot) },
          icon('delete', 'text-title-md'),
        ),
      ),
    );
  }

  private rowAction(state: SlotState): HTMLElement {
    const { slot } = this.props;
    if (state.status === 'ready') {
      return h('button', { type: 'button', class: cx(ACTION, 'px-3 py-2 shrink-0'), onClick: () => captureActions.clear(slot) }, 'Kaldır');
    }
    return h(
      'button',
      { type: 'button', class: cx(ACTION, 'px-3 py-2 shrink-0 text-studio-text ring-1 ring-white/[0.1]'), disabled: state.status === 'preparing', onClick: () => void chooseFile(slot) },
      icon('add', 'text-body-md'),
      state.status === 'preparing' ? 'Hazırlanıyor' : 'Seç',
    );
  }

  private textAction(iconName: string, label: string, onClick: () => void, dataset?: Record<string, string>): HTMLElement {
    return h('button', { type: 'button', dataset, class: cx(ACTION, 'px-2 py-2'), onClick }, icon(iconName, 'text-title-md'), label);
  }
}

/** Sıralı belirme: levhalar sırayla, kısa aralıklarla gelir. */
export function stagger(el: HTMLElement, index: number): HTMLElement {
  el.classList.add('animate-rise-in');
  el.style.animationDelay = `${120 + index * 80}ms`;
  return el;
}


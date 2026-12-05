import type { SourceSlot } from '@/contracts';
import { config } from '@/config';
import { Component } from '@/core/component';
import { h, icon, replaceContent } from '@/core/dom';
import { captureActions } from '@/state/actions';
import { appStore, type SlotState } from '@/state/appState';
import { SLOT_COPY } from '@/shared/catalog';
import { chooseFile } from './uploadController';

/** Video yalnızca backend desteği açıkken sunulur (sözleşme §2). */
export const optionalSlots = (): SourceSlot[] =>
  config.enableVideo ? ['right_90', 'left_90', 'video'] : ['right_90', 'left_90'];

const hasAnyOptional = () => optionalSlots().some((slot) => appStore.get().capture[slot].status !== 'empty');

/** Masaüstü: "İsteğe bağlı ek açılar ve kısa video" açılır alanı. */
export class OptionalCapturesDesktop extends Component {
  protected render(): HTMLElement {
    const slots = optionalSlots();
    const grid = h('div', {
      class: `px-5 pb-5 pt-2 border-t border-light-outline-variant grid grid-cols-1 ${slots.length === 3 ? 'md:grid-cols-3' : 'md:grid-cols-2'} gap-4`,
    });
    for (const slot of slots) grid.appendChild(this.child(new OptionalSlotTile({ slot })).element);

    return h(
      'details',
      { class: 'group bg-light-surface border border-light-outline-variant rounded-lg shadow-card overflow-hidden', open: hasAnyOptional() },
      h(
        'summary',
        { class: 'px-5 py-4 cursor-pointer flex items-center justify-between gap-4 select-none hover:bg-light-surface-container-low transition-colors duration-state-change' },
        h(
          'div',
          { class: 'flex items-center gap-2.5' },
          icon('add_a_photo', 'text-title-md text-light-on-surface-variant'),
          h('span', { class: 'font-title text-title-md text-light-on-surface' }, config.enableVideo ? 'İsteğe bağlı ek açılar ve kısa video' : 'İsteğe bağlı ek açılar'),
          h('span', { class: 'px-2 py-0.5 rounded-full bg-light-surface-container text-light-on-surface-variant font-label text-label-md' }, 'İsteğe bağlı'),
        ),
        icon('expand_more', 'text-title-md text-light-on-surface-variant transition-transform duration-surface-enter ease-out-expo group-open:rotate-180'),
      ),
      grid,
    );
  }
}

class OptionalSlotTile extends Component<{ slot: SourceSlot }> {
  protected render(): HTMLElement {
    const tile = h('div', {
      class: 'p-3.5 rounded-md border-[1.5px] border-dashed border-light-outline-variant bg-light-surface-container-low flex items-center justify-between gap-3 transition-colors duration-state-change hover:border-light-outline',
    });
    this.own(appStore.select((s) => s.capture[this.props.slot], (state) => this.paint(tile, state)));
    return tile;
  }

  private paint(tile: HTMLElement, state: SlotState): void {
    const { slot } = this.props;
    const copy = SLOT_COPY[slot];
    const ready = state.status === 'ready';
    const small =
      'px-3 py-1.5 rounded bg-light-surface border border-light-outline-variant shadow-card font-label text-label-md text-light-on-surface hover:border-light-outline hover:bg-light-surface-container-low active:translate-y-px disabled:opacity-50 transition-[background-color,border-color,transform] duration-state-change';

    const hint =
      state.status === 'error'
        ? h('p', { class: 'font-body text-body-sm text-light-error' }, state.error?.message ?? '')
        : h('p', { class: 'font-body text-body-sm text-light-on-surface-variant' }, ready ? `Eklendi · ${state.file?.name ?? ''}` : copy.hint);

    replaceContent(
      tile,
      h(
        'div',
        { class: 'flex items-center gap-3 min-w-0' },
        ready && state.previewUrl
          ? h('img', { src: state.previewUrl, alt: copy.alt, class: 'w-10 h-12 rounded object-cover border border-light-outline-variant shrink-0 animate-fade-in' })
          : null,
        h('div', { class: 'min-w-0' }, h('p', { class: 'font-label text-label-lg text-light-on-surface' }, copy.title), hint),
      ),
      ready
        ? h('button', { type: 'button', class: small, onClick: () => captureActions.clear(slot) }, 'Kaldır')
        : h('button', { type: 'button', class: small, disabled: state.status === 'preparing', onClick: () => void chooseFile(slot) }, state.status === 'preparing' ? 'Hazırlanıyor' : 'Seç'),
    );
  }
}

/** Mobil: "Ek profil ve kısa video (isteğe bağlı)" açılır alanı. */
export class OptionalCapturesMobile extends Component {
  private profilesExpanded = false;

  protected render(): HTMLElement {
    const body = h('div', { class: 'px-3.5 pb-3.5 pt-2 border-t border-light-outline-variant flex flex-col gap-2' });
    this.profilesExpanded = ['right_90', 'left_90'].some((slot) => appStore.get().capture[slot as SourceSlot].status !== 'empty');
    this.own(
      appStore.select(
        (s) => optionalSlots().map((slot) => s.capture[slot]),
        () => this.paint(body),
        { equals: (a, b) => a.every((slot, i) => slot === b[i]) },
      ),
    );

    return h(
      'details',
      { class: 'group bg-light-surface border border-light-outline-variant rounded-lg shadow-card overflow-hidden', open: hasAnyOptional() },
      h(
        'summary',
        { class: 'px-3.5 py-3.5 cursor-pointer flex items-center justify-between gap-2 active:bg-light-surface-container-low transition-colors duration-state-change' },
        h('span', { class: 'font-label text-label-lg text-light-on-surface' }, config.enableVideo ? 'Ek profil ve kısa video (isteğe bağlı)' : 'Ek profil fotoğrafları (isteğe bağlı)'),
        icon('expand_more', 'text-title-md text-light-on-surface-variant transition-transform duration-surface-enter ease-out-expo group-open:rotate-180'),
      ),
      body,
    );
  }

  private paint(body: HTMLElement): void {
    const { capture } = appStore.get();
    const addClass =
      'w-full px-3 py-2.5 rounded-md border-[1.5px] border-dashed border-light-outline-variant bg-light-surface-container-low text-left font-label text-label-md text-light-on-surface active:bg-light-primary-soft active:border-light-primary transition-colors duration-state-change';
    const rows: Node[] = [];

    if (this.profilesExpanded) {
      for (const slot of ['right_90', 'left_90'] as const) rows.push(this.row(slot, capture[slot], `+ ${SLOT_COPY[slot].mobileTitle} ekle`, addClass));
    } else {
      rows.push(
        h(
          'button',
          {
            type: 'button',
            class: addClass,
            onClick: () => {
              this.profilesExpanded = true;
              this.paint(body);
            },
          },
          '+ Sağ / Sol profil fotoğrafı ekle',
        ),
      );
    }
    if (config.enableVideo) rows.push(this.row('video', capture.video, '+ Kısa video ekle (5–10 sn)', addClass));
    replaceContent(body, rows);
  }

  private row(slot: SourceSlot, state: SlotState, addLabel: string, addClass: string): Node {
    const copy = SLOT_COPY[slot];
    if (state.status === 'ready') {
      return h(
        'div',
        { class: 'flex items-center justify-between gap-2 px-3 py-2 rounded-md border border-light-outline-variant bg-light-surface animate-fade-in' },
        h('span', { class: 'flex items-center gap-1.5 font-label text-label-md text-light-on-surface' }, icon('check_circle', 'text-title-md text-success icon-filled'), `${copy.mobileTitle} eklendi`),
        h('button', { type: 'button', class: 'px-2.5 py-1 rounded bg-light-surface border border-light-outline-variant font-label text-label-md text-light-on-surface', onClick: () => captureActions.clear(slot) }, 'Kaldır'),
      );
    }
    return h(
      'div',
      { class: 'flex flex-col gap-1' },
      h('button', { type: 'button', class: addClass, disabled: state.status === 'preparing', onClick: () => void chooseFile(slot) }, state.status === 'preparing' ? `${copy.mobileTitle} hazırlanıyor…` : addLabel),
      state.status === 'error' ? h('p', { class: 'px-1 font-body text-body-sm text-light-error' }, state.error?.message ?? '') : null,
    );
  }
}

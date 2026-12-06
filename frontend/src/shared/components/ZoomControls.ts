import { Component } from '@/core/component';
import { h, icon } from '@/core/dom';
import { viewActions, ZOOM_MAX, ZOOM_MIN, ZOOM_STEP } from '@/state/actions';
import { appStore } from '@/state/appState';

const ICON_BUTTON =
  'w-8 h-8 rounded-md flex items-center justify-center text-studio-muted hover:text-studio-text hover:bg-white/[0.06] active:scale-95 disabled:opacity-35 disabled:pointer-events-none transition-[background-color,color,transform] duration-state-change';

/** Uzaklaştır / %değer / yakınlaştır / kadraj — sahnenin üzerinde, modelin üstüne taşmaz. */
export class ZoomControls extends Component {
  protected render(): HTMLElement {
    const zoomOut = h('button', { type: 'button', 'aria-label': 'Uzaklaştır', title: 'Uzaklaştır', class: ICON_BUTTON, onClick: () => viewActions.zoomBy(-ZOOM_STEP) }, icon('zoom_out'));
    const zoomIn = h('button', { type: 'button', 'aria-label': 'Yakınlaştır', title: 'Yakınlaştır', class: ICON_BUTTON, onClick: () => viewActions.zoomBy(ZOOM_STEP) }, icon('zoom_in'));
    const label = h('span', { class: 'font-mono text-mono-sm text-studio-text px-1.5 w-12 text-center', 'aria-live': 'polite' });

    this.own(
      appStore.select(
        (s) => s.view.zoom,
        (zoom) => {
          label.textContent = `%${zoom}`;
          zoomOut.disabled = zoom <= ZOOM_MIN;
          zoomIn.disabled = zoom >= ZOOM_MAX;
        },
      ),
    );

    return h(
      'div',
      { role: 'group', 'aria-label': 'Sahne yakınlaştırma kontrolleri', class: 'flex items-center gap-0.5 p-1 rounded-lg bg-studio-raised/80 backdrop-blur-xl ring-1 ring-white/[0.08] shadow-float' },
      zoomOut,
      label,
      zoomIn,
      h('div', { class: 'w-px h-5 bg-white/[0.1] mx-1', 'aria-hidden': 'true' }),
      h(
        'button',
        {
          type: 'button',
          'aria-label': 'Kadrajı sıfırla',
          title: 'Kadrajı sıfırla',
          class: 'px-2 h-8 rounded-md flex items-center gap-1.5 text-studio-muted hover:text-studio-text hover:bg-white/[0.06] active:scale-95 font-label text-label-md transition-[background-color,color,transform] duration-state-change',
          onClick: () => viewActions.frame(),
        },
        icon('center_focus_strong'),
        h('span', { class: 'hidden xl:inline' }, 'Kadraj'),
      ),
    );
  }
}

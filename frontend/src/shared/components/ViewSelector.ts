import type { StandardView } from '@/contracts';
import { Component } from '@/core/component';
import { h, setClass } from '@/core/dom';
import { viewActions } from '@/state/actions';
import { appStore } from '@/state/appState';
import { slidingIndicator } from '../ui/segmented';
import { VIEW_CATALOG, VIEW_ORDER } from '../catalog';

type Variant = 'toolbar' | 'dock' | 'strip' | 'compact-strip';

/** Tüm biçimler koyu 3B sahnenin üzerinde durur. */
const CONTAINER: Record<Variant, string> = {
  toolbar: 'relative flex flex-wrap items-center gap-0.5 bg-stage-raised p-1 rounded-md border border-stage-line shadow-float',
  /** Başka bir kapsülün içinde: kendi çerçevesi yok */
  dock: 'relative flex flex-wrap items-center gap-0.5',
  strip: 'flex items-center gap-1.5 overflow-x-auto pb-1 scrollbar-none',
  'compact-strip': 'flex items-center gap-1.5 overflow-x-auto pt-3 scrollbar-none',
};

const TOOLBAR_BUTTON = 'relative z-10 px-2.5 py-1.5 rounded font-label text-label-md transition-colors duration-state-change';
const BUTTON: Record<'toolbar' | 'strip', { active: string; idle: string }> = {
  toolbar: {
    active: `${TOOLBAR_BUTTON} text-stage-ink font-semibold`,
    idle: `${TOOLBAR_BUTTON} text-stage-muted hover:text-stage-text hover:bg-stage-hover`,
  },
  strip: {
    active: 'shrink-0 px-3 py-1.5 rounded-full border border-stage-accent bg-stage-accent text-stage-ink font-label text-label-md font-semibold transition-colors duration-state-change',
    idle: 'shrink-0 px-3 py-1.5 rounded-full bg-stage-raised border border-stage-line font-label text-label-md text-stage-muted active:bg-stage-hover transition-colors duration-state-change',
  },
};

/** Altı standart görünüm düğmesi (F10). Seçim tüm sahnelere uygulanır. */
export class ViewSelector extends Component<{ variant: Variant; label?: string }> {
  protected render(): HTMLElement {
    const { variant } = this.props;
    const segmented = variant === 'toolbar' || variant === 'dock';
    const style = BUTTON[segmented ? 'toolbar' : 'strip'];
    const buttons = new Map<StandardView, HTMLButtonElement>();

    const container = h('div', {
      role: 'group',
      'aria-label': this.props.label ?? 'Standart kamera görünümleri',
      class: CONTAINER[variant],
    });
    for (const view of VIEW_ORDER) {
      const btn = h(
        'button',
        { type: 'button', onClick: () => viewActions.setView(view) },
        h('span', null, VIEW_CATALOG[view].short),
      );
      buttons.set(view, btn);
      container.appendChild(btn);
    }

    // Araç çubuğunda seçim göstergesi kamera ile birlikte yeni açıya kayar.
    const indicator = segmented ? slidingIndicator(container, 'rounded bg-stage-accent') : null;
    if (indicator) this.own(indicator.dispose);

    this.own(
      appStore.select(
        (s) => s.view.view,
        (current) => {
          for (const [view, btn] of buttons) {
            const active = view === current;
            setClass(btn, active ? style.active : style.idle);
            btn.setAttribute('aria-pressed', String(active));
          }
          // Serbest açıda gösterge gizlenir: hiçbir standart görünüm seçili değildir.
          indicator?.move(current === 'free' ? null : buttons.get(current) ?? null);
          if (!segmented && current !== 'free') revealInStrip(container, buttons.get(current));
        },
      ),
    );
    return container;
  }
}

/** Şerit kaydırılabilirse seçili düğmeyi görünür alana getirir (sayfayı dikey kaydırmadan). */
function revealInStrip(strip: HTMLElement, btn: HTMLElement | undefined): void {
  if (!btn) return;
  requestAnimationFrame(() => {
    if (!strip.isConnected) return;
    const left = btn.offsetLeft - strip.offsetLeft;
    const right = left + btn.offsetWidth;
    if (left < strip.scrollLeft) strip.scrollTo({ left: Math.max(0, left - 16), behavior: 'smooth' });
    else if (right > strip.scrollLeft + strip.clientWidth) strip.scrollTo({ left: right - strip.clientWidth + 16, behavior: 'smooth' });
  });
}

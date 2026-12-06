import type { ToolSpec } from '@/contracts';
import { Component } from '@/core/component';
import { h, setClass, cx } from '@/core/dom';
import { editorActions } from '@/state/actions';
import { appStore } from '@/state/appState';
import { TOOL_UI } from '../catalog';
import { formatBound, formatToolValue, zeroLabel, zeroTickPercent } from '../format';
import { badge } from '../ui/badge';
import { bindToolSlider, paintSliderFill } from './sliderBinding';

/**
 * Gece stüdyosunda araç satırı: kart değil, panelin içinde ince çizgiyle ayrılan satır. Seçili satır
 * petrol ışıkla belirir (fotoğraf levhalarındaki seçim diliyle aynı).
 */
const ROW_BASE =
  'tool-card relative px-4 pt-3.5 pb-3 rounded-xl cursor-pointer ring-1 ring-inset transition-[background-color,box-shadow] duration-surface-enter ease-out-expo';
const CARD_ACTIVE = `${ROW_BASE} bg-stage-accent/[0.07] ring-stage-accent/35 shadow-[0_10px_30px_-18px_rgb(124_202_216/0.55)]`;
const CARD_IDLE = `${ROW_BASE} ring-transparent hover:bg-white/[0.03] hover:ring-white/[0.07]`;

/** Masaüstü araç satırı: etiket, anlık değer, sıfır çizgili kaydırıcı ve uç değerler (F6). */
export class ToolSliderCard extends Component<{ spec: ToolSpec }> {
  protected render(): HTMLElement {
    const { spec } = this.props;
    const value = h('span', { class: 'font-mono text-mono-md tabular-nums w-20 text-right' });
    const selectedBadge = badge('Seçili', 'studio-accent', 'px-1.5 py-px rounded font-label text-label-sm animate-pop-in');
    const slider = h('input', {
      type: 'range',
      min: spec.min,
      max: spec.max,
      step: TOOL_UI[spec.id].step,
      value: 0,
      class: 'studio-slider relative z-10 w-full',
      'aria-label': spec.label,
      'aria-valuetext': formatToolValue(0, spec.unit),
    });
    this.own(bindToolSlider(slider, () => spec.id));

    const card = h(
      'div',
      {
        class: CARD_IDLE,
        dataset: { toolId: spec.id },
        onClick: () => editorActions.selectTool(spec.id),
      },
      h(
        'div',
        { class: 'flex items-center justify-between gap-2 mb-1.5' },
        h('div', { class: 'flex items-center gap-2 min-w-0' }, h('span', { class: 'font-label text-label-lg font-medium text-studio-text truncate' }, spec.label), selectedBadge),
        value,
      ),
      h(
        'div',
        { class: 'relative pt-1 pb-1.5' },
        h('div', {
          class: 'absolute top-[5px] w-px h-[14px] bg-white/25 -translate-x-1/2 pointer-events-none',
          style: { left: `calc(9px + ${zeroTickPercent(spec) / 100} * (100% - 18px))` },
          'aria-hidden': 'true',
        }),
        slider,
      ),
      h(
        'div',
        { class: 'flex items-center justify-between text-studio-faint font-mono text-mono-sm tabular-nums' },
        h('span', null, formatBound(spec.min, spec.unit)),
        h('span', null, zeroLabel(spec.unit)),
        h('span', null, formatBound(spec.max, spec.unit)),
      ),
    );

    this.own(
      appStore.select(
        (s) => s.editor.parameters[spec.id],
        (current) => {
          const text = formatToolValue(current, spec.unit);
          value.textContent = text;
          setClass(value, cx('font-mono text-mono-md tabular-nums w-20 text-right transition-colors duration-state-change', current !== 0 ? 'text-stage-accent' : 'text-studio-faint'));
          if (Number(slider.value) !== current) slider.value = String(current);
          slider.classList.toggle('is-neutral', current === 0);
          paintSliderFill(slider, spec.min, spec.max, current);
          slider.setAttribute('aria-valuetext', text);
        },
      ),
    );
    this.own(
      appStore.select(
        (s) => s.editor.activeTool === spec.id,
        (active) => {
          setClass(card, active ? CARD_ACTIVE : CARD_IDLE);
          selectedBadge.hidden = !active;
        },
      ),
    );
    return card;
  }
}

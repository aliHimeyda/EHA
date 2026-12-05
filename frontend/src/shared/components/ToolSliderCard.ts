import type { ToolSpec } from '@/contracts';
import { Component } from '@/core/component';
import { h, setClass, cx } from '@/core/dom';
import { editorActions } from '@/state/actions';
import { appStore } from '@/state/appState';
import { TOOL_UI } from '../catalog';
import { formatBound, formatToolValue, zeroLabel, zeroTickPercent } from '../format';
import { badge } from '../ui/badge';
import { bindToolSlider, paintSliderFill } from './sliderBinding';

const CARD_BASE = 'tool-card relative p-3.5 rounded-md border cursor-pointer transition-[background-color,border-color,box-shadow] duration-surface-enter ease-out-expo';
const CARD_ACTIVE = `${CARD_BASE} border-light-primary bg-light-primary-soft shadow-raised`;
const CARD_IDLE = `${CARD_BASE} border-light-outline-variant bg-light-surface shadow-card hover:border-light-outline hover:shadow-raised`;

/** Masaüstü araç paneli kartı: etiket, anlık değer, sıfır çizgili kaydırıcı ve uç değerler (F6). */
export class ToolSliderCard extends Component<{ spec: ToolSpec }> {
  protected render(): HTMLElement {
    const { spec } = this.props;
    const value = h('span', { class: 'font-mono text-mono-md tabular-nums w-20 text-right' });
    const selectedBadge = badge('Seçili', 'secondary', 'px-1.5 py-px rounded font-label text-label-sm uppercase tracking-wide animate-pop-in');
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
        h('div', { class: 'flex items-center gap-2 min-w-0' }, h('span', { class: 'font-label text-label-lg font-semibold text-light-on-surface truncate' }, spec.label), selectedBadge),
        value,
      ),
      h(
        'div',
        { class: 'relative pt-1 pb-1.5' },
        h('div', {
          class: 'absolute top-[5px] w-px h-[14px] bg-light-outline -translate-x-1/2 pointer-events-none',
          style: { left: `calc(9px + ${zeroTickPercent(spec) / 100} * (100% - 18px))` },
          'aria-hidden': 'true',
        }),
        slider,
      ),
      h(
        'div',
        { class: 'flex items-center justify-between text-light-on-surface-variant font-mono text-mono-sm tabular-nums' },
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
          setClass(value, cx('font-mono text-mono-md tabular-nums w-20 text-right', current !== 0 ? 'text-light-primary' : 'text-light-on-surface-variant'));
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

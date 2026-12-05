import type { NoseToolId } from '@/contracts';
import { Component } from '@/core/component';
import { h, setClass } from '@/core/dom';
import { TOOL_SPECS } from '@/nose';
import { editorActions } from '@/state/actions';
import { appStore } from '@/state/appState';
import { toolSpec } from '@/state/selectors';
import { TOOL_UI } from '@/shared/catalog';
import { bindToolSlider, paintSliderFill } from '@/shared/components/sliderBinding';
import { formatBound, formatToolValue, zeroLabel, zeroTickPercent } from '@/shared/format';

const PILL = 'shrink-0 px-3.5 py-2 rounded-full font-label text-label-md transition-[background-color,color,transform] duration-state-change active:scale-95';
const PILL_ACTIVE = `${PILL} bg-light-primary text-light-on-primary font-semibold shadow-btn`;
const PILL_IDLE = `${PILL} bg-light-surface-container text-light-on-surface-variant`;

/** Mobil alt panel: araç şeridi + tek elle kullanılabilir büyük kaydırıcı. */
export class MobileToolPanel extends Component<{ actions?: HTMLElement }> {
  private revealActivePill: () => void = () => {};

  protected override onAttach(): void {
    this.revealActivePill();
  }

  protected render(): HTMLElement {
    const pills = new Map<NoseToolId, HTMLButtonElement>();
    const strip = h('div', { class: 'flex items-center gap-1.5 overflow-x-auto pb-1 scrollbar-none', role: 'tablist', 'aria-label': 'Burun araçları' });
    for (const spec of TOOL_SPECS) {
      const pill = h('button', { type: 'button', role: 'tab', class: PILL_IDLE, onClick: () => editorActions.selectTool(spec.id) }, TOOL_UI[spec.id].short);
      pills.set(spec.id, pill);
      strip.appendChild(pill);
    }

    // Yalnız şeridi yatay kaydırır; scrollIntoView sayfayı da dikey kaydırabilirdi.
    this.revealActivePill = () => {
      const pill = pills.get(appStore.get().editor.activeTool);
      if (!pill || !strip.isConnected) return;
      const left = pill.offsetLeft - strip.offsetLeft;
      const right = left + pill.offsetWidth;
      if (left < strip.scrollLeft) strip.scrollLeft = Math.max(0, left - 16);
      else if (right > strip.scrollLeft + strip.clientWidth) strip.scrollLeft = right - strip.clientWidth + 16;
    };

    const name = h('span', { class: 'font-label text-label-lg font-semibold text-light-on-surface' });
    const value = h('span', { class: 'font-mono text-mono-md w-20 text-right' });
    const zeroTick = h('div', { class: 'absolute top-[13px] w-px h-[18px] bg-light-outline -translate-x-1/2 pointer-events-none', 'aria-hidden': 'true' });
    const slider = h('input', { type: 'range', class: 'studio-slider studio-slider--touch relative z-10 w-full' });
    const minLabel = h('span');
    const zero = h('span');
    const maxLabel = h('span');
    this.own(bindToolSlider(slider, () => appStore.get().editor.activeTool));

    const paintValue = () => {
      const { activeTool, parameters } = appStore.get().editor;
      const spec = toolSpec(activeTool);
      const current = parameters[activeTool];
      const text = formatToolValue(current, spec.unit);
      value.textContent = text;
      setClass(value, `font-mono text-mono-md w-20 text-right transition-colors duration-state-change ${current !== 0 ? 'text-light-primary' : 'text-light-on-surface-variant'}`);
      if (Number(slider.value) !== current) slider.value = String(current);
      slider.classList.toggle('is-neutral', current === 0);
      paintSliderFill(slider, spec.min, spec.max, current);
      slider.setAttribute('aria-valuetext', text);
    };

    this.own(
      appStore.select(
        (s) => s.editor.activeTool,
        (activeTool) => {
          const spec = toolSpec(activeTool);
          for (const [id, pill] of pills) {
            setClass(pill, id === activeTool ? PILL_ACTIVE : PILL_IDLE);
            pill.setAttribute('aria-selected', String(id === activeTool));
          }
          this.revealActivePill();
          name.textContent = spec.label;
          slider.min = String(spec.min);
          slider.max = String(spec.max);
          slider.step = String(TOOL_UI[spec.id].step);
          slider.setAttribute('aria-label', spec.label);
          zeroTick.style.left = `calc(13px + ${zeroTickPercent(spec) / 100} * (100% - 26px))`;
          minLabel.textContent = formatBound(spec.min, spec.unit);
          zero.textContent = zeroLabel(spec.unit);
          maxLabel.textContent = formatBound(spec.max, spec.unit);
          paintValue();
        },
      ),
    );
    this.own(appStore.select((s) => s.editor.parameters, paintValue, { immediate: false }));

    return h(
      'section',
      {
        'aria-label': 'Aktif burun aracı',
        class: 'relative bg-light-surface rounded-t-xl shadow-sheet p-4 pt-5 flex flex-col gap-4 z-20',
        style: { paddingBottom: 'max(16px, env(safe-area-inset-bottom))' },
      },
      h('span', { class: 'absolute top-2 left-1/2 -translate-x-1/2 w-9 h-1 rounded-full bg-light-surface-container-highest', 'aria-hidden': 'true' }),
      strip,
      h(
        'div',
        { class: 'p-4 rounded-lg bg-light-primary-soft border border-light-primary/30' },
        h('div', { class: 'flex items-center justify-between gap-2 mb-2' }, name, value),
        h('div', { class: 'relative py-2' }, zeroTick, slider),
        h('div', { class: 'flex items-center justify-between text-light-on-surface-variant font-mono text-mono-sm tabular-nums' }, minLabel, zero, maxLabel),
      ),
      this.props.actions ?? null,
    );
  }
}

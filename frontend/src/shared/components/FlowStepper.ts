import { router } from '@/app/router';
import { Component } from '@/core/component';
import { h, icon, cx } from '@/core/dom';
import type { RoutePath } from '@/core/router';
import { sessionManager } from '@/model/sessionManager';
import { appStore, type ReconstructionState } from '@/state/appState';

type StepPath = Exclude<RoutePath, '/processing' | '/camera'>;

const STEPS: { path: StepPath; number: number; label: string }[] = [
  { path: '/upload', number: 1, label: 'Fotoğraflar' },
  { path: '/editor', number: 2, label: '3B Düzenleme' },
  { path: '/compare', number: 3, label: 'Karşılaştırma' },
];

/** Akış üzerindeki konum: 0 = fotoğraflar, 1 = düzenleme, 2 = karşılaştırma; işlem sırasında 0…1 arası. */
const STEP_INDEX: Record<RoutePath, number> = { '/upload': 0, '/camera': 0, '/processing': 1, '/editor': 1, '/compare': 2 };

/** Sayfalar arasında taşınan son durum: yeni sayfadaki adım çubuğu buradan canlanarak gelir. */
let lastIndex: number | null = null;
let lastPosition: number | null = null;

const EASE = 'cubic-bezier(0.16, 1, 0.3, 1)';

export interface FlowStepperProps {
  active: RoutePath;
  tone: 'light' | 'dark';
  /** Mobil: yalnızca etkin adımın adı görünür. */
  compact?: boolean;
}

/**
 * Ekranın başında duran akış göstergesi (üst çubuğun yerine).
 *  - Seçim hapı önceki adımdan yeni adıma kayar.
 *  - Adımlar arasındaki çizgi, akışta ilerledikçe dolar; model hazırlanırken 1→2 çizgisi
 *    gerçek ilerlemeyle dolar ve üzerinde akış deseni döner.
 */
export class FlowStepper extends Component<FlowStepperProps> {
  private indicator!: HTMLElement;
  private readonly items: HTMLElement[] = [];
  private readonly fills: HTMLElement[] = [];
  private readonly flows: HTMLElement[] = [];
  private resizeObserver: ResizeObserver | null = null;

  protected render(): HTMLElement {
    const { tone, compact } = this.props;
    const steps = h('div', { class: 'relative flex items-center' });
    this.indicator = h('span', {
      class: 'absolute top-0 left-0 rounded-full bg-[color:var(--fs-soft)] pointer-events-none',
      'aria-hidden': 'true',
      style: { opacity: '0' },
    });
    steps.appendChild(this.indicator);

    STEPS.forEach((_step, index) => {
      if (index > 0) {
        const fill = h('span', { class: 'absolute inset-0 origin-left rounded-full bg-[color:var(--fs-accent)]', style: { transform: 'scaleX(0)' } });
        const flow = h('span', { class: 'absolute inset-0 fs-flow', hidden: true });
        this.fills.push(fill);
        this.flows.push(flow);
        steps.appendChild(
          h('span', { class: cx('relative h-[2px] rounded-full overflow-hidden bg-[color:var(--fs-track)] shrink-0', compact ? 'w-5 mx-0.5' : 'w-8 mx-1'), 'aria-hidden': 'true' }, flow, fill),
        );
      }
      const item = h('span');
      this.items.push(item);
      steps.appendChild(item);
    });

    this.paintSteps();
    this.own(sessionManager.onChange(() => this.paintSteps()));

    const brand = h(
      'a',
      {
        href: '#/upload',
        title: '3B Burun Simülasyonu',
        'aria-label': '3B Burun Simülasyonu — fotoğraflara dön',
        class: 'group/brand flex items-center gap-2.5 pl-0.5 pr-1 rounded-full shrink-0',
      },
      h(
        'span',
        {
          class:
            'w-8 h-8 rounded-full bg-[color:var(--fs-accent)] text-[color:var(--fs-accent-ink)] flex items-center justify-center transition-transform duration-surface-enter ease-out-expo group-hover/brand:rotate-[-14deg] group-hover/brand:scale-105',
        },
        icon('view_in_ar', 'text-title-md'),
      ),
      compact ? null : h('span', { class: 'hidden xl:inline font-headline text-label-lg font-semibold whitespace-nowrap' }, '3B Burun Simülasyonu'),
    );

    return h(
      'nav',
      {
        'aria-label': 'Çalışma adımları',
        'data-tone': tone,
        class: 'flow-stepper inline-flex items-center gap-1 p-1.5 rounded-full border animate-rise-in',
      },
      brand,
      h('span', { class: cx('w-px h-5 bg-[color:var(--fs-border)] shrink-0', compact ? 'mx-0.5' : 'mx-1.5'), 'aria-hidden': 'true' }),
      steps,
    );
  }

  protected override onAttach(): void {
    const target = this.currentIndex();
    const position = this.currentPosition(appStore.get().reconstruction);

    // Önce önceki sayfadaki durumu çiz, sonraki karede yeni duruma kaydır.
    this.placeIndicator(lastIndex ?? target, false);
    this.paintFills(lastPosition ?? position, false);
    requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        if (this.isDestroyed) return;
        this.placeIndicator(target, true);
        this.paintFills(position, true);
        lastIndex = target;
        lastPosition = position;
      }),
    );

    if (this.props.active === '/processing') {
      this.own(
        appStore.select(
          (s) => s.reconstruction,
          (r) => {
            const next = this.currentPosition(r);
            this.paintFills(next, true);
            lastPosition = next;
            this.paintSteps();
          },
          { immediate: false },
        ),
      );
    }

    this.resizeObserver = new ResizeObserver(() => this.placeIndicator(this.currentIndex(), false));
    this.resizeObserver.observe(this.element);
    this.own(() => this.resizeObserver?.disconnect());
  }

  private currentIndex(): number {
    return STEP_INDEX[this.props.active];
  }

  /** Çizgilerin doluluğu: işlem sırasında 1→2 çizgisi aşama ilerlemesini izler. */
  private currentPosition(r: ReconstructionState): number {
    if (this.props.active !== '/processing') return STEP_INDEX[this.props.active];
    if (r.status === 'ready') return 1;
    const order = ['check', 'geometry', 'texture', 'editor'] as const;
    const done = order.reduce((sum, id) => sum + (r.stages[id] === 'done' ? 1 : r.stages[id] === 'active' ? 0.5 : 0), 0);
    return Math.min(0.96, done / order.length);
  }

  private paintFills(position: number, animate: boolean): void {
    const processing = this.props.active === '/processing' && appStore.get().reconstruction.status === 'running';
    this.fills.forEach((fill, i) => {
      fill.style.transition = animate ? `transform 700ms ${EASE}` : 'none';
      fill.style.transform = `scaleX(${Math.max(0, Math.min(1, position - i))})`;
      this.flows[i]!.hidden = !(processing && i === 0);
    });
  }

  private placeIndicator(index: number, animate: boolean): void {
    const item = this.items[index];
    if (!item || item.offsetWidth === 0) return;
    const ind = this.indicator;
    ind.style.transition = animate ? `transform 520ms ${EASE}, width 520ms ${EASE}, opacity 200ms ease-out` : 'none';
    ind.style.width = `${item.offsetWidth}px`;
    ind.style.height = `${item.offsetHeight}px`;
    ind.style.transform = `translate(${item.offsetLeft}px, ${item.offsetTop}px)`;
    ind.style.opacity = '1';
  }

  private paintSteps(): void {
    const { active, compact } = this.props;
    const activeIndex = this.currentIndex();
    const processing = active === '/processing';
    const failed = processing && appStore.get().reconstruction.status === 'failed';

    STEPS.forEach((step, index) => {
      const isActive = index === activeIndex;
      const passed = index < activeIndex;
      const enterable = !isActive && router.canEnter(step.path);

      let numberClass: string;
      let numberContent: Node | string;
      if (isActive && processing) {
        numberClass = failed ? 'bg-studio-warn text-studio-bg' : 'bg-[color:var(--fs-accent)] text-[color:var(--fs-accent-ink)]';
        numberContent = failed ? icon('priority_high', 'text-[14px]') : icon('progress_activity', 'text-[14px] animate-spin');
      } else if (isActive) {
        numberClass = 'bg-[color:var(--fs-accent)] text-[color:var(--fs-accent-ink)] fs-number-active';
        numberContent = String(step.number);
      } else if (passed) {
        numberClass = 'bg-[color:var(--fs-soft)] text-[color:var(--fs-accent)]';
        numberContent = icon('check', 'text-[14px] animate-pop-in');
      } else {
        numberClass = 'border border-[color:var(--fs-border)] text-[color:var(--fs-muted)] group-hover/step:border-[color:var(--fs-accent)] group-hover/step:text-[color:var(--fs-accent)]';
        numberContent = String(step.number);
      }

      const number = h(
        'span',
        { class: cx('w-6 h-6 rounded-full flex items-center justify-center font-mono text-[11px] leading-none shrink-0 transition-colors duration-state-change', numberClass), 'aria-hidden': 'true' },
        numberContent,
      );
      const label = h(
        'span',
        {
          class: cx(
            'font-label text-label-md whitespace-nowrap transition-colors duration-state-change',
            isActive ? 'font-semibold text-[color:var(--fs-text)]' : 'text-[color:var(--fs-muted)] group-hover/step:text-[color:var(--fs-text)]',
            compact && !isActive && 'sr-only',
          ),
        },
        step.label,
      );

      const base = cx('group/step relative z-10 flex items-center gap-2 h-8 rounded-full', compact && !isActive ? 'px-1' : 'pl-1 pr-3');
      const next = enterable
        ? h('a', { href: `#${step.path}`, class: cx(base, 'hover:bg-[color:var(--fs-hover)] transition-colors duration-state-change') }, number, label)
        : h(
            'span',
            { class: cx(base, !isActive && 'opacity-60 cursor-not-allowed'), 'aria-current': isActive ? 'step' : null, 'aria-disabled': !isActive ? 'true' : null },
            number,
            label,
          );
      this.items[index]!.replaceWith(next);
      this.items[index] = next;
    });
    if (this.isAttached) this.placeIndicator(activeIndex, false);
  }
}

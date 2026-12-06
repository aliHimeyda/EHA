import type { CompareMode } from '@/contracts';
import { Component } from '@/core/component';
import { breakpoints } from '@/core/breakpoint';
import { h, icon, setClass } from '@/core/dom';
import { compareActions } from '@/state/actions';
import { appStore } from '@/state/appState';
import { FlowStepper } from '@/shared/components/FlowStepper';
import { ViewSelector } from '@/shared/components/ViewSelector';
import { button } from '@/shared/ui/button';
import { slidingIndicator } from '@/shared/ui/segmented';
import { openExportModal } from '../export/ExportModal';
import { CompareStage } from './CompareStage';
import { compareSummary } from './compareSummary';

const defaultMode = (): CompareMode => (breakpoints.isMobile ? 'wipe' : 'side_by_side');
const currentMode = (): CompareMode => appStore.get().compare.mode ?? defaultMode();

/** 3. adım — öncesi / sonrası karşılaştırma. */
export class ComparePage extends Component {
  private stage: CompareStage | null = null;
  private stageHost: HTMLElement | null = null;

  protected render(): HTMLElement {
    const root = breakpoints.isMobile ? this.renderMobile() : this.renderDesktop();
    this.own(
      appStore.select(
        currentMode,
        (mode) => this.mountStage(mode),
      ),
    );
    return root;
  }

  private mountStage(mode: CompareMode): void {
    if (!this.stageHost) return;
    this.removeChild(this.stage);
    this.stage = new CompareStage({ mode, layout: breakpoints.isMobile ? 'mobile' : 'desktop' });
    this.mountChild(this.stage, this.stageHost);
  }

  /** Karşılaştırma biçimi: koyu sahnede, seçili sekmenin arkasında kayan gösterge. */
  private modeTabs(mobile: boolean): HTMLElement {
    const tabs: { mode: CompareMode; label: string; icon: string }[] = mobile
      ? [
          { mode: 'wipe', label: 'Perdeli', icon: 'compare' },
          { mode: 'side_by_side', label: 'Yan yana', icon: 'view_column_2' },
        ]
      : [
          { mode: 'side_by_side', label: 'Yan yana', icon: 'view_column_2' },
          { mode: 'wipe', label: 'Perdeli', icon: 'compare' },
        ];

    const base = 'relative z-10 inline-flex items-center justify-center gap-1.5 rounded-md font-label text-label-md transition-colors duration-state-change';
    const styles = {
      active: `${base} ${mobile ? 'py-2' : 'px-3 py-1.5'} text-stage-ink font-semibold`,
      idle: `${base} ${mobile ? 'py-2' : 'px-3 py-1.5'} text-studio-muted hover:text-studio-text hover:bg-white/[0.06]`,
    };

    const buttons = tabs.map((tab) =>
      h('button', { type: 'button', role: 'tab', onClick: () => compareActions.setMode(tab.mode) }, icon(tab.icon, 'text-title-md'), h('span', null, tab.label)),
    );
    const list = h(
      'div',
      {
        role: 'tablist',
        'aria-label': 'Karşılaştırma biçimi',
        class: mobile
          ? 'relative flex-1 grid grid-cols-2 p-1 rounded-lg bg-studio-raised/80 backdrop-blur-xl ring-1 ring-white/[0.08] shadow-float'
          : 'relative inline-flex items-center gap-0.5',
      },
      buttons,
    );
    const indicator = slidingIndicator(list, 'rounded-md bg-stage-accent');
    this.own(indicator.dispose);

    this.own(
      appStore.select(currentMode, (mode) =>
        buttons.forEach((btn, i) => {
          const active = tabs[i]!.mode === mode;
          setClass(btn, active ? styles.active : styles.idle);
          btn.setAttribute('aria-selected', String(active));
          if (active) indicator.move(btn);
        }),
      ),
    );
    return list;
  }

  private summaryChip(text: (s: ReturnType<typeof appStore.get>) => string, extra: string): HTMLElement {
    const chip = h('span', { class: `rounded-full bg-stage-accent/[0.1] ring-1 ring-inset ring-stage-accent/30 text-stage-accent font-label text-label-md tabular-nums ${extra}` });
    this.own(
      appStore.select(text, (value) => {
        chip.textContent = value;
      }),
    );
    return chip;
  }

  // ------------------------------------------------------------ Masaüstü

  private renderDesktop(): HTMLElement {
    this.stageHost = h('div', { class: 'flex-1 flex flex-col min-h-0' });
    const divider = () => h('span', { class: 'w-px h-6 bg-white/[0.1] shrink-0', 'aria-hidden': 'true' });

    return h(
      'main',
      { class: 'studio-ground on-stage relative isolate min-h-screen flex flex-col gap-5 p-4 lg:p-6 text-studio-text' },
      h('div', { class: 'flex justify-center' }, this.child(new FlowStepper({ active: '/compare', tone: 'dark' })).element),
      h(
        'div',
        { class: 'mt-4 flex flex-col items-center gap-3 text-center animate-rise-in [animation-delay:60ms]' },
        h('h1', { class: 'font-display font-medium text-[34px] leading-[40px] tracking-[-0.03em] text-studio-text' }, 'Öncesi / Sonrası Karşılaştırması'),
        this.summaryChip((s) => compareSummary(s).header, 'px-3 py-1'),
      ),
      this.stageHost,
      // Alt kontrol rıhtımı: biçim | açı | dışa aktar
      h(
        'div',
        { class: 'flex justify-center animate-rise-in [animation-delay:160ms]' },
        h(
          'div',
          { class: 'flex flex-wrap items-center justify-center gap-2 p-1.5 rounded-xl bg-studio-raised/80 backdrop-blur-xl ring-1 ring-white/[0.08] shadow-float' },
          this.modeTabs(false),
          divider(),
          this.child(new ViewSelector({ variant: 'dock', label: 'Karşılaştırma kamera açısı' })).element,
          divider(),
          button({
            variant: 'accent',
            icon: 'download',
            label: 'Dışa aktar',
            labelClass: 'font-label text-label-md font-semibold',
            className: 'px-4 py-1.5 rounded-md',
            onClick: () => openExportModal('Karşılaştırmaya dön'),
          }),
        ),
      ),
    );
  }

  // ------------------------------------------------------------ Mobil

  private renderMobile(): HTMLElement {
    this.stageHost = h('div', { class: 'flex-1 flex flex-col' });

    return h(
      'div',
      { class: 'studio-ground on-stage text-studio-text' },
      h(
        'main',
        { class: 'relative isolate min-h-[100dvh] flex flex-col gap-3 max-w-md mx-auto px-4 pt-3', style: { paddingBottom: 'max(16px, env(safe-area-inset-bottom))' } },
        h('div', { class: 'flex justify-center' }, this.child(new FlowStepper({ active: '/compare', tone: 'dark', compact: true })).element),
        h('div', { class: 'flex items-center gap-2 animate-rise-in [animation-delay:60ms]' }, this.modeTabs(true), this.summaryChip((s) => compareSummary(s).compact, 'px-3 py-2 whitespace-nowrap')),
        this.stageHost,
        this.child(new ViewSelector({ variant: 'compact-strip', label: 'Karşılaştırma kamera açısı' })).element,
        button({
          variant: 'accent',
          icon: 'download',
          label: 'Dışa aktar',
          labelClass: 'font-label text-[15px] leading-5 font-semibold',
          className: 'w-full px-4 py-3.5 rounded-lg',
          onClick: () => openExportModal('Karşılaştırmaya dön'),
        }),
      ),
    );
  }
}

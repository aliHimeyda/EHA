import { router } from '@/app/router';
import { Component } from '@/core/component';
import { breakpoints } from '@/core/breakpoint';
import { h, icon } from '@/core/dom';
import { modalManager } from '@/core/modalManager';
import { isNearKnownLimit, TOOL_SPECS } from '@/nose';
import { editorActions } from '@/state/actions';
import { appStore } from '@/state/appState';
import { changedTools, toolSpec } from '@/state/selectors';
import { viewLabel } from '@/shared/catalog';
import { ambientBackdrop } from '@/shared/components/AmbientBackdrop';
import { FlowStepper } from '@/shared/components/FlowStepper';
import { ToolSliderCard } from '@/shared/components/ToolSliderCard';
import { ViewportHost } from '@/shared/components/ViewportHost';
import { ViewSelector } from '@/shared/components/ViewSelector';
import { ZoomControls } from '@/shared/components/ZoomControls';
import { formatToolValue } from '@/shared/format';
import { button, updateButton } from '@/shared/ui/button';
import { badge, badgeClass } from '@/shared/ui/badge';
import { DISPLAY_MODES, getDisplayMode, isDisplayMode, setDisplayMode } from '@/services/displayMode';
import { startReconstruction } from '@/services/reconstructionFlow';
import { openExportModal } from '../export/ExportModal';
import { MobileToolPanel } from './MobileToolPanel';

const hasChanges = () => changedTools(appStore.get().editor.parameters).length > 0;

/** 2. adım — 3B düzenleme (F5, F6, F7, F10, F11). */
export class EditorPage extends Component {
  protected render(): HTMLElement {
    this.bindShortcuts();
    return breakpoints.isMobile ? this.renderMobile() : this.renderDesktop();
  }

  /** Ctrl/Cmd+Z → geri al */
  private bindShortcuts(): void {
    this.listen(document, 'keydown', (event) => {
      if (modalManager.isOpen) return;
      if ((event.ctrlKey || event.metaKey) && !event.shiftKey && event.key.toLowerCase() === 'z') {
        event.preventDefault();
        editorActions.undo();
      }
    });
  }

  private bindUndoReset(undo: HTMLElement, reset: HTMLElement): void {
    this.own(appStore.select((s) => s.editor.history.length === 0, (empty) => updateButton(undo, { disabled: empty })));
    this.own(
      appStore.select(
        (s) => s.editor.parameters,
        () => updateButton(reset, { disabled: !hasChanges() }),
      ),
    );
  }

  // ------------------------------------------------------------ Ortak parçalar

  /** Sahnenin üstündeki geri al / sıfırla kapsülü */
  private historyControls(compact: boolean): HTMLElement {
    const undo = button({
      variant: 'stage',
      icon: 'undo',
      label: compact ? undefined : 'Geri al',
      labelClass: 'font-label text-label-md',
      ariaLabel: 'Geri al',
      className: compact ? 'w-9 h-9 rounded-full' : 'px-3 h-9 rounded-full',
      attrs: { title: 'Geri al (Ctrl+Z)' },
      onClick: () => editorActions.undo(),
    });
    const reset = button({
      variant: 'stage',
      icon: 'restart_alt',
      iconClass: 'text-title-md transition-transform duration-surface-enter ease-out-expo group-hover/btn:-rotate-180',
      label: compact ? undefined : 'Tümünü sıfırla',
      labelClass: 'font-label text-label-md',
      ariaLabel: 'Tümünü sıfırla',
      className: compact ? 'w-9 h-9 rounded-full' : 'px-3 h-9 rounded-full',
      onClick: () => editorActions.resetAll(),
    });
    this.bindUndoReset(undo, reset);
    return h('div', { class: 'flex items-center gap-1.5 shrink-0' }, this.displayModeControl(compact), undo, reset);
  }

  /**
   * Görünüm modu seçici. Mod modeli üretirken uygulanır: değişince aynı fotoğraflarla model
   * yeniden üretilir (burun ayarları sıfırlanır, önce onay istenir).
   */
  private displayModeControl(compact: boolean): HTMLElement {
    const current = getDisplayMode();
    const select = h(
      'select',
      {
        class: `h-9 rounded-full bg-stage-raised border border-stage-line shadow-float font-label text-label-md text-stage-text cursor-pointer ${compact ? 'px-2 max-w-[7.5rem]' : 'px-3'}`,
        'aria-label': 'Görünüm modu',
        title: 'Görünüm modu — değişince model aynı fotoğraflarla yeniden üretilir',
      },
      current ? null : h('option', { value: '', disabled: true, selected: true }, 'Görünüm: sunucu ayarı'),
      DISPLAY_MODES.map((m) =>
        h('option', { value: m.value, title: m.hint, selected: m.value === current }, compact ? m.label : `Görünüm: ${m.label}`),
      ),
    ) as HTMLSelectElement;
    this.listen(select, 'change', () => {
      const chosen = select.value;
      if (!isDisplayMode(chosen)) return;
      const ok = window.confirm(
        'Model bu görünüm moduyla aynı fotoğraflardan yeniden üretilecek (1–2 dakika). Burun ayarların sıfırlanır. Devam edilsin mi?',
      );
      if (!ok) {
        select.value = current ?? '';
        return;
      }
      setDisplayMode(chosen);
      void startReconstruction();
    });
    return select;
  }

  /** Aktif açı rozeti; açı değişince yumuşakça yenilenir. */
  private angleChip(extra: string): { chip: HTMLElement; label: HTMLElement } {
    const label = h('span', { class: 'font-label text-label-md font-semibold text-stage-text whitespace-nowrap' });
    this.own(
      appStore.select(
        (s) => s.view.view,
        (view) => {
          label.textContent = viewLabel(view);
          label.classList.remove('animate-fade-in');
          void label.offsetWidth;
          label.classList.add('animate-fade-in');
        },
      ),
    );
    const chip = h(
      'div',
      { class: `inline-flex items-center gap-2.5 rounded-full bg-stage-raised border border-stage-line shadow-float min-w-0 ${extra}` },
      h('span', { class: 'relative flex w-2 h-2 shrink-0', 'aria-hidden': 'true' },
        h('span', { class: 'absolute inset-0 rounded-full bg-stage-accent opacity-60 animate-ping' }),
        h('span', { class: 'relative w-2 h-2 rounded-full bg-stage-accent' }),
      ),
      label,
    );
    return { chip, label };
  }

  // ------------------------------------------------------------ Masaüstü

  private renderDesktop(): HTMLElement {
    const { chip } = this.angleChip('px-3.5 py-2');
    const toolName = h('span', { class: 'font-label text-label-md text-stage-muted truncate' });
    const toolValue = h('span', { class: 'font-mono text-mono-sm text-stage-accent whitespace-nowrap' });
    chip.append(h('span', { class: 'w-px h-3.5 bg-stage-line shrink-0', 'aria-hidden': 'true' }), h('span', { class: 'flex items-baseline gap-1.5 min-w-0' }, toolName, toolValue));
    this.own(
      appStore.select(
        (s) => `${s.editor.activeTool}:${s.editor.parameters[s.editor.activeTool]}`,
        () => {
          const { activeTool, parameters } = appStore.get().editor;
          const spec = toolSpec(activeTool);
          toolName.textContent = spec.label;
          toolValue.textContent = formatToolValue(parameters[activeTool], spec.unit);
        },
      ),
    );

    const changeBadge = badge('', 'neutral', 'px-2.5 py-1 rounded-full font-label text-label-md shrink-0');
    this.own(
      appStore.select(
        (s) => changedTools(s.editor.parameters).length,
        (count) => {
          changeBadge.textContent = count === 0 ? 'Değişiklik yok' : `${count} değişiklik`;
          changeBadge.className = badgeClass(count === 0 ? 'neutral' : 'secondary', 'px-2.5 py-1 rounded-full font-label text-label-md shrink-0 animate-bump');
        },
      ),
    );

    const viewport = this.child(new ViewportHost({ mode: 'edited', highlightChanges: true }));

    return h(
      'div',
      { class: 'h-screen min-h-[640px] grid grid-cols-1 lg:grid-cols-12' },
      h(
        'section',
        { 'aria-label': '3B Kafa Görünümü', class: 'on-stage stage-backdrop lg:col-span-8 relative isolate flex flex-col p-4 lg:p-6 min-h-[560px]' },
        ambientBackdrop({ tone: 'dark', placement: 'absolute' }),
        h('div', { class: 'flex justify-center z-10' }, this.child(new FlowStepper({ active: '/editor', tone: 'dark' })).element),
        h(
          'div',
          { class: 'flex items-center justify-between gap-4 mt-4 z-10 animate-rise-in [animation-delay:80ms]' },
          chip,
          this.historyControls(false),
        ),
        h('div', { class: 'relative flex-1 min-h-[320px] my-3' }, h('div', { class: 'absolute inset-0' }, viewport.element)),
        h(
          'div',
          { class: 'flex flex-wrap items-center justify-between gap-3 z-10 animate-rise-in [animation-delay:120ms]' },
          this.child(new ViewSelector({ variant: 'toolbar' })).element,
          h(
            'div',
            { class: 'flex items-center gap-3' },
            h(
              'span',
              { class: 'hidden 2xl:inline-flex items-center gap-1.5 font-body text-body-sm text-stage-muted' },
              icon('3d_rotation', 'text-body-md'),
              'Sürükleyerek döndürün',
            ),
            this.child(new ZoomControls()).element,
          ),
        ),
      ),
      h(
        'aside',
        { 'aria-label': 'Burun düzenleme araçları', class: 'lg:col-span-4 bg-light-surface-container-low border-l border-light-outline-variant flex flex-col min-h-0' },
        h(
          'div',
          { class: 'px-5 py-4 bg-light-surface border-b border-light-outline-variant flex items-center justify-between gap-2 shrink-0' },
          h(
            'div',
            null,
            h('h1', { class: 'font-headline text-title-md text-light-on-surface' }, 'Burun düzenleme araçları'),
            h('p', { class: 'font-body text-body-sm text-light-on-surface-variant' }, 'Değiştirdiğiniz bölge modelde kırmızıyla yanıp söner'),
          ),
          changeBadge,
        ),
        this.sampleModelNotice(),
        this.placeholderNotice(),
        this.knownLimitHint(),
        h(
          'div',
          { class: 'flex-1 overflow-y-auto p-4 flex flex-col gap-3' },
          TOOL_SPECS.map((spec, i) =>
            h('div', { class: 'animate-rise-in', style: { animationDelay: `${100 + i * 55}ms` } }, this.child(new ToolSliderCard({ spec })).element),
          ),
        ),
        h(
          'div',
          { class: 'shrink-0 p-4 bg-light-surface border-t border-light-outline-variant grid grid-cols-2 gap-2.5' },
          button({
            variant: 'secondary',
            icon: 'compare',
            iconClass: 'text-title-md text-light-primary',
            label: 'Karşılaştır',
            className: 'px-4 py-2.5 rounded-md',
            onClick: () => router.navigate('/compare'),
          }),
          button({
            variant: 'primary',
            icon: 'download',
            label: 'Dışa aktar',
            className: 'px-4 py-2.5 rounded-md',
            onClick: () => openExportModal('Editöre dön'),
          }),
        ),
      ),
    );
  }

  // ------------------------------------------------------------ Mobil

  private renderMobile(): HTMLElement {
    const { chip } = this.angleChip('px-3 py-1.5');
    const actions = h(
      'div',
      { class: 'grid grid-cols-2 gap-2.5' },
      button({
        variant: 'secondary',
        icon: 'compare',
        iconClass: 'text-title-md text-light-primary',
        label: 'Karşılaştır',
        className: 'px-3 py-3 rounded-md',
        onClick: () => router.navigate('/compare'),
      }),
      button({
        variant: 'primary',
        icon: 'download',
        label: 'Dışa aktar',
        className: 'px-3 py-3 rounded-md',
        onClick: () => openExportModal('Editöre dön'),
      }),
    );

    return h(
      'div',
      { class: 'bg-stage-bg' },
      h(
        'div',
        { class: 'on-stage h-[100dvh] flex flex-col max-w-md mx-auto bg-stage-bg' },
        h(
          'section',
          { 'aria-label': '3B Kafa Görünümü', class: 'flex-1 stage-backdrop relative isolate flex flex-col justify-between p-3 min-h-[300px]' },
          ambientBackdrop({ tone: 'dark', placement: 'absolute' }),
          h('div', { class: 'flex justify-center z-10' }, this.child(new FlowStepper({ active: '/editor', tone: 'dark', compact: true })).element),
          h('div', { class: 'flex items-center justify-between gap-2 mt-3 z-10' }, chip, this.historyControls(true)),
          h('div', { class: 'relative flex-1 min-h-[200px] my-2' }, h('div', { class: 'absolute inset-0' }, this.child(new ViewportHost({ mode: 'edited', highlightChanges: true })).element)),
          this.child(new ViewSelector({ variant: 'strip' })).element,
        ),
        this.sampleModelNotice(true),
        this.placeholderNotice(true),
        this.knownLimitHint(true),
        this.child(new MobileToolPanel({ actions })).element,
      ),
    );
  }

  /**
   * Burun modülünün ölçülmüş bilinen sınırı: uç çok geri itilip aynı anda çok kaldırılınca
   * uç üstünde birkaç üçgen kıvrılabilir. Geometri değişmez; yalnızca hafif bir uyarı gösterilir.
   */
  private knownLimitHint(mobile = false): HTMLElement {
    const hint = h(
      'p',
      {
        role: 'status',
        class: mobile
          ? 'mx-3 mb-2 px-3 py-2.5 rounded-md bg-stage-raised border border-stage-line text-stage-muted font-body text-body-sm flex items-start gap-2 animate-rise-in'
          : 'mx-4 mt-4 px-3 py-2.5 rounded-md bg-light-tertiary-container/60 border border-light-tertiary/20 text-light-on-tertiary-container font-body text-body-sm flex items-start gap-2 animate-rise-in',
      },
      icon('warning', `text-title-md shrink-0 ${mobile ? 'text-stage-accent' : 'text-light-tertiary'}`),
      'Uç çıkıklığı ile uç kalkıklığı birlikte sınırda: uç üstünde yüzey hafifçe kıvrılabilir. Değerlerden birini biraz azaltın.',
    );
    this.own(appStore.select((s) => isNearKnownLimit(s.editor.parameters), (near) => (hint.style.display = near ? '' : 'none')));
    return hint;
  }

  /**
   * Sunucuda gerçek üretim hattı (VGGT-Ω + FLAME) kurulu değilse API örnek kişinin modelini döndürür.
   * Kullanıcı bunu kendi yüzü sanmasın diye açıkça söylenir.
   */
  private sampleModelNotice(mobile = false): HTMLElement | null {
    if (appStore.get().reconstruction.pipeline !== 'sample') return null;
    return h(
      'p',
      {
        role: 'note',
        class: mobile
          ? 'mx-3 mb-2 px-3 py-2.5 rounded-md bg-stage-raised border border-stage-line text-stage-muted font-body text-body-sm flex items-start gap-2'
          : 'mx-4 mt-4 px-3 py-2.5 rounded-md bg-light-error-container border border-light-error/20 text-light-on-error-container font-body text-body-sm flex items-start gap-2',
      },
      icon('science', `text-title-md shrink-0 ${mobile ? 'text-stage-accent' : 'text-light-error'}`),
      'Örnek model gösteriliyor: sunucuda gerçek üretim hattı kurulu değil, bu yüz fotoğraflarınızdan üretilmedi.',
    );
  }

  /** Geliştirmede rig dosyası yoksa açıkça söylenir. */
  private placeholderNotice(mobile = false): HTMLElement | null {
    if (!appStore.get().editor.placeholderRig) return null;
    return h(
      'p',
      {
        class: mobile
          ? 'mx-3 mb-2 px-3 py-2.5 rounded-md bg-stage-raised border border-stage-line text-stage-muted font-body text-body-sm flex items-start gap-2'
          : 'mx-4 mt-4 px-3 py-2.5 rounded-md bg-light-tertiary-container/60 border border-light-tertiary/20 text-light-on-tertiary-container font-body text-body-sm flex items-start gap-2',
      },
      icon('info', `text-title-md shrink-0 ${mobile ? 'text-stage-accent' : 'text-light-tertiary'}`),
      'Burun rig dosyası (nose_rig_v1.json) henüz eklenmedi; kaydırıcılar değer üretir ama yüzey değişmez.',
    );
  }
}

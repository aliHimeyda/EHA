import { REQUIRED_PHOTO_SLOTS, type SourceSlot } from '@/contracts';
import { config } from '@/config';
import { Component } from '@/core/component';
import { breakpoints } from '@/core/breakpoint';
import { cx, h, icon, replaceContent } from '@/core/dom';
import { openCameraCapture } from '@/pages/camera/openCamera';
import { startReconstruction } from '@/services/reconstructionFlow';
import { DISPLAY_MODES, getDisplayMode, isDisplayMode, setDisplayMode } from '@/services/displayMode';
import { appStore, type AppState } from '@/state/appState';
import { canStartReconstruction, readyRequiredCount } from '@/state/selectors';
import { FlowStepper } from '@/shared/components/FlowStepper';
import { button, updateButton } from '@/shared/ui/button';
import { PhotoPlate, plateTitle, stagger } from './PhotoPlate';
import { fillSamplePhotos } from './uploadController';
import { openVideoScan } from './VideoScanModal';

const TOTAL = REQUIRED_PHOTO_SLOTS.length;

/** İsteğe bağlı açılar; video yalnızca backend desteği açıkken (sözleşme §2). */
export const optionalSlots = (): SourceSlot[] => (config.enableVideo ? ['right_90', 'left_90', 'base', 'video'] : ['right_90', 'left_90', 'base']);

/** Fotoğraf kuralları: çekimden önce bilinmesi gerekenler (kamera ve dosya denetimi aynı kurallar). */
const RULES: { icon: string; text: string }[] = [
  { icon: 'eyeglasses', text: 'Gözlüksüz' },
  { icon: 'face', text: 'Alın açık, saç geride' },
  { icon: 'sentiment_neutral', text: 'Nötr ifade, ağız kapalı' },
  { icon: 'light_mode', text: 'Yüze önden eşit ışık' },
];

/**
 * 1. adım — Fotoğraflar. Gece stüdyosu: zemin karanlık, ışık yalnızca fotoğraf levhalarına düşer.
 * Ana yol yönlendirmeli kamera; dosyadan seçim her levhada.
 */
export class UploadPage extends Component {
  protected render(): HTMLElement {
    const mobile = breakpoints.isMobile;
    const root = h(
      'div',
      { class: 'studio-ground on-stage relative min-h-[100dvh] text-studio-text' },
      mobile ? this.renderMobile() : this.renderDesktop(),
      this.bottomBar(mobile),
    );
    root.style.setProperty('--pose-accent', '#7CCAD8');
    return root;
  }

  // ------------------------------------------------------------ Ortak parçalar

  private headline(mobile: boolean): HTMLElement {
    return h(
      'div',
      { class: 'flex flex-col' },
      h(
        'h1',
        {
          class: cx(
            'font-display font-medium text-studio-text tracking-[-0.03em]',
            mobile ? 'text-[31px] leading-[36px]' : 'text-[46px] leading-[52px] max-w-[15ch]',
          ),
        },
        'Yüzünüzü üç açıdan çekin',
      ),
      h(
        'p',
        { class: cx('font-body text-studio-muted', mobile ? 'mt-3 text-[15px] leading-[23px]' : 'mt-4 text-[16px] leading-[26px] max-w-[54ch]') },
        mobile
          ? 'Ön ve iki çapraz fotoğraf, size ait dokulu 3B kafa modelini oluşturur.'
          : 'Ön ve iki çapraz fotoğraf, size ait dokulu 3B kafa modelini oluşturur. Kamera sizi her açıya yönlendirir ve doğru pozda kendiliğinden çeker.',
      ),
      h(
        'ul',
        { class: cx('flex flex-wrap', mobile ? 'mt-5 gap-x-4 gap-y-2' : 'mt-7 gap-x-7 gap-y-2'), 'aria-label': 'Fotoğraf kuralları' },
        RULES.map((rule) =>
          h(
            'li',
            { class: 'flex items-center gap-2 font-body text-body-sm text-studio-muted' },
            h('span', { class: 'w-7 h-7 rounded-full ring-1 ring-white/[0.1] bg-white/[0.03] flex items-center justify-center text-stage-accent' }, icon(rule.icon, 'text-[17px]')),
            rule.text,
          ),
        ),
      ),
    );
  }

  /** Ana yol: yönlendirmeli kamera. Eksik açıları çeker; zorunlu üçü doluysa hangilerinin çekileceği sorulur. */
  private cameraButton(className: string): HTMLElement {
    return button({
      variant: 'accent',
      icon: 'photo_camera',
      iconClass: 'text-[20px]',
      label: 'Kamerayla çek',
      labelClass: 'font-label text-[15px] leading-5 font-semibold',
      className: cx('gap-2.5 rounded-lg', className),
      attrs: { dataset: { cameraCapture: '' } },
      onClick: () => openCameraCapture(),
    });
  }

  /** İkinci yol: kaydedilmiş videodan açıları kamera kurallarıyla çıkarır. */
  private videoButton(className: string): HTMLElement {
    return button({
      variant: 'stage',
      icon: 'video_library',
      iconClass: 'text-[20px]',
      label: 'Video ile tanımla',
      labelClass: 'font-label text-[15px] leading-5 font-semibold',
      className: cx('gap-2.5 rounded-lg', className),
      attrs: { dataset: { videoScan: '' } },
      onClick: () => void openVideoScan(),
    });
  }

  private sampleLink(className = ''): HTMLElement {
    return h(
      'button',
      {
        type: 'button',
        class: cx(
          'inline-flex items-center gap-1.5 rounded-md px-2 py-1.5 font-label text-label-md text-studio-faint hover:text-studio-text hover:bg-white/[0.05] transition-colors duration-state-change',
          className,
        ),
        onClick: () => void fillSamplePhotos(),
      },
      icon('auto_fix_high', 'text-body-md'),
      'Örnek fotoğrafları doldur',
    );
  }

  /** Alt çubuk: zorunlu fotoğraf sayacı ve ana eylem. Üç fotoğraf hazır olunca eylem etkinleşir. */
  private bottomBar(mobile: boolean): HTMLElement {
    const count = h('span', { class: 'font-label text-label-md text-studio-muted tabular-nums' });
    const segments = REQUIRED_PHOTO_SLOTS.map(() => h('span', { class: 'relative w-5 h-[3px] rounded-full bg-white/[0.12] overflow-hidden' }, h('span')));
    const btnClass = mobile ? 'w-full gap-2 px-4 py-3.5 rounded-lg' : 'gap-2 px-6 py-3 rounded-lg';
    const create = button({
      variant: 'accent',
      icon: 'arrow_forward',
      iconTrailing: true,
      label: '3B modeli oluştur',
      labelClass: 'font-label text-[15px] leading-5 font-semibold',
      className: btnClass,
      onClick: () => void startReconstruction(),
    });
    this.own(
      appStore.select(readyRequiredCount, (ready) => {
        count.textContent = ready === TOTAL ? 'Üç zorunlu fotoğraf hazır' : `${ready} / ${TOTAL} zorunlu fotoğraf`;
        segments.forEach((segment, i) => {
          (segment.firstElementChild as HTMLElement).className = cx(
            'absolute inset-0 origin-left rounded-full bg-stage-accent transition-transform duration-[600ms] ease-out-expo',
            i < ready ? 'scale-x-100' : 'scale-x-0',
          );
        });
      }),
    );
    this.own(appStore.select(canStartReconstruction, (enabled) => updateButton(create, { disabled: !enabled, className: cx(btnClass, enabled && 'btn-attention') })));

    const progress = h('div', { class: 'flex items-center gap-3 min-w-0' }, h('span', { class: 'flex items-center gap-1', 'aria-hidden': 'true' }, segments), count);
    return h(
      'div',
      {
        class:
          'fixed inset-x-0 bottom-0 z-20 border-t border-white/[0.07] bg-studio-bg/80 backdrop-blur-xl backdrop-saturate-150',
        style: { paddingBottom: 'env(safe-area-inset-bottom)' },
      },
      h(
        'div',
        { class: cx('mx-auto flex', mobile ? 'max-w-md flex-col gap-2.5 px-4 pt-3 pb-3' : 'max-w-[1120px] items-center justify-between gap-6 px-8 py-4') },
        progress,
        h('div', { class: cx('flex gap-2.5', mobile ? 'flex-col' : 'items-center') }, this.displayModeSelect(mobile), create),
      ),
    );
  }

  /** Görünüm modu (model üretilirken uygulanır); seçim hatırlanır, editördeki seçiciyle aynıdır. */
  private displayModeSelect(mobile: boolean): HTMLElement {
    const current = getDisplayMode();
    const select = h(
      'select',
      {
        class: cx(
          'rounded-lg bg-white/[0.06] border border-white/[0.12] text-white/90 font-label text-label-md cursor-pointer px-3',
          mobile ? 'w-full py-3' : 'h-11',
        ),
        'aria-label': 'Görünüm modu',
        title: 'Modelin hangi yüzey ve dokuyla gösterileceği',
      },
      current ? null : h('option', { value: '', disabled: true, selected: true }, 'Görünüm: sunucu ayarı'),
      DISPLAY_MODES.map((m) => h('option', { value: m.value, title: m.hint, selected: m.value === current, class: 'text-gray-900' }, `Görünüm: ${m.label}`)),
    ) as HTMLSelectElement;
    this.listen(select, 'change', () => {
      if (isDisplayMode(select.value)) setDisplayMode(select.value);
    });
    return select;
  }

  /**
   * Telefonda küçük levhaların uyarı ve hata ayrıntısı: dar sütunlar yerine tam genişlikte,
   * hangi açıya ait olduğu yazılı. Boşken hiç yer kaplamaz.
   */
  private notices(slots: readonly SourceSlot[]): HTMLElement {
    const list = h('ul', { class: 'mt-4 flex flex-col gap-2 empty:hidden', role: 'status' });
    const key = (s: AppState) =>
      slots
        .map((slot) => {
          const state = s.capture[slot];
          if (state.status === 'error' && state.error) return `${slot}\u0000error\u0000${state.error.message}`;
          if (state.status === 'ready' && state.warning && !state.checking) return `${slot}\u0000warning\u0000${state.warning.message}`;
          return '';
        })
        .filter(Boolean)
        .join('\u0001');
    this.own(
      appStore.select(key, (value) => {
        replaceContent(
          list,
          ...(value ? value.split('\u0001') : []).map((entry) => {
            const [slot, kind, message] = entry.split('\u0000') as [SourceSlot, string, string];
            const error = kind === 'error';
            return h(
              'li',
              {
                class: cx(
                  'flex items-start gap-2.5 rounded-lg px-3.5 py-3 font-body text-body-sm ring-1',
                  error ? 'bg-studio-warn/[0.06] ring-studio-warn/25 text-studio-warn-text' : 'bg-studio-caution/[0.06] ring-studio-caution/25 text-studio-caution',
                ),
              },
              icon(error ? 'error' : 'warning', 'text-body-md mt-px shrink-0'),
              h('span', null, h('span', { class: 'font-label font-semibold text-studio-text' }, `${plateTitle(slot)}: `), message),
            );
          }),
        );
      }),
    );
    return list;
  }

  // ------------------------------------------------------------ Masaüstü

  private renderDesktop(): HTMLElement {
    return h(
      'main',
      { class: 'max-w-[1120px] mx-auto px-8 pt-6 pb-40' },
      h('div', { class: 'flex justify-center' }, this.child(new FlowStepper({ active: '/upload', tone: 'dark' })).element),
      h(
        'section',
        { class: 'mt-16 grid grid-cols-[minmax(0,1fr)_auto] items-end gap-10 animate-rise-in [animation-delay:40ms]' },
        this.headline(false),
        h(
          'div',
          { class: 'flex flex-col items-end gap-2 pb-1' },
          h('div', { class: 'flex items-center gap-3' }, this.videoButton('px-5 py-3.5'), this.cameraButton('px-6 py-3.5')),
          this.sampleLink('-mr-2'),
        ),
      ),
      h(
        'section',
        { 'aria-label': 'Zorunlu fotoğraflar', class: 'mt-14 grid grid-cols-3 gap-7' },
        REQUIRED_PHOTO_SLOTS.map((slot, i) => stagger(this.child(new PhotoPlate({ slot, variant: 'feature' })).element, i)),
      ),
      h(
        'section',
        { 'aria-labelledby': 'optional-title', class: 'mt-16 animate-rise-in [animation-delay:420ms]' },
        h(
          'div',
          { class: 'flex items-baseline justify-between gap-6 border-t border-white/[0.07] pt-6' },
          h('h2', { id: 'optional-title', class: 'font-title text-[17px] leading-6 font-medium text-studio-text' }, 'İsteğe bağlı açılar'),
          h('p', { class: 'font-body text-body-sm text-studio-faint' }, 'Profiller burun profilini, basal fotoğraf burun deliklerini ve tabanını netleştirir. Kamerayla da çekilir.'),
        ),
        h(
          'div',
          { class: cx('mt-6 grid gap-7', optionalSlots().length === 4 ? 'grid-cols-4' : 'grid-cols-3') },
          optionalSlots().map((slot) => this.child(new PhotoPlate({ slot, variant: 'row', optional: true })).element),
        ),
      ),
    );
  }

  // ------------------------------------------------------------ Telefon

  private renderMobile(): HTMLElement {
    return h(
      'main',
      { class: 'max-w-md mx-auto px-5 pt-4 pb-44' },
      h('div', { class: 'flex justify-center' }, this.child(new FlowStepper({ active: '/upload', tone: 'dark', compact: true })).element),
      h('section', { class: 'mt-9 animate-rise-in [animation-delay:40ms]' }, this.headline(true)),
      h(
        'section',
        { class: 'mt-8 flex flex-col gap-2.5 animate-rise-in [animation-delay:100ms]' },
        this.cameraButton('w-full px-5 py-4'),
        this.videoButton('w-full px-5 py-3.5'),
        h('p', { class: 'font-body text-body-sm text-studio-faint text-center' }, 'Sizi her açıya yönlendirir; doğru pozda kendiliğinden çeker.'),
      ),
      h(
        'div',
        { class: 'mt-9 flex items-center gap-3 font-label text-label-md text-studio-faint', 'aria-hidden': 'true' },
        h('span', { class: 'h-px flex-1 bg-white/[0.08]' }),
        'ya da fotoğraf seçin',
        h('span', { class: 'h-px flex-1 bg-white/[0.08]' }),
      ),
      h(
        'section',
        { 'aria-label': 'Zorunlu fotoğraflar', class: 'mt-5 grid grid-cols-3 gap-3 items-start' },
        REQUIRED_PHOTO_SLOTS.map((slot, i) => stagger(this.child(new PhotoPlate({ slot, variant: 'compact' })).element, i)),
      ),
      this.notices([...REQUIRED_PHOTO_SLOTS, ...optionalSlots()]),
      h(
        'section',
        { 'aria-labelledby': 'optional-title', class: 'mt-10 animate-rise-in [animation-delay:380ms]' },
        h('h2', { id: 'optional-title', class: 'font-title text-[16px] leading-6 font-medium text-studio-text' }, 'İsteğe bağlı açılar'),
        h('p', { class: 'mt-1 font-body text-body-sm text-studio-faint' }, 'Burun profilini ve tabanını netleştirir.'),
        h(
          'div',
          { class: 'mt-4 grid grid-cols-3 gap-3 items-start' },
          optionalSlots().map((slot) => this.child(new PhotoPlate({ slot, variant: 'compact', optional: true })).element),
        ),
      ),
      h('div', { class: 'mt-10 flex justify-center' }, this.sampleLink()),
    );
  }
}

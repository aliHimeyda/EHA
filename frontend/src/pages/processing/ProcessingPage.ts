import { router } from '@/app/router';
import { config } from '@/config';
import type { SourceSlot } from '@/contracts';
import { Component } from '@/core/component';
import { breakpoints } from '@/core/breakpoint';
import { cx, h, icon, replaceContent, setClass } from '@/core/dom';
import { AppError } from '@/core/errors';
import { cancelReconstruction, startReconstruction } from '@/services/reconstructionFlow';
import { appStore, type ReconstructionState, type StageId, type StageStatus } from '@/state/appState';
import { SLOT_COPY } from '@/shared/catalog';
import { FlowStepper } from '@/shared/components/FlowStepper';
import { Typewriter } from '@/shared/components/Typewriter';
import { formatElapsed } from '@/shared/format';
import { button, updateButton } from '@/shared/ui/button';

const STAGES: { id: StageId; label: string; running: string }[] = [
  { id: 'check', label: 'Fotoğraflar kontrol ediliyor', running: 'Fotoğraflarınız kontrol ediliyor' },
  { id: 'geometry', label: 'Kafa geometrisi oluşturuluyor', running: 'Yüzünüzün geometrisi çıkarılıyor' },
  { id: 'texture', label: 'Yüz dokusu ekleniyor', running: 'Fotoğraflardan yüz dokusu işleniyor' },
  { id: 'editor', label: 'Editör hazırlanıyor', running: 'Düzenlenebilir model açılıyor' },
];

/** Levha dizilişi: ortada ön, iki yanda çaprazlar (kişinin sağı görüntünün solunda). */
const PLATE_ORDER: readonly SourceSlot[] = ['right_45', 'front', 'left_45'];
const EXTRA_SLOTS: readonly SourceSlot[] = ['right_90', 'left_90', 'base'];

const plateTitle = (slot: SourceSlot): string => SLOT_COPY[slot].title.replace(/\s*\(.*\)$/, '');

/**
 * Üretim sürerken: kişinin kendi fotoğrafları karanlık stüdyoda taranır, aşamalar ilerledikçe
 * fotoğrafların üstünde yüz ağı belirip çözülür. Geçen süre (F18), aşamalar ve hata durumu.
 */
export class ProcessingPage extends Component {
  private previewError = false;
  private readonly typed = new Typewriter(h('span'), { cps: 38, caret: true });

  protected render(): HTMLElement {
    const mobile = breakpoints.isMobile;
    const capture = appStore.get().capture;

    // ---------------------------------------------------------------- Levhalar
    const plates = new Map<SourceSlot, Plate>();
    for (const [i, slot] of PLATE_ORDER.entries()) plates.set(slot, new Plate(slot, capture[slot].previewUrl, slot === 'front' ? 'lead' : 'side', i));
    const extras = EXTRA_SLOTS.filter((slot) => capture[slot].status === 'ready' && capture[slot].previewUrl);
    for (const [i, slot] of extras.entries()) plates.set(slot, new Plate(slot, capture[slot].previewUrl, 'extra', 3 + i));

    const stage = h(
      'div',
      { class: cx('flex flex-col items-center', mobile ? 'gap-4' : 'gap-6') },
      h(
        'div',
        { class: cx('flex items-end justify-center w-full', mobile ? 'gap-2.5' : 'gap-5') },
        PLATE_ORDER.map((slot) => plates.get(slot)!.element),
      ),
      extras.length
        ? h(
            'div',
            { class: 'flex items-center justify-center gap-2.5' },
            h('span', { class: 'font-label text-label-sm text-studio-faint mr-1' }, 'Ek açılar'),
            extras.map((slot) => plates.get(slot)!.element),
          )
        : null,
    );

    // ---------------------------------------------------------------- Durum
    const title = h('h1', { class: cx('font-display font-medium tracking-[-0.03em] text-studio-text', mobile ? 'text-[28px] leading-[34px]' : 'text-[40px] leading-[46px]') });
    const typedLine = this.typed.element;
    const typedClass = cx('block font-body min-h-[1.6em]', mobile ? 'text-[15px] leading-6' : 'text-[17px] leading-7');
    const srStatus = h('p', { class: 'sr-only', 'aria-live': 'polite' });
    const elapsed = h('span', { class: 'font-mono text-mono-md tabular-nums text-studio-text' }, '00:00');
    const elapsedBlock = h(
      'span',
      { class: 'flex items-baseline gap-2 shrink-0' },
      h('span', { class: 'font-label text-label-sm text-studio-faint' }, 'Geçen süre'),
      elapsed,
    );

    const progressFill = h('div', { class: 'h-full w-full origin-left rounded-full', style: { transform: 'scaleX(0)' } });
    const progressBar = h(
      'div',
      { class: 'h-[3px] w-full rounded-full bg-white/[0.08] overflow-hidden', role: 'progressbar', 'aria-label': 'Model hazırlama ilerlemesi', 'aria-valuemin': '0', 'aria-valuemax': '100' },
      progressFill,
    );

    const stageRows = new Map(STAGES.map((s, i) => [s.id, new StageRow(s.label, i)] as const));
    const stageList = h('ol', { class: 'flex flex-col', 'aria-label': 'Aşamalar' }, [...stageRows.values()].map((row) => row.element));
    const errorBox = h('div', { class: 'rounded-xl px-4 py-4 ring-1 ring-studio-warn/30 bg-studio-warn/[0.06] flex items-start gap-3 animate-rise-in', role: 'alert' });

    const btn = mobile ? 'px-4 py-3 rounded-lg' : 'px-5 py-2.5 rounded-md';
    const retry = button({ variant: 'accent', icon: 'refresh', label: 'Tekrar dene', className: btn, onClick: () => void startReconstruction() });
    const goEditor = button({ variant: 'accent', icon: 'arrow_forward', iconTrailing: true, label: 'Editöre geç', className: btn, onClick: () => router.navigate('/editor') });
    const back = button({
      variant: 'stage',
      icon: 'arrow_back',
      label: 'Fotoğraflara dön',
      className: btn,
      onClick: () => {
        cancelReconstruction();
        router.navigate('/upload');
      },
    });

    const paint = (r: ReconstructionState) => {
      const error = this.previewError ? previewErrorSample() : r.status === 'failed' ? r.error : null;
      const running = r.status === 'running' && !error;
      const active = STAGES.find((s) => r.stages[s.id] === 'active') ?? null;

      if (error) {
        title.textContent = 'Model oluşturulamadı';
        setClass(typedLine, cx(typedClass, 'text-studio-warn-text'));
        this.typed.set(error.field ? `${plateTitle(error.field)} fotoğrafını değiştirmeniz gerekiyor.` : 'İşlem tamamlanamadı.');
        replaceContent(
          errorBox,
          icon('error', 'text-title-md shrink-0 mt-0.5 text-studio-warn'),
          h(
            'div',
            { class: 'flex flex-col gap-1' },
            h('p', { class: 'font-label text-label-lg text-studio-text' }, error.title),
            h('p', { class: 'font-body text-body-sm text-studio-warn-text' }, error.message),
            h(
              'p',
              { class: 'font-body text-body-sm text-studio-muted' },
              error.field
                ? 'Diğer fotoğraflarınız korundu. Fotoğraflara dönüp işaretli fotoğrafı değiştirin.'
                : 'Fotoğraflarınız korundu. İşlemi yeniden başlatabilir ya da fotoğraflara dönebilirsiniz.',
            ),
          ),
        );
      } else {
        title.textContent = running ? 'Modeliniz hazırlanıyor' : 'Modeliniz hazır';
        setClass(typedLine, cx(typedClass, 'text-studio-muted'));
        this.typed.set(running ? `${active?.running ?? 'Hazırlanıyor'}…` : 'Düzenlenebilir model açılıyor.');
        for (const s of STAGES) stageRows.get(s.id)!.update(r.stages[s.id]);
      }
      srStatus.textContent = error ? `Model oluşturulamadı. ${error.title}` : running ? (active?.label ?? '') : 'Model hazır';

      for (const plate of plates.values()) plate.update(r, error);

      const done = STAGES.reduce((sum, s) => sum + (r.stages[s.id] === 'done' ? 1 : r.stages[s.id] === 'active' ? 0.5 : 0), 0);
      const ratio = r.status === 'ready' ? 1 : done / STAGES.length;
      progressFill.style.transform = `scaleX(${ratio})`;
      setClass(
        progressFill,
        cx('h-full w-full origin-left rounded-full transition-[transform,background-color] duration-[600ms] ease-out-expo', error ? 'bg-studio-warn' : 'bg-stage-accent'),
      );
      progressBar.setAttribute('aria-valuenow', String(Math.round(ratio * 100)));

      stageList.hidden = Boolean(error);
      errorBox.hidden = !error;
      retry.hidden = !error || !error.retryable;
      goEditor.hidden = Boolean(error) || r.status !== 'ready';
      updateButton(back, { variant: error?.field ? 'accent' : 'stage', className: btn });
    };

    this.own(appStore.select((s) => s.reconstruction, paint));
    this.own(() => this.typed.stop());

    const tick = () => {
      const { startedAt, finishedAt } = appStore.get().reconstruction;
      if (startedAt === null) return;
      elapsed.textContent = formatElapsed((finishedAt ?? performance.now()) - startedAt);
    };
    tick();
    const timer = window.setInterval(() => {
      if (appStore.get().reconstruction.status === 'running') tick();
    }, 250);
    this.own(() => window.clearInterval(timer));

    const devPreview = config.isDev
      ? h(
          'div',
          { class: 'fixed bottom-4 right-4 z-30' },
          button({
            variant: 'stage',
            icon: 'bug_report',
            label: 'Hata durumunu önizle',
            labelClass: 'font-label text-label-md',
            className: 'px-3 py-1.5 rounded-md',
            onClick: () => {
              this.previewError = !this.previewError;
              paint(appStore.get().reconstruction);
            },
          }),
        )
      : null;

    const actions = h('div', { class: cx('flex items-center gap-2.5', mobile ? 'flex-col-reverse items-stretch' : 'flex-wrap') }, back, retry, goEditor);

    const status = h(
      'section',
      { 'aria-label': 'Model hazırlama durumu', class: cx('flex flex-col', mobile ? 'gap-5' : 'gap-7') },
      h('div', { class: 'flex flex-col gap-2' }, title, typedLine, srStatus),
      h('div', { class: 'flex flex-col gap-4' }, h('div', { class: 'flex items-center gap-4' }, h('div', { class: 'flex-1' }, progressBar), elapsedBlock), stageList, errorBox),
      actions,
    );

    const root = h(
      'div',
      { class: 'studio-ground on-stage relative min-h-[100dvh] flex flex-col text-studio-text' },
      devPreview,
      h('div', { class: cx('flex justify-center', mobile ? 'px-4 pt-4' : 'px-8 pt-6') }, this.child(new FlowStepper({ active: '/processing', tone: 'dark', compact: mobile })).element),
      mobile
        ? h(
            'main',
            { class: 'flex-1 w-full max-w-md mx-auto px-5 pt-8 pb-10 flex flex-col gap-8' },
            h('div', { class: 'animate-rise-in [animation-delay:40ms]' }, stage),
            h('div', { class: 'animate-rise-in [animation-delay:160ms]' }, status),
          )
        : h(
            'main',
            { class: 'flex-1 w-full max-w-[1120px] mx-auto px-8 py-12 grid grid-cols-[minmax(0,1.15fr)_minmax(0,0.85fr)] items-center gap-16' },
            h('div', { class: 'animate-rise-in [animation-delay:40ms]' }, stage),
            h('div', { class: 'animate-rise-in [animation-delay:160ms]' }, status),
          ),
    );
    root.style.setProperty('--pose-accent', '#7CCAD8');
    return root;
  }
}

type PlateSize = 'lead' | 'side' | 'extra';

/** Kişinin fotoğrafı: aşamaya göre taranır, üstünde ağ belirir, hatalı alan kırmızıyla işaretlenir. */
class Plate {
  readonly element: HTMLElement;
  private readonly frame: HTMLElement;
  private readonly image: HTMLElement | null;
  private readonly scan = h('span', { class: 'plate-scan', 'aria-hidden': 'true' });
  private readonly veil = h('span', { class: 'mesh-veil', 'aria-hidden': 'true' });
  private readonly corners = h('span', { class: 'vf-corners absolute inset-2.5', 'aria-hidden': 'true' });
  private readonly badge = h('span', { class: 'absolute top-2 right-2 hidden w-6 h-6 rounded-full bg-studio-warn text-studio-bg items-center justify-center' }, icon('priority_high', 'text-[16px]'));

  constructor(
    private readonly slot: SourceSlot,
    previewUrl: string | null,
    private readonly size: PlateSize,
    index: number,
  ) {
    // Toplam genişlik boşluklarla birlikte satırı aşmasın (telefonda da).
    const width = { lead: 'w-[40%] sm:w-[44%] max-w-[280px]', side: 'w-[26%] sm:w-[28%] max-w-[190px]', extra: 'w-12' }[size];
    this.image = previewUrl
      ? h('img', { src: previewUrl, alt: '', class: 'absolute inset-0 w-full h-full object-cover transition-[filter] duration-[900ms] ease-out-expo' })
      : null;
    this.scan.style.setProperty('--scan-delay', `${index * 420}ms`);
    this.frame = h(
      'div',
      { class: cx('relative w-full aspect-[3/4] overflow-hidden isolate bg-studio-plate ring-1 ring-white/[0.1] transition-[box-shadow] duration-surface-enter', size === 'extra' ? 'rounded-md' : 'rounded-2xl') },
      this.image ?? h('span', { class: 'absolute inset-0 flex items-center justify-center text-studio-faint' }, icon('image', 'text-title-lg')),
      this.veil,
      this.scan,
      size === 'extra' ? null : this.corners,
      this.badge,
    );
    this.element = h(
      'figure',
      { class: cx('flex flex-col items-center gap-2 shrink-0', width, size === 'side' && 'opacity-90', 'animate-rise-in'), style: { animationDelay: `${100 + index * 90}ms` } },
      this.frame,
      size === 'extra' ? null : h('figcaption', { class: 'font-label text-label-sm text-studio-faint' }, plateTitle(slot)),
    );
    if (size === 'extra') this.element.title = plateTitle(slot);
  }

  update(r: ReconstructionState, error: AppError | null): void {
    const running = r.status === 'running' && !error;
    const geometry = r.stages.geometry === 'active';
    const texture = r.stages.texture === 'active';
    const failed = Boolean(error?.field && error.field === this.slot);

    if (running && r.stages.check === 'active') this.scan.setAttribute('data-running', '');
    else if (running && (geometry || texture)) this.scan.setAttribute('data-running', '');
    else this.scan.removeAttribute('data-running');

    // Geometri: ağ belirir, fotoğraf soluklaşır. Doku: renk geri gelir, ağ çözülür.
    this.veil.style.opacity = !running ? '0' : geometry ? '1' : texture ? '0.35' : '0';
    if (this.image) {
      this.image.style.filter = error
        ? failed
          ? 'saturate(0.5) brightness(0.7)'
          : 'saturate(0.35) brightness(0.45)'
        : geometry
          ? 'saturate(0.25) brightness(0.62) contrast(1.05)'
          : r.status === 'ready'
            ? 'none'
            : r.stages.check === 'active'
              ? 'saturate(0.8) brightness(0.85)'
              : 'none';
    }

    this.corners.style.setProperty('--vf-color', failed ? 'rgb(255 107 97 / 0.9)' : r.status === 'ready' ? 'rgb(124 202 216 / 0.95)' : 'rgb(124 202 216 / 0.55)');
    setClass(
      this.frame,
      cx(
        'relative w-full aspect-[3/4] overflow-hidden isolate bg-studio-plate ring-1 transition-[box-shadow] duration-surface-enter',
        this.size === 'extra' ? 'rounded-md' : 'rounded-2xl',
        failed ? 'ring-2 ring-studio-warn/80 shadow-[0_0_0_6px_rgb(255_107_97/0.08)]' : 'ring-white/[0.1]',
        this.size === 'lead' && !failed && 'shadow-[0_40px_80px_-40px_rgb(124_202_216/0.35)]',
      ),
    );
    this.badge.classList.toggle('hidden', !failed);
    this.badge.classList.toggle('flex', failed);
  }
}

/** Aşama satırı bir kez kurulur; durum değişince yerinde güncellenir (tamamlanma anı canlandırılabilsin). */
class StageRow {
  readonly element: HTMLLIElement;
  private readonly mark = h('span', { class: 'relative w-6 h-6 flex items-center justify-center shrink-0' });
  private readonly label: HTMLSpanElement;
  private readonly state = h('span', { class: 'font-label text-label-sm shrink-0' });
  private status: StageStatus | null = null;

  constructor(text: string, index: number) {
    this.label = h('span', { class: 'flex-1 min-w-0 font-label text-label-lg' }, text);
    this.element = h(
      'li',
      { class: 'flex items-center gap-3.5 py-2.5 border-b border-white/[0.06] last:border-b-0' },
      h('span', { class: 'w-6 font-mono text-mono-sm text-studio-faint tabular-nums' }, String(index + 1).padStart(2, '0')),
      this.mark,
      this.label,
      this.state,
    );
  }

  update(status: StageStatus): void {
    if (status === this.status) return;
    const previous = this.status;
    this.status = status;
    this.element.removeAttribute('aria-current');

    if (status === 'done') {
      replaceContent(this.mark, icon('check', cx('text-[18px] text-stage-accent', previous === 'active' && 'animate-pop-in')));
      setClass(this.label, 'flex-1 min-w-0 font-label text-label-lg text-studio-muted');
      setClass(this.state, 'font-label text-label-sm text-studio-faint shrink-0');
      this.state.textContent = 'Tamamlandı';
    } else if (status === 'active') {
      this.element.setAttribute('aria-current', 'step');
      replaceContent(
        this.mark,
        h('span', { class: 'absolute inset-0 m-auto w-2.5 h-2.5 rounded-full bg-stage-accent/30 animate-ping' }),
        h('span', { class: 'relative w-2 h-2 rounded-full bg-stage-accent' }),
      );
      setClass(this.label, 'flex-1 min-w-0 font-label text-label-lg font-semibold text-studio-text');
      setClass(this.state, 'font-label text-label-sm text-stage-accent shrink-0');
      this.state.textContent = 'İşleniyor';
    } else {
      replaceContent(this.mark, h('span', { class: 'w-1.5 h-1.5 rounded-full bg-studio-line-strong' }));
      setClass(this.label, 'flex-1 min-w-0 font-label text-label-lg text-studio-faint');
      setClass(this.state, 'font-label text-label-sm text-studio-faint shrink-0');
      this.state.textContent = 'Sırada';
    }
  }
}

/** Yalnızca geliştirmede: tasarımdaki hata durumunu önizlemek için örnek hata. */
function previewErrorSample(): AppError {
  return new AppError({ code: 'BUILD_FAILED', message: 'Yüz dokusu birleştirilemedi.' });
}

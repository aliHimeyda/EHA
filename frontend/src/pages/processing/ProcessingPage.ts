import { router } from '@/app/router';
import { config } from '@/config';
import { Component } from '@/core/component';
import { breakpoints } from '@/core/breakpoint';
import { h, icon, replaceContent, setClass } from '@/core/dom';
import { AppError } from '@/core/errors';
import { cancelReconstruction, startReconstruction } from '@/services/reconstructionFlow';
import { appStore, type ReconstructionState, type StageId, type StageStatus } from '@/state/appState';
import { SLOT_COPY } from '@/shared/catalog';
import { ambientBackdrop } from '@/shared/components/AmbientBackdrop';
import { FlowStepper } from '@/shared/components/FlowStepper';
import { headScanner, type ScannerState } from '@/shared/components/HeadScanner';
import { formatElapsed } from '@/shared/format';
import { button, updateButton } from '@/shared/ui/button';

const STAGES: { id: StageId; label: string }[] = [
  { id: 'check', label: 'Fotoğraflar kontrol ediliyor' },
  { id: 'geometry', label: 'Kafa geometrisi oluşturuluyor' },
  { id: 'texture', label: 'Yüz dokusu ekleniyor' },
  { id: 'editor', label: 'Editör hazırlanıyor' },
];

/** Üretim sürerken aşamalar, geçen süre (F18) ve hata durumu. */
export class ProcessingPage extends Component {
  private previewError = false;

  protected render(): HTMLElement {
    const iconBox = h('div', { class: 'flex items-center justify-center h-24' });
    let scannerState: ScannerState | null = null;
    // Görsel yalnızca durum değişince yeniden kurulur (tarama animasyonu kesilmesin).
    const setScanner = (state: ScannerState) => {
      if (state === scannerState) return;
      scannerState = state;
      replaceContent(iconBox, headScanner(state));
    };
    const title = h('h1', { class: 'font-headline text-headline-md text-light-on-surface' });
    const subtitle = h('p', { class: 'font-body text-body-sm text-light-on-surface-variant' });
    const elapsed = h('span', { class: 'font-mono text-mono-md tabular-nums text-light-on-surface' }, '00:00');
    const stageList = h('ol', { class: 'flex flex-col gap-2' });
    const stageRows = new Map(STAGES.map((stage) => [stage.id, new StageRow(stage.label)] as const));
    stageList.append(...[...stageRows.values()].map((row) => row.element));
    const progressFill = h('div', {
      class: 'h-full w-full origin-left bg-light-primary rounded-full transition-transform duration-[600ms] ease-out-expo',
      style: { transform: 'scaleX(0)' },
    });
    const progressBar = h(
      'div',
      { class: 'h-1 w-full rounded-full bg-light-surface-container-high overflow-hidden', role: 'progressbar', 'aria-label': 'Model hazırlama ilerlemesi', 'aria-valuemin': '0', 'aria-valuemax': '100' },
      progressFill,
    );
    const errorBox = h('div', { class: 'p-4 rounded-md bg-light-error-container border border-light-error/20 text-light-on-error-container flex items-start gap-3 animate-rise-in', role: 'alert' });

    const retry = button({ variant: 'primary', icon: 'refresh', label: 'Tekrar dene', className: 'px-4 py-2', onClick: () => void startReconstruction() });
    const goEditor = button({
      variant: 'primary',
      icon: 'arrow_forward',
      iconTrailing: true,
      label: 'Editöre geç',
      className: 'px-4 py-2',
      onClick: () => router.navigate('/editor'),
    });
    const back = button({
      variant: 'secondary',
      label: 'Fotoğraflara dön',
      className: 'px-4 py-2',
      onClick: () => {
        cancelReconstruction();
        router.navigate('/upload');
      },
    });

    const paint = (r: ReconstructionState) => {
      const error = this.previewError ? previewErrorSample() : r.status === 'failed' ? r.error : null;
      const running = r.status === 'running' && !error;

      if (error) {
        setScanner('error');
        title.textContent = 'Model oluşturulamadı';
        subtitle.textContent = error.field ? `${SLOT_COPY[error.field].title} fotoğrafını değiştirmeniz gerekiyor.` : 'İşlem tamamlanamadı.';
        replaceContent(
          errorBox,
          icon('error', 'text-title-md shrink-0 mt-0.5'),
          h(
            'div',
            null,
            h('p', { class: 'font-label text-label-lg' }, error.title),
            h('p', { class: 'font-body text-body-sm mt-0.5' }, error.message),
            h(
              'p',
              { class: 'font-body text-body-sm mt-1' },
              error.field
                ? 'Yüklediğiniz diğer fotoğraflar korundu. Fotoğraflara dönüp işaretli fotoğrafı değiştirin.'
                : 'Yüklediğiniz fotoğraflar korundu. İşlemi yeniden başlatabilir veya fotoğraflara dönebilirsiniz.',
            ),
          ),
        );
      } else {
        setScanner(running ? 'running' : 'ready');
        title.textContent = running ? '3B kafa modeli hazırlanıyor' : '3B kafa modeli hazır';
        subtitle.textContent = running ? 'Üç fotoğraf birleştirilerek kişiye özgü doku oluşturuluyor.' : 'Düzenlenebilir model açılıyor.';
        for (const stage of STAGES) stageRows.get(stage.id)!.update(r.stages[stage.id]);
      }

      // Tamamlanan aşamalar tam, etkin aşama yarım sayılır.
      const done = STAGES.reduce((sum, stage) => sum + (r.stages[stage.id] === 'done' ? 1 : r.stages[stage.id] === 'active' ? 0.5 : 0), 0);
      const ratio = r.status === 'ready' ? 1 : done / STAGES.length;
      progressFill.style.transform = `scaleX(${ratio})`;
      setClass(progressFill, `h-full w-full origin-left rounded-full transition-[transform,background-color] duration-[600ms] ease-out-expo ${error ? 'bg-light-error' : r.status === 'ready' ? 'bg-success' : 'bg-light-primary'}`);
      progressBar.setAttribute('aria-valuenow', String(Math.round(ratio * 100)));

      stageList.hidden = Boolean(error);
      errorBox.hidden = !error;
      retry.hidden = !error || !error.retryable;
      goEditor.hidden = Boolean(error);
      updateButton(goEditor, { disabled: r.status !== 'ready' });
      updateButton(back, { variant: error?.field ? 'primary' : 'secondary' });
    };

    this.own(appStore.select((s) => s.reconstruction, paint));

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
      ? [
          button({
            variant: 'secondary',
            icon: 'bug_report',
            label: 'Hata durumunu önizle',
            labelClass: 'font-label text-label-md',
            className: 'px-3 py-1.5 text-light-on-surface-variant',
            onClick: () => {
              this.previewError = !this.previewError;
              paint(appStore.get().reconstruction);
            },
          }),
        ]
      : [];

    return h(
      'div',
      { class: 'relative min-h-[100dvh] flex flex-col' },
      ambientBackdrop(),
      devPreview.length ? h('div', { class: 'fixed bottom-4 right-4 z-10' }, devPreview) : null,
      h(
        'div',
        { class: 'flex justify-center px-4 pt-4 sm:pt-6' },
        this.child(new FlowStepper({ active: '/processing', tone: 'light', compact: breakpoints.isMobile })).element,
      ),
      h(
        'main',
        { class: 'flex-1 flex items-center justify-center p-4 sm:p-6' },
        h(
          'section',
          { 'aria-label': 'Model hazırlama durumu', 'aria-live': 'polite', class: 'w-full max-w-lg bg-light-surface border border-light-outline-variant rounded-xl shadow-raised p-5 sm:p-7 flex flex-col gap-6 animate-rise-in [animation-delay:60ms]' },
          h(
            'header',
            { class: 'flex flex-col items-center text-center gap-3' },
            iconBox,
            h('div', { class: 'min-w-0' }, title, subtitle),
            h(
              'div',
              { class: 'inline-flex items-center gap-2 px-3 py-1 rounded-full bg-light-surface-container-low border border-light-outline-variant' },
              h('span', { class: 'font-label text-label-sm text-light-on-surface-variant' }, 'Geçen süre'),
              elapsed,
            ),
          ),
          progressBar,
          stageList,
          errorBox,
          h(
            'footer',
            { class: 'flex flex-wrap items-center justify-between gap-3 pt-5 border-t border-light-outline-variant' },
            back,
            h('div', { class: 'flex items-center gap-2' }, retry, goEditor),
          ),
        ),
      ),
    );
  }
}

const ROW = 'relative overflow-hidden flex items-center justify-between gap-3 px-3.5 py-3 rounded-md border transition-[background-color,border-color] duration-surface-enter ease-out-expo';

/** Aşama satırı bir kez kurulur; durum değişince yerinde güncellenir (tamamlanma anı canlandırılabilsin). */
class StageRow {
  readonly element: HTMLLIElement;
  private readonly iconSlot = h('span', { class: 'w-5 h-5 flex items-center justify-center shrink-0' });
  private readonly label: HTMLSpanElement;
  private readonly state = h('span', { class: 'font-label text-label-md shrink-0' });
  private readonly sweep = h('span', { class: 'sweep-light', 'aria-hidden': 'true' });
  private status: StageStatus | null = null;

  constructor(text: string) {
    this.label = h('span', { class: 'font-label text-label-lg' }, text);
    this.element = h('li', { class: ROW }, h('div', { class: 'relative flex items-center gap-3' }, this.iconSlot, this.label), this.state);
  }

  update(status: StageStatus): void {
    if (status === this.status) return;
    const previous = this.status;
    this.status = status;
    this.sweep.remove();
    this.element.removeAttribute('aria-current');

    if (status === 'done') {
      setClass(this.element, `${ROW} bg-light-surface border-light-outline-variant`);
      // Yalnızca gerçekten yeni tamamlanan aşama "pop" ile işaretlenir.
      replaceContent(this.iconSlot, icon('check_circle', `text-title-md text-success icon-filled ${previous === 'active' ? 'animate-pop-in' : ''}`));
      setClass(this.label, 'font-label text-label-lg text-light-on-surface');
      setClass(this.state, 'relative font-label text-label-md text-light-on-surface-variant shrink-0');
      this.state.textContent = 'Tamamlandı';
    } else if (status === 'active') {
      setClass(this.element, `${ROW} bg-light-primary-soft border-light-primary/40`);
      this.element.setAttribute('aria-current', 'step');
      this.element.prepend(this.sweep);
      replaceContent(this.iconSlot, icon('progress_activity', 'text-title-md text-light-primary animate-spin'));
      setClass(this.label, 'font-label text-label-lg font-semibold text-light-on-surface');
      setClass(this.state, 'relative font-label text-label-md text-light-primary shrink-0');
      this.state.textContent = 'İşleniyor';
    } else {
      setClass(this.element, `${ROW} bg-light-surface border-light-outline-variant/70`);
      replaceContent(this.iconSlot, h('span', { class: 'w-2 h-2 rounded-full border-[1.5px] border-light-outline' }));
      setClass(this.label, 'font-label text-label-lg text-light-on-surface-variant');
      setClass(this.state, 'relative font-label text-label-md text-light-on-surface-variant shrink-0');
      this.state.textContent = 'Sırada';
    }
  }
}

/** Yalnızca geliştirmede: tasarımdaki hata durumunu önizlemek için örnek hata. */
function previewErrorSample(): AppError {
  return new AppError({ code: 'BUILD_FAILED', message: 'Yüz dokusu birleştirilemedi.' });
}

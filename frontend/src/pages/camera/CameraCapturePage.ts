import { prefersReducedMotion } from '@/core/breakpoint';
import { Component } from '@/core/component';
import { cx, h, icon, replaceContent, setClass } from '@/core/dom';
import { CAMERA_ERROR_COPY, CameraError, cameraPrecheck, openCamera, stopStream, type CameraErrorKind } from '@/services/camera/cameraDevice';
import { CAPTURE_CONFIG, GUIDED_ORDER, isRequiredSlot, type GuidedSlot } from '@/services/camera/captureConfig';
import { STAGE_INSTRUCTION, issueHint, type CaptureStage, type GateState, type Neutral } from '@/services/camera/captureGate';
import { initialTargets, nextStage, orderSlots } from '@/services/camera/capturePlan';
import { FaceCaptureSession, type FrameView, type OcclusionView } from '@/services/camera/captureSession';
import { EXPRESSION_COPY } from '@/services/camera/expression';
import { loadFaceLandmarker, type LoadedFaceLandmarker } from '@/services/camera/faceLandmarker';
import { captureActions } from '@/state/actions';
import { appStore } from '@/state/appState';
import { SLOT_COPY } from '@/shared/catalog';
import { poseIllustration } from '@/shared/components/PoseIllustration';
import { Typewriter } from '@/shared/components/Typewriter';
import { button, updateButton } from '@/shared/ui/button';
import { MeshOverlay } from './meshOverlay';
import { leaveCamera, takeCameraRequest } from './openCamera';
import { ShutterSound } from './shutterSound';

type Phase = 'choose' | 'starting' | 'live' | 'error';

const isFilled = (slot: GuidedSlot): boolean => appStore.get().capture[slot].status === 'ready';
/** Kısa başlık: parantez içi açı bilgisi atılır ("Sağ profil (+90°)" → "Sağ profil"). */
const shortTitle = (slot: GuidedSlot): string => SLOT_COPY[slot].title.replace(/\s*\(.*\)$/, '');
/** Ölçü olarak açı: ekranda tek biçim. */
const ANGLE: Record<GuidedSlot, string> = { front: '0°', right_45: '45°', left_45: '45°', left_90: '90°', right_90: '90°', base: '↑' };

/** Kural ihlalinde üstteki yönerge. */
function blockerCopy(occlusion: OcclusionView): { title: string; hint: string } {
  if (occlusion.blocker === 'glasses') {
    return { title: 'Gözlüğünüzü çıkarın', hint: 'Gözlükle çekim yapılamaz. Çıkardığınızda çekim kendiliğinden devam eder.' };
  }
  if (occlusion.blocker === 'expression') {
    const copy = occlusion.expression ? EXPRESSION_COPY[occlusion.expression] : null;
    return copy ?? { title: 'Yüzünüzü gevşetin', hint: 'İfadeniz nötr olmalı: gülümsemeyin, ağzınızı kapatın, kaşlarınızı kaldırmayın.' };
  }
  if (occlusion.cover === 'object') {
    return { title: 'Şapkanızı çıkarın', hint: 'Alnınız açık olmalı. Alnınızı kapatan şapkayı ya da bandı çıkarın.' };
  }
  return { title: 'Alnınızı açın', hint: 'Saçınızı alnınızdan geriye alın; alnınız tamamen görünmeli.' };
}

/**
 * "Kamerayla çek" sayfası. Tüm ekranı kaplar: yönerge üstte yazılarak gelir, video ortada,
 * çekilen kareler yanda (menüsüz) alt alta durur. Bu oturumda çekilen kareler geçici tutulur;
 * yalnızca "Çekimleri kullan" ile, elle seçimle aynı yoldan (captureActions.selectFile) alanlara
 * yazılır. İptalde yükleme ekranındaki dosyalar ve önizlemeler hiç değişmez.
 *
 * Düzen yalnızca CSS ile uyarlanır (`cam-wide`): telefon döndürülünce oturum yeniden başlamaz.
 */
export class CameraCapturePage extends Component {
  private phase: Phase = 'starting';
  private targets: GuidedSlot[] = [];
  private readonly chosen = new Set<GuidedSlot>();
  private readonly shots = new Map<GuidedSlot, { file: File; url: string }>();
  private neutral: Neutral | null = null;
  private stage: CaptureStage | null = null;
  private stream: MediaStream | null = null;
  private session: FaceCaptureSession | null = null;
  private model: LoadedFaceLandmarker | null = null;
  private mesh: MeshOverlay | null = null;
  private readonly shutter = new ShutterSound();
  /** Her başlatma denemesinin kimliği: eski denemenin geç gelen sonucu yok sayılır. */
  private attempt = 0;
  private closed = false;
  private pauseTimer = 0;
  private hintTimer = 0;
  private pendingHint = '';
  private lastBanner = '';
  private readonly explicit = takeCameraRequest();
  private rootEl!: HTMLElement;

  // ---- Canlı düzen
  private readonly body = h('div', { class: 'relative flex-1 min-h-0 flex flex-col' });
  private readonly video = h('video', {
    class: 'absolute inset-0 w-full h-full object-cover -scale-x-100',
    playsinline: true,
    muted: true,
    autoplay: true,
    'aria-hidden': 'true',
  });
  /** Video ile aynı boyut ve aynı aynalama: ağ yüzün tam üstüne düşer. */
  private readonly overlay = h('canvas', { class: 'absolute inset-0 w-full h-full -scale-x-100 pointer-events-none', 'aria-hidden': 'true' });
  private readonly corners = h('span', { class: 'vf-corners absolute inset-6 cam-wide:inset-8', 'aria-hidden': 'true' });
  private readonly frameEl: HTMLElement;
  private readonly loading = h('div', { class: 'absolute inset-0 z-[5] flex flex-col items-center justify-center gap-3 bg-studio-bg/80 text-studio-muted' });
  private readonly flash = h('div', { class: 'absolute inset-0 z-[6] bg-white pointer-events-none opacity-0 transition-opacity duration-surface-exit' });

  private readonly counter = h('p', { class: 'font-label text-label-md text-studio-muted flex items-baseline gap-2 min-w-0' });
  private readonly skipButton = h(
    'button',
    {
      type: 'button',
      hidden: true,
      dataset: { skipStage: '' },
      class:
        'inline-flex items-center gap-1 px-3 py-1.5 -mr-1 rounded-full font-label text-label-md text-studio-muted hover:text-studio-text hover:bg-white/[0.06] active:translate-y-px transition-[background-color,color,transform] duration-state-change',
      onClick: () => this.skip(),
    },
    'Bu açıyı atla',
    icon('skip_next', 'text-body-md'),
  );

  private readonly instructionIcon = h('span', { class: 'shrink-0 flex items-center' });
  private readonly instructionText = h('span', { class: 'min-w-0' });
  private readonly instruction = h(
    'div',
    { class: 'flex items-center gap-2.5 font-display font-medium tracking-[-0.015em] text-[22px] leading-[28px] cam-wide:text-[30px] cam-wide:leading-[38px] cam-wide:justify-center transition-colors duration-surface-enter' },
    this.instructionIcon,
    this.instructionText,
  );
  private readonly hintText = h('p', { class: 'font-body text-body-md cam-wide:text-[15px] cam-wide:leading-[22px] text-studio-muted min-h-[21px] cam-wide:min-h-[22px] max-w-[52ch] cam-wide:mx-auto transition-colors duration-surface-enter' });
  private readonly typedInstruction = new Typewriter(this.instructionText, { cps: 40, caret: true });
  private readonly typedHint = new Typewriter(this.hintText, { cps: 85 });
  private readonly progressBar = h('span', { class: 'block h-full rounded-full bg-stage-accent origin-left scale-x-0 transition-transform duration-[90ms] ease-linear' });
  /** Ekran okuyucu ve testler için tam metin (yazılan metin aria-hidden). */
  private readonly live = h('div', { class: 'sr-only', 'aria-live': 'polite' });
  private readonly liveInstruction = h('p');
  private readonly liveHint = h('p');

  private readonly steps = h('ol', {
    class:
      'absolute z-20 right-3 top-1/2 -translate-y-1/2 flex flex-col gap-2 cam-wide:static cam-wide:translate-y-0 cam-wide:justify-center cam-wide:gap-3 cam-wide:py-2 cam-wide:overflow-y-auto',
    'aria-label': 'Çekim adımları',
  });
  private readonly summary = h('p', { class: 'font-body text-body-sm text-studio-muted tabular-nums', role: 'status' });
  private readonly cancelButton = button({ variant: 'stage', label: 'İptal', className: 'px-5 py-2.5 rounded-md', onClick: () => this.cancel() });
  private readonly primaryButton = button({
    variant: 'accent',
    icon: 'check',
    label: 'Çekimleri kullan',
    className: 'px-5 py-2.5 rounded-md',
    disabled: true,
    onClick: () => this.primaryAction(),
  });

  constructor() {
    super(undefined);
    this.video.muted = true;
    this.live.append(this.liveInstruction, this.liveHint);
    this.frameEl = h(
      'div',
      {
        dataset: { cameraFrame: '' },
        class:
          'absolute inset-0 overflow-hidden bg-black isolate cam-wide:relative cam-wide:inset-auto cam-wide:h-full cam-wide:aspect-[4/3] cam-wide:max-w-[calc(100%-112px)] cam-wide:rounded-[22px] cam-wide:ring-1 cam-wide:ring-white/[0.07] cam-wide:shadow-[0_40px_80px_-30px_rgb(0_0_0/0.9)]',
      },
      this.video,
      this.overlay,
      this.corners,
      this.flash,
      this.loading,
    );
  }

  protected render(): HTMLElement {
    const root = (this.rootEl = h(
      'div',
      {
        dataset: { cameraPanel: '' },
        class: 'studio-ground on-stage fixed inset-0 z-30 text-studio-text flex flex-col overflow-hidden',
      },
      h('h1', { class: 'sr-only' }, 'Kamerayla çek'),
      this.body,
    ));
    root.style.setProperty('--pose-accent', '#7CCAD8');

    const filled = Object.fromEntries(GUIDED_ORDER.map((slot) => [slot, isFilled(slot)])) as Record<GuidedSlot, boolean>;
    const plan = initialTargets(filled, this.explicit);
    this.targets = plan.targets;
    for (const slot of plan.suggested) this.chosen.add(slot);
    if (plan.needsChoice) this.showChooser();
    else queueMicrotask(() => void this.start());
    return root;
  }

  protected override onAttach(): void {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') this.cancel();
    };
    document.addEventListener('keydown', onKey);
    this.own(() => document.removeEventListener('keydown', onKey));
    // Sayfa kaydırılmasın: tüm ekran kamera.
    const previous = document.documentElement.style.overflow;
    document.documentElement.style.overflow = 'hidden';
    this.own(() => {
      document.documentElement.style.overflow = previous;
    });
  }

  protected override onDestroy(): void {
    this.shutdown();
    for (const shot of this.shots.values()) URL.revokeObjectURL(shot.url);
    this.shots.clear();
  }

  /** Kamera ve analiz hemen durur; geç gelen sonuçlar hiçbir şeyi değiştirmez. */
  private shutdown(): void {
    if (this.closed) return;
    this.closed = true;
    this.attempt++;
    window.clearTimeout(this.pauseTimer);
    window.clearTimeout(this.hintTimer);
    this.typedInstruction.stop();
    this.typedHint.stop();
    this.session?.stop();
    this.session = null;
    this.mesh?.stop();
    stopStream(this.stream);
    this.stream = null;
    this.video.srcObject = null;
    this.shutter.close();
  }

  private cancel(): void {
    this.shutdown();
    leaveCamera();
  }

  private root(): HTMLElement {
    return this.rootEl;
  }

  // ------------------------------------------------------------ Seçim (zorunlu üçü doluysa)

  private showChooser(): void {
    this.phase = 'choose';
    this.root().dataset.phase = 'choose';
    const cards = GUIDED_ORDER.map((slot) => {
      const card = h('button', {
        type: 'button',
        dataset: { chooseSlot: slot },
        onClick: () => {
          if (this.chosen.has(slot)) this.chosen.delete(slot);
          else this.chosen.add(slot);
          paint();
        },
      });
      const paint = () => {
        const on = this.chosen.has(slot);
        card.setAttribute('aria-pressed', String(on));
        setClass(
          card,
          cx(
            'group relative flex flex-col gap-2.5 text-left rounded-xl transition-[transform] duration-surface-enter ease-out-expo active:translate-y-px',
          ),
        );
        const preview = appStore.get().capture[slot].previewUrl;
        const illustration = poseIllustration(slot, 'lg');
        illustration.setAttribute('class', 'w-1/2 h-auto text-studio-faint group-hover:text-studio-muted transition-colors duration-state-change');
        replaceContent(
          card,
          h(
            'span',
            {
              class: cx(
                'relative flex items-center justify-center aspect-[3/4] rounded-xl overflow-hidden bg-studio-plate ring-1 transition-[box-shadow,background-color] duration-surface-enter',
                on ? 'ring-stage-accent shadow-[0_0_0_1px_theme(colors.stage-accent),0_18px_40px_-18px_rgb(124_202_216/0.45)]' : 'ring-studio-line group-hover:ring-studio-line-strong group-hover:bg-studio-raised',
              ),
            },
            preview ? h('img', { src: preview, alt: SLOT_COPY[slot].alt, class: cx('w-full h-full object-cover transition-opacity duration-surface-enter', on ? 'opacity-100' : 'opacity-60') }) : illustration,
            h(
              'span',
              {
                class: cx(
                  'absolute top-2.5 right-2.5 w-6 h-6 rounded-full flex items-center justify-center border transition-colors duration-state-change',
                  on ? 'bg-stage-accent border-stage-accent text-stage-ink' : 'bg-black/40 border-white/40 text-transparent',
                ),
              },
              icon('check', 'text-body-md'),
            ),
          ),
          h(
            'span',
            { class: 'flex flex-col gap-0.5 px-0.5' },
            h('span', { class: 'font-label text-label-lg text-studio-text leading-tight' }, shortTitle(slot)),
            h('span', { class: 'font-body text-label-md text-studio-muted' }, preview ? 'Mevcut fotoğraf' : isRequiredSlot(slot) ? 'Zorunlu · boş' : 'İsteğe bağlı'),
          ),
        );
        this.updateFooter();
      };
      paint();
      return card;
    });

    replaceContent(
      this.body,
      h(
        'div',
        { class: 'flex-1 min-h-0 overflow-y-auto px-5 pt-[max(24px,env(safe-area-inset-top))] pb-6 cam-wide:px-10 cam-wide:pt-14 animate-rise-in' },
        h(
          'div',
          { class: 'max-w-[960px] mx-auto flex flex-col gap-8' },
          h(
            'div',
            { class: 'flex flex-col gap-2 max-w-[56ch]' },
            h('h2', { class: 'font-display font-medium text-[26px] leading-[32px] cam-wide:text-[34px] cam-wide:leading-[42px] tracking-[-0.02em] text-studio-text' }, 'Hangi açıları çekmek istiyorsunuz?'),
            h('p', { class: 'font-body text-body-md text-studio-muted' }, 'Zorunlu üç fotoğrafınız hazır. Eksik ek açılar önceden seçildi; seçmedikleriniz olduğu gibi kalır.'),
          ),
          h('div', { class: 'grid grid-cols-3 gap-x-3 gap-y-6 sm:grid-cols-6 sm:gap-4' }, cards),
        ),
      ),
      this.footer(),
    );
    this.updateFooter();
  }

  private footer(): HTMLElement {
    return h(
      'footer',
      {
        class:
          'relative z-20 flex items-center gap-3 px-5 pt-4 pb-[max(16px,env(safe-area-inset-bottom))] cam-wide:px-10 cam-wide:pb-7 flex-wrap justify-between',
      },
      h('div', { class: 'min-w-0' }, this.summary),
      h('div', { class: 'flex items-center gap-2.5 ml-auto' }, this.cancelButton, this.primaryButton),
    );
  }

  // ------------------------------------------------------------ Kamera ve model

  private async start(): Promise<void> {
    if (this.closed) return;
    const attempt = ++this.attempt;
    this.phase = 'starting';
    this.root().dataset.phase = 'starting';
    this.showLiveLayout();
    this.shutter.prime();
    this.setLoading('Kamera açılıyor');
    this.setInstruction('Kamera hazırlanıyor', '', 'idle');

    const blocked = cameraPrecheck();
    if (blocked) return this.showError(blocked);

    // Modeller, izin penceresi açıkken paralel iner; yalnızca bu sayfa açılınca istenir.
    const modelPromise = loadFaceLandmarker();
    modelPromise.catch(() => undefined);

    let stream: MediaStream;
    try {
      stream = await openCamera();
    } catch (error) {
      if (attempt !== this.attempt) return;
      return this.showError(error instanceof CameraError ? error.kind : 'unknown');
    }
    if (attempt !== this.attempt) {
      stopStream(stream);
      return;
    }
    this.stream = stream;
    stream.getVideoTracks()[0]?.addEventListener('ended', () => {
      if (attempt === this.attempt && !this.closed) this.showError('busy');
    });
    this.video.srcObject = stream;
    void this.video.play().catch(() => undefined);
    this.setLoading('Yüz takibi hazırlanıyor');

    try {
      this.model = await modelPromise;
    } catch (error) {
      console.error('[kamera] model yüklenemedi', error);
      if (attempt === this.attempt) this.showError('model');
      return;
    }
    if (attempt !== this.attempt) return;

    this.mesh?.stop();
    this.mesh = new MeshOverlay(this.overlay, this.model, prefersReducedMotion());
    this.mesh.start();
    this.session = new FaceCaptureSession(this.video, this.model, {
      onFrame: (view) => this.onFrame(view),
      onAccepted: (stage, file, neutral) => this.onAccepted(attempt, stage, file, neutral),
      onError: (error) => {
        console.error('[kamera] analiz hatası', error);
        if (attempt === this.attempt) this.showError('model');
      },
    });
    this.phase = 'live';
    this.root().dataset.phase = 'live';
    this.loading.hidden = true;
    this.advance();
  }

  private showError(kind: CameraErrorKind): void {
    if (this.closed) return;
    this.attempt++;
    this.session?.stop();
    this.session = null;
    this.mesh?.stop();
    stopStream(this.stream);
    this.stream = null;
    this.video.srcObject = null;
    this.phase = 'error';
    const root = this.root();
    root.dataset.phase = 'error';
    root.dataset.error = kind;

    const copy = CAMERA_ERROR_COPY[kind];
    const fallback = button({
      variant: 'accent',
      icon: 'upload_file',
      label: 'Dosyadan devam et',
      className: 'px-5 py-2.5 rounded-md',
      attrs: { autofocus: true },
      onClick: () => this.cancel(),
    });
    const iconName = kind === 'insecure' ? 'lock' : kind === 'model' ? 'face_retouching_off' : kind === 'denied' ? 'no_photography' : 'videocam_off';
    replaceContent(
      this.body,
      h(
        'div',
        { class: 'flex-1 flex flex-col items-center justify-center text-center gap-5 px-6 py-10 animate-rise-in' },
        h('span', { class: 'w-14 h-14 rounded-full bg-studio-raised ring-1 ring-studio-line flex items-center justify-center text-stage-accent' }, icon(iconName, 'text-headline-md')),
        h(
          'div',
          { class: 'flex flex-col gap-1.5 max-w-[46ch]' },
          h('p', { class: 'font-display font-medium text-[22px] leading-[28px] tracking-[-0.01em] text-studio-text' }, copy.title),
          h('p', { class: 'font-body text-body-md text-studio-muted' }, copy.message),
          h('p', { class: 'font-body text-body-sm text-studio-faint' }, 'Yükleme ekranındaki fotoğraflarınız olduğu gibi duruyor.'),
        ),
        h(
          'div',
          { class: 'flex flex-wrap items-center justify-center gap-2.5 pt-1' },
          fallback,
          copy.retry ? button({ variant: 'stage', icon: 'refresh', label: 'Yeniden dene', className: 'px-5 py-2.5 rounded-md', onClick: () => void this.start() }) : null,
        ),
      ),
      this.footer(),
    );
    queueMicrotask(() => fallback.focus());
    this.updateFooter();
  }

  // ------------------------------------------------------------ Canlı çekim

  private showLiveLayout(): void {
    this.loading.hidden = false;
    this.mesh?.clear();
    replaceContent(
      this.body,
      h(
        'div',
        {
          dataset: { cameraStage: '' },
          class: 'relative flex-1 min-h-0 flex flex-col cam-wide:px-10 cam-wide:pt-6 cam-wide:gap-5',
        },
        // Üst: adım, yönerge (yazılarak) ve bekleme ilerlemesi. Telefonda videonun üstünde, gölgeli.
        h(
          'header',
          {
            class:
              'absolute inset-x-0 top-0 z-10 px-5 pt-[max(14px,env(safe-area-inset-top))] pb-14 bg-gradient-to-b from-black/90 from-25% via-black/70 via-60% to-transparent [text-shadow:0_1px_14px_rgb(0_0_0/0.85)] cam-wide:[text-shadow:none] cam-wide:static cam-wide:p-0 cam-wide:bg-none flex flex-col gap-3 cam-wide:gap-4',
          },
          h('div', { class: 'flex items-center justify-between gap-3 min-h-[32px]' }, this.counter, this.skipButton),
          h(
            'div',
            { class: 'flex flex-col gap-2 pr-14 cam-wide:pr-0 cam-wide:items-center cam-wide:text-center' },
            this.instruction,
            this.hintText,
            h('span', { class: 'block h-[3px] w-full max-w-[260px] rounded-full bg-white/[0.12] overflow-hidden mt-1' }, this.progressBar),
          ),
          this.live,
        ),
        // Orta: video ve yanında çekim sütunu.
        h('div', { class: 'relative flex-1 min-h-0 cam-wide:flex cam-wide:items-stretch cam-wide:justify-center cam-wide:gap-6' }, this.frameEl, this.steps),
        // Alt: eylemler. Telefonda videonun üstünde, gölgeli.
        h(
          'div',
          { class: 'absolute inset-x-0 bottom-0 z-10 pt-14 bg-gradient-to-t from-black/85 via-black/50 to-transparent cam-wide:static cam-wide:pt-0 cam-wide:bg-none' },
          this.footer(),
        ),
      ),
    );
    this.renderSteps();
    this.updateFooter();
  }

  private setLoading(text: string): void {
    this.loading.hidden = false;
    replaceContent(this.loading, icon('progress_activity', 'text-headline-md text-stage-accent animate-spin'), h('p', { class: 'font-body text-body-md' }, text));
  }

  /** Sıradaki aşamaya geç ya da tümü bittiyse analizi durdur. */
  private advance(): void {
    if (this.closed || this.phase !== 'live') return;
    const stage = nextStage(this.targets, new Set(this.shots.keys()), this.neutral !== null);
    this.stage = stage;
    this.session?.setStage(stage, this.neutral);
    if (stage) this.mesh?.restart();
    else this.mesh?.setView(null);
    this.setBanner(stage, null, null);
    this.renderSteps();
    this.updateFooter();
  }

  private onFrame(view: FrameView): void {
    if (this.closed || view.stage !== this.stage) return;
    this.mesh?.setView(view);
    this.setBanner(view.stage, view.state, view.occlusion);
  }

  private onAccepted(attempt: number, stage: CaptureStage, file: File | null, neutral: Neutral): void {
    if (attempt !== this.attempt || this.closed) return;
    if (stage === 'front' || stage === 'calibrate') this.neutral = neutral;
    if (file && stage !== 'calibrate') {
      const previous = this.shots.get(stage);
      if (previous) URL.revokeObjectURL(previous.url);
      this.shots.set(stage, { file, url: URL.createObjectURL(file) });
    }

    // Kısa onay: deklanşör sesi ve ışığı, "Çekildi"; ardından sonraki açı. Düz bakış ölçümü fotoğraf değildir, sessizdir.
    if (stage !== 'calibrate') this.shutter.play();
    this.flash.style.transitionDuration = '0ms';
    this.flash.style.opacity = stage === 'calibrate' || prefersReducedMotion() ? '0' : '0.5';
    requestAnimationFrame(() => {
      this.flash.style.transitionDuration = '';
      this.flash.style.opacity = '0';
    });
    this.lastBanner = `${stage}:accepted`;
    this.setInstruction(stage === 'calibrate' ? 'Düz bakış ölçüldü' : `${SLOT_COPY[stage].title} çekildi`, '', 'done');
    this.progressBar.style.transform = 'scaleX(1)';
    this.renderSteps();
    this.updateFooter();
    window.clearTimeout(this.pauseTimer);
    this.pauseTimer = window.setTimeout(() => this.advance(), CAPTURE_CONFIG.acceptedPauseMs);
  }

  /** Bu oturumdaki bir çekimi yeniden çek ya da korunuyor olan bir alanı çekime ekle. */
  private retake(slot: GuidedSlot): void {
    const shot = this.shots.get(slot);
    if (shot) {
      URL.revokeObjectURL(shot.url);
      this.shots.delete(slot);
    }
    if (!this.targets.includes(slot)) this.targets = orderSlots([...this.targets, slot]);
    window.clearTimeout(this.pauseTimer);
    this.advance();
  }

  /** Yönerge: ana satır hemen yazılır, ipucu kısa bir süre sabit kalırsa yazılır (titreme olmaz). */
  private setInstruction(title: string, hint: string, tone: 'idle' | 'turn' | 'hold' | 'done' | 'warn', arrow?: string): void {
    const warn = tone === 'warn';
    setClass(
      this.instruction,
      cx(
        'flex items-center gap-2.5 font-display font-medium tracking-[-0.015em] text-[22px] leading-[28px] cam-wide:text-[30px] cam-wide:leading-[38px] cam-wide:justify-center transition-colors duration-surface-enter',
        warn ? 'text-studio-warn-text warn-pulse' : 'text-studio-text',
      ),
    );
    setClass(
      this.hintText,
      cx(
        'font-body text-body-md cam-wide:text-[15px] cam-wide:leading-[22px] min-h-[21px] cam-wide:min-h-[22px] max-w-[52ch] cam-wide:mx-auto transition-colors duration-surface-enter',
        warn ? 'text-studio-warn-text/90' : 'text-studio-muted',
      ),
    );
    const iconName = warn ? 'error' : tone === 'done' ? 'check_circle' : arrow;
    replaceContent(
      this.instructionIcon,
      iconName
        ? icon(
            iconName,
            cx(
              'text-[24px] cam-wide:text-[30px]',
              warn ? 'text-studio-warn icon-filled' : tone === 'done' ? 'text-stage-accent icon-filled animate-pop-in' : 'text-stage-accent',
            ),
          )
        : null,
    );
    this.typedInstruction.set(title);
    this.liveInstruction.textContent = title;
    this.liveHint.textContent = hint;
    // İpucu: uyarı ve onay hemen; diğerleri kısa süre sabit kalınca.
    window.clearTimeout(this.hintTimer);
    this.pendingHint = hint;
    if (warn || !hint || tone === 'done') this.typedHint.set(hint);
    else this.hintTimer = window.setTimeout(() => this.typedHint.set(this.pendingHint), 180);
  }

  private setBanner(stage: CaptureStage | null, state: GateState | null, occlusion: OcclusionView | null): void {
    let key: string;
    let title: string;
    let hint: string;
    let tone: 'idle' | 'turn' | 'hold' | 'warn' | 'done' = 'turn';
    const blocked = occlusion?.blocker ?? null;
    if (!stage) {
      key = 'done';
      title = 'Seçilen açılar çekildi';
      hint = '"Çekimleri kullan" ile fotoğraflar yükleme alanlarına eklenir.';
      tone = 'done';
    } else if (blocked && occlusion) {
      ({ title, hint } = blockerCopy(occlusion));
      key = `${stage}:block:${blocked}:${blocked === 'expression' ? occlusion.expression : occlusion.cover}`;
      tone = 'warn';
    } else {
      title = STAGE_INSTRUCTION[stage];
      if (state?.issue) {
        key = `${stage}:${state.issue}`;
        hint = issueHint(stage, state.issue);
      } else if (state?.profileHold) {
        key = `${stage}:profile`;
        hint = 'Böyle kalın, profil çekiliyor…';
        tone = 'hold';
      } else if (state && state.progress > 0) {
        key = `${stage}:hold`;
        hint = 'Böyle kalın…';
        tone = 'hold';
      } else {
        key = `${stage}:idle`;
        hint =
          stage === 'calibrate'
            ? 'Ön fotoğrafınız korunuyor; yalnızca düz bakışınız ölçülüyor.'
            : stage === 'right_90' || stage === 'left_90'
              ? 'Yüzünüz ekrandan çıkana kadar dönün ve öyle kalın.'
              : '';
      }
    }

    this.progressBar.style.transform = `scaleX(${blocked ? 0 : (state?.progress ?? (stage ? 0 : 1))})`;
    // Testler ve hata ayıklama için: son karenin sorunu ve ölçülen sapma.
    const data = this.live.dataset;
    data.issue = state?.issue ?? '';
    data.blocker = blocked ?? '';
    data.yaw = state?.yaw == null ? '' : state.yaw.toFixed(1);
    data.pitch = state?.pitch == null ? '' : state.pitch.toFixed(1);
    data.profileHold = state?.profileHold ? 'true' : '';
    this.corners.style.setProperty('--vf-color', blocked ? 'rgb(255 92 82 / 0.85)' : tone === 'hold' ? 'rgb(190 238 246 / 0.9)' : 'rgb(124 202 216 / 0.5)');
    setClass(this.corners, cx('vf-corners absolute', tone === 'hold' ? 'inset-3 cam-wide:inset-5' : 'inset-6 cam-wide:inset-8'));
    if (key === this.lastBanner) return;
    this.lastBanner = key;

    // Önizleme aynalı: kişinin sağı ekranın sağındadır.
    const arrow =
      stage === 'right_45' || stage === 'right_90'
        ? 'arrow_forward'
        : stage === 'left_45' || stage === 'left_90'
          ? 'arrow_back'
          : stage === 'base'
            ? 'arrow_upward'
            : 'center_focus_strong';
    this.setInstruction(title, hint, tone, tone === 'done' ? undefined : arrow);

    const order = orderSlots(this.targets);
    const index = stage && stage !== 'calibrate' ? order.indexOf(stage) + 1 : 0;
    replaceContent(
      this.counter,
      !stage
        ? h('span', { class: 'text-studio-text' }, 'Tamamlandı')
        : stage === 'calibrate'
          ? h('span', { class: 'text-studio-text' }, 'Hazırlık · düz bakış')
          : [
              h('span', { class: 'font-mono text-mono-md text-studio-text tabular-nums' }, `${index} / ${order.length}`),
              h('span', { class: 'truncate' }, SLOT_COPY[stage].title),
            ],
    );
    this.root().querySelector<HTMLElement>('[data-camera-stage]')?.setAttribute('data-stage', stage ?? 'done');
    // İsteğe bağlı açılar atlanabilir.
    this.skipButton.hidden = !stage || stage === 'calibrate' || isRequiredSlot(stage);
  }

  /** İsteğe bağlı açıyı bu oturumda çekmeden geç; yandaki sütundan yeniden eklenebilir. */
  private skip(): void {
    const stage = this.stage;
    if (!stage || stage === 'calibrate' || isRequiredSlot(stage)) return;
    this.targets = this.targets.filter((slot) => slot !== stage);
    window.clearTimeout(this.pauseTimer);
    this.advance();
  }

  // ------------------------------------------------------------ Çekim sütunu ve alt çubuk

  /**
   * Yanda alt alta duran kareler. Menü yok: çekilen kareye dokununca yeniden çekilir, boş
   * isteğe bağlı kareye dokununca çekime eklenir.
   */
  private renderSteps(): void {
    const items = GUIDED_ORDER.map((slot) => {
      const shot = this.shots.get(slot);
      const existing = appStore.get().capture[slot];
      const targeted = this.targets.includes(slot);
      const current = this.phase === 'live' && this.stage === slot;
      const state = shot ? 'captured' : current ? 'current' : targeted ? 'pending' : existing.status === 'ready' ? 'kept' : 'empty';
      const thumbSrc = shot?.url ?? (existing.status === 'ready' ? existing.previewUrl : null);
      const illustration = poseIllustration(slot, 'sm');
      illustration.setAttribute('class', cx('w-[62%] h-auto transition-colors duration-surface-enter', current ? 'text-studio-text' : 'text-studio-faint'));
      const canAct = this.phase === 'live' && !current && (state === 'captured' || state === 'kept' || state === 'empty');
      const label = state === 'empty' ? `${SLOT_COPY[slot].title} çek` : `${SLOT_COPY[slot].title} yeniden çek`;

      const frame = h(
        canAct ? 'button' : 'span',
        {
          ...(canAct ? { type: 'button', dataset: { retake: slot }, 'aria-label': label, title: label, onClick: () => this.retake(slot) } : {}),
          class: cx(
            'group/thumb relative block w-11 h-[58px] cam-wide:w-auto cam-wide:h-[clamp(56px,8.6vh,92px)] cam-wide:aspect-[3/4] rounded-lg overflow-hidden bg-studio-plate/90 flex items-center justify-center transition-[box-shadow,transform,opacity] duration-surface-enter ease-out-expo',
            current
              ? 'ring-2 ring-stage-accent shadow-[0_0_24px_-4px_rgb(124_202_216/0.55)] scale-[1.04]'
              : shot
                ? 'ring-1 ring-stage-accent/60'
                : 'ring-1 ring-white/[0.12]',
            canAct && 'hover:ring-studio-text/70 active:translate-y-px',
            state === 'empty' && 'opacity-70',
          ),
        },
        thumbSrc
          ? h('img', { src: thumbSrc, alt: '', class: cx('absolute inset-0 w-full h-full object-cover', shot ? 'animate-photo-reveal' : 'opacity-55 grayscale-[40%]') })
          : illustration,
        shot ? h('span', { class: 'absolute bottom-1 right-1 w-4 h-4 rounded-full bg-stage-accent text-stage-ink flex items-center justify-center' }, icon('check', 'text-[12px]')) : null,
        canAct
          ? h(
              'span',
              { class: 'absolute inset-0 flex items-center justify-center bg-black/55 opacity-0 group-hover/thumb:opacity-100 group-focus-visible/thumb:opacity-100 transition-opacity duration-state-change' },
              icon(state === 'empty' ? 'add_a_photo' : 'replay', 'text-title-md text-white'),
            )
          : null,
      );
      const status = { captured: 'Çekildi', current: 'Şimdi', pending: 'Sırada', kept: 'Mevcut', empty: isRequiredSlot(slot) ? 'Boş' : 'İsteğe bağlı' }[state];
      return h(
        'li',
        { dataset: { step: slot, state }, 'aria-current': current ? 'step' : undefined, class: 'flex flex-col items-center gap-1' },
        frame,
        h(
          'span',
          { class: 'sr-only cam-wide:not-sr-only cam-wide:flex cam-wide:flex-col cam-wide:items-center font-label text-[11px] leading-[13px] text-center' },
          h('span', { class: cx(current ? 'text-studio-text' : 'text-studio-muted') }, `${ANGLE[slot]} ${shortTitle(slot)}`),
          h('span', { class: 'sr-only' }, ` · ${status}`),
        ),
      );
    });
    replaceContent(this.steps, items);
  }

  private updateFooter(): void {
    if (this.phase === 'choose') {
      const count = this.chosen.size;
      this.summary.textContent = count ? `${count} açı çekilecek` : 'En az bir açı seçin';
      this.primaryButton.hidden = false;
      updateButton(this.primaryButton, { label: 'Çekime başla', icon: 'photo_camera', disabled: count === 0 });
      return;
    }
    const count = this.shots.size;
    const kept = GUIDED_ORDER.filter((slot) => !this.shots.has(slot) && isFilled(slot)).length;
    this.summary.textContent = count
      ? `${count} yeni çekim${kept ? ` · ${kept} mevcut fotoğraf korunuyor` : ''}`
      : this.phase === 'error'
        ? ''
        : 'Henüz çekim yok';
    // Hata ekranında kurtarılacak çekim yoksa eylem gösterilmez (yalnızca İptal ve hata eylemleri).
    this.primaryButton.hidden = this.phase === 'error' && count === 0;
    const finished = this.phase === 'live' && !this.stage && count > 0;
    updateButton(this.primaryButton, {
      label: 'Çekimleri kullan',
      icon: 'check',
      disabled: count === 0,
      className: cx('px-5 py-2.5 rounded-md', finished && 'btn-attention'),
    });
  }

  private primaryAction(): void {
    if (this.closed) return;
    if (this.phase === 'choose') {
      if (!this.chosen.size) return;
      this.targets = orderSlots([...this.chosen]);
      void this.start();
      return;
    }
    if (!this.shots.size) return;
    // Yalnızca bu oturumda çekilen açılar, elle seçimle aynı yoldan alanlara yazılır.
    const shots = [...this.shots].map(([slot, shot]) => [slot, shot.file] as const);
    this.shutdown();
    for (const [slot, file] of shots) void captureActions.selectFile(slot, file, { verified: true });
    leaveCamera();
  }
}

import { Component } from '@/core/component';
import { cx, h, icon, replaceContent } from '@/core/dom';
import { modalManager } from '@/core/modalManager';
import { GUIDED_ORDER, type GuidedSlot } from '@/services/camera/captureConfig';
import { loadFaceLandmarker } from '@/services/camera/faceLandmarker';
import { mapNormalizedPoint } from '@/services/camera/frameGeometry';
import { VideoScanSession } from '@/services/camera/videoScanSession';
import { pickFile, VIDEO_ACCEPT } from '@/services/media';
import { SLOT_COPY } from '@/shared/catalog';
import { button, updateButton } from '@/shared/ui/button';
import { captureActions } from '@/state/actions';

const shortTitle = (slot: GuidedSlot): string => SLOT_COPY[slot].title.replace(/\s*\(.*\)$/, '');

const BLOCKER_TEXT = {
  glasses: 'Gözlük algılandı: gözlüklü kareler alınmaz',
  forehead: 'Alın kapalı: ön ve çapraz kareler alınmaz',
  expression: 'İfade nötr değil: ön ve çapraz kareler alınmaz',
} as const;

/** "Video ile tanımla": video seçtirir ve pencerede açar. */
export async function openVideoScan(): Promise<void> {
  const file = await pickFile({ accept: VIDEO_ACCEPT });
  if (file) modalManager.open(new VideoScanModal({ file }));
}

/**
 * Yüklenen videoyu kullanıcının önünde oynatır; yüz kamera sayfasındaki kurallarla doğru poza
 * geldiği anlarda kare alınır ve gösterilir. Video bitince yalnızca yakalanan açıların alanları
 * doldurulur. Video ve kareler cihazda kalır.
 */
export class VideoScanModal extends Component<{ file: File }> {
  private session: VideoScanSession | null = null;
  private readonly shots = new Map<GuidedSlot, { file: File; url: string }>();
  private readonly url = URL.createObjectURL(this.props.file);
  private finished = false;
  private applied = false;
  private video!: HTMLVideoElement;
  private overlay!: HTMLCanvasElement;
  private flash!: HTMLElement;
  private status!: HTMLElement;
  private progress!: HTMLElement;
  private chips = new Map<GuidedSlot, HTMLElement>();
  private action!: HTMLElement;

  protected render(): HTMLElement {
    this.video = h('video', { class: 'absolute inset-0 w-full h-full object-contain bg-black', playsinline: true, muted: true }) as HTMLVideoElement;
    this.video.muted = true;
    this.video.playsInline = true;
    this.video.preload = 'auto';
    this.video.src = this.url;
    this.overlay = h('canvas', { class: 'absolute inset-0 w-full h-full pointer-events-none' });
    this.flash = h('div', { class: 'absolute inset-0 bg-white pointer-events-none opacity-0 transition-opacity duration-300' });
    this.status = h('p', { class: 'font-body text-body-sm text-studio-muted min-h-5', role: 'status' }, 'Yüz takip modeli yükleniyor…');
    this.progress = h('span', { class: 'absolute inset-y-0 left-0 w-full origin-left bg-stage-accent scale-x-0' });

    const chips = GUIDED_ORDER.map((slot) => {
      const chip = h('li', { class: 'flex flex-col items-center gap-1.5 w-[72px]' });
      this.chips.set(slot, chip);
      this.renderChip(slot);
      return chip;
    });

    this.action = button({
      variant: 'accent',
      label: 'Durdur ve kullan',
      icon: 'check',
      className: 'gap-2 px-5 py-2.5 rounded-lg',
      onClick: () => this.finish(),
    });

    this.video.addEventListener('ended', () => this.finish());
    this.video.addEventListener('timeupdate', () => {
      const d = this.video.duration;
      if (d > 0) this.progress.style.transform = `scaleX(${Math.min(1, this.video.currentTime / d)})`;
    });
    this.video.addEventListener('error', () => this.fail('Video açılamadı. MP4 (H.264) ya da WebM biçiminde bir video deneyin.'));

    return h(
      'div',
      {
        role: 'dialog',
        'aria-modal': 'true',
        'aria-labelledby': 'video-scan-title',
        class: 'w-[min(920px,100%)] max-h-[calc(100dvh-2rem)] flex flex-col rounded-2xl bg-studio-bg ring-1 ring-white/[0.08] shadow-2xl text-studio-text overflow-hidden',
      },
      h(
        'header',
        { class: 'flex items-start justify-between gap-4 px-6 pt-5 pb-4' },
        h(
          'div',
          null,
          h('h2', { id: 'video-scan-title', class: 'font-title text-[18px] leading-6 font-medium' }, 'Video ile tanımla'),
          h('p', { class: 'mt-1 font-body text-body-sm text-studio-faint max-w-[62ch]' }, 'Video oynarken yüz her açıya doğru pozda geldiğinde kare alınır. Önce düz bakış, sonra sağa, sola ve geriye dönüş. Video cihazınızdan çıkmaz.'),
        ),
        button({ variant: 'ghost', icon: 'close', ariaLabel: 'Kapat', className: 'p-2 rounded-lg', onClick: () => modalManager.close() }),
      ),
      h('div', { class: 'relative bg-black aspect-video max-h-[56dvh] w-full' }, this.video, this.overlay, this.flash),
      h('div', { class: 'relative h-[3px] bg-white/[0.08] overflow-hidden' }, this.progress),
      h('ul', { class: 'flex flex-wrap justify-center gap-3 px-6 pt-5', 'aria-label': 'Açılar' }, chips),
      h('footer', { class: 'flex items-center justify-between gap-4 px-6 py-5' }, this.status, this.action),
    );
  }

  protected override onAttach(): void {
    void this.start();
  }

  private async start(): Promise<void> {
    try {
      const model = await loadFaceLandmarker();
      if (this.isDestroyed) return;
      this.session = new VideoScanSession(this.video, model, {
        onFrame: (view) => this.onFrame(view),
        onCaptured: (slot, file) => this.onCaptured(slot, file),
      });
      this.setStatus('Önce düz bakış aranıyor…');
      await this.video.play();
    } catch (error) {
      console.error('[video] başlatılamadı', error);
      this.fail('Video oynatılamadı ya da yüz takip modeli yüklenemedi.');
    }
  }

  private onFrame(view: { landmarks: ReadonlyArray<{ x: number; y: number }> | null; blocker: keyof typeof BLOCKER_TEXT | null; videoWidth: number; videoHeight: number; hint: string | null }): void {
    if (this.finished) return;
    const canvas = this.overlay;
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
    }
    const ctx = canvas.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);
    if (view.landmarks) {
      // object-contain: videonun kutuya sığan dönüşümü (cover yerine en küçük ölçek).
      const scale = Math.min(rect.width / view.videoWidth, rect.height / view.videoHeight);
      const contain = { scale, offsetX: (rect.width - view.videoWidth * scale) / 2, offsetY: (rect.height - view.videoHeight * scale) / 2 };
      ctx.fillStyle = view.blocker ? 'rgba(255,107,107,0.75)' : 'rgba(124,202,216,0.7)';
      for (let i = 0; i < view.landmarks.length; i += 3) {
        const p = view.landmarks[i]!;
        const q = mapNormalizedPoint(contain, view.videoWidth, view.videoHeight, p.x, p.y);
        ctx.fillRect(q.x - 0.75, q.y - 0.75, 1.5, 1.5);
      }
    }
    const hasNeutral = this.session?.hasNeutral ?? false;
    if (view.blocker) this.setStatus(BLOCKER_TEXT[view.blocker], true);
    else if (!view.landmarks) this.setStatus(hasNeutral ? 'Yüz görünmüyor (profilde normaldir)' : 'Yüz aranıyor…');
    else this.setStatus(hasNeutral ? `Açılar aranıyor · ${this.shots.size} / ${GUIDED_ORDER.length} alındı` : `Önce düz bakış aranıyor${view.hint ? ` · ${view.hint}` : '…'}`);
  }

  private onCaptured(slot: GuidedSlot, file: File): void {
    if (this.isDestroyed || this.applied) return;
    const previous = this.shots.get(slot);
    if (previous) URL.revokeObjectURL(previous.url);
    this.shots.set(slot, { file, url: URL.createObjectURL(file) });
    this.renderChip(slot, true);
    this.flash.style.transitionDuration = '0ms';
    this.flash.style.opacity = '0.45';
    requestAnimationFrame(() => {
      this.flash.style.transitionDuration = '';
      this.flash.style.opacity = '0';
    });
  }

  private renderChip(slot: GuidedSlot, fresh = false): void {
    const chip = this.chips.get(slot)!;
    const shot = this.shots.get(slot);
    replaceContent(
      chip,
      h(
        'span',
        {
          class: cx(
            'relative w-[72px] h-[54px] rounded-lg overflow-hidden flex items-center justify-center ring-1',
            shot ? 'ring-stage-accent/70' : 'ring-white/[0.1] bg-white/[0.03] text-studio-faint',
            fresh && 'animate-pop-in',
          ),
        },
        shot ? h('img', { src: shot.url, alt: SLOT_COPY[slot].alt, class: 'w-full h-full object-cover' }) : icon('hourglass_empty', 'text-[18px]'),
        shot ? h('span', { class: 'absolute top-1 right-1 w-4 h-4 rounded-full bg-stage-accent text-studio-bg flex items-center justify-center' }, icon('check', 'text-[12px]')) : null,
      ),
      h('span', { class: cx('font-label text-label-sm text-center', shot ? 'text-studio-text' : 'text-studio-faint') }, shortTitle(slot)),
    );
  }

  /** Video bitti ya da kullanıcı durdurdu: yalnızca yakalanan açıların alanları doldurulur. */
  private finish(): void {
    if (this.finished) return;
    this.finished = true;
    this.video.pause();
    this.session?.stop();
    const ctx = this.overlay.getContext('2d');
    ctx?.clearRect(0, 0, this.overlay.width, this.overlay.height);
    // toBlob eşzamansızdır; son yakalanan kare dosyaya dönüşsün diye bir tur beklenir.
    window.setTimeout(() => this.apply(), 250);
  }

  private apply(): void {
    if (this.applied || this.isDestroyed) return;
    this.applied = true;
    const got = GUIDED_ORDER.filter((slot) => this.shots.has(slot));
    const missing = GUIDED_ORDER.filter((slot) => !this.shots.has(slot));
    for (const slot of got) void captureActions.selectFile(slot, this.shots.get(slot)!.file, { verified: true });
    if (got.length === 0) {
      this.setStatus('Hiçbir açı yakalanamadı. Videoda önce kameraya düz bakın, sonra başınızı yavaşça çevirin.', true);
    } else {
      const lost = missing.length ? ` Alınamayan: ${missing.map(shortTitle).join(', ')}.` : '';
      this.setStatus(`${got.length} açı alanlarına yerleştirildi.${lost}`);
    }
    updateButton(this.action, { label: 'Kapat', icon: 'close' });
    this.action.onclick = () => modalManager.close();
  }

  private fail(message: string): void {
    this.finished = true;
    this.session?.stop();
    this.setStatus(message, true);
    updateButton(this.action, { label: 'Kapat', icon: 'close' });
    this.action.onclick = () => modalManager.close();
  }

  private setStatus(text: string, warn = false): void {
    if (this.status.textContent === text) return;
    this.status.textContent = text;
    this.status.className = cx('font-body text-body-sm min-h-5', warn ? 'text-studio-warn-text' : 'text-studio-muted');
  }

  protected override onDestroy(): void {
    this.session?.stop();
    this.video.pause();
    this.video.removeAttribute('src');
    this.video.load();
    URL.revokeObjectURL(this.url);
    // Alanlara yerleştirilmeyen önizlemeler bırakılır; yerleştirilen dosyalar mağazada kendi URL'lerini kullanır.
    for (const shot of this.shots.values()) URL.revokeObjectURL(shot.url);
  }
}

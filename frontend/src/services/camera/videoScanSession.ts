import { CAPTURE_CONFIG, GUIDED_ORDER, type GuidedSlot } from './captureConfig';
import { CaptureGate, issueHint, type FrameObservation, type Neutral } from './captureGate';
import { measureExpression } from './expression';
import type { LoadedFaceLandmarker } from './faceLandmarker';
import { fitLongEdge, laplacianVariance } from './frameGeometry';
import { headPoseFromMatrix } from './headPose';
import { OcclusionTracker, measureOcclusion, type Blocker } from './occlusion';

/** Alın ve ifade kuralı canlı çekimdeki gibi yalnızca yüz kameraya dönükken uygulanır. */
const FACING_SLOTS: ReadonlySet<GuidedSlot> = new Set(['front', 'right_45', 'left_45']);
const SHARPNESS_WIDTH = 160;
const MOTION_SIZE = { width: 64, height: 48 };

export interface VideoScanCallbacks {
  /** Her analiz karesinde: yüz noktaları (normalize) ve o an çekimi engelleyen kural. */
  onFrame(view: { landmarks: ReadonlyArray<{ x: number; y: number }> | null; blocker: Blocker | null; videoWidth: number; videoHeight: number; hint: string | null }): void;
  /** Bir açı videoda doğru pozda yakalandı; dosya özgün çözünürlüklü karedir. */
  onCaptured(slot: GuidedSlot, file: File): void;
}

/**
 * Yüklenen videodan açı yakalama. Kamera sayfasıyla aynı model (MediaPipe Face Landmarker +
 * bölütleyici), aynı kabul kapısı (`CaptureGate`) ve aynı eşikler kullanılır. Farkı: kişi açıları
 * herhangi bir sırayla gösterebileceği için ön açı yakalandıktan (nötr bakış ölçüldükten) sonra kalan
 * tüm açıların kapıları aynı anda beslenir. Süreler videonun kendi zamanıyla ölçülür; analiz yavaş
 * kalsa da "500 ms sabit" koşulu videodaki 500 ms'dir. Hiçbir kare cihaz dışına gönderilmez.
 */
export class VideoScanSession {
  private readonly full = document.createElement('canvas');
  private readonly analysis = document.createElement('canvas');
  private readonly sharp = document.createElement('canvas');
  private readonly fullCtx = this.full.getContext('2d', { alpha: false })!;
  private readonly analysisCtx = this.analysis.getContext('2d', { alpha: false })!;
  private readonly sharpCtx = this.sharp.getContext('2d', { alpha: false, willReadFrequently: true })!;
  private readonly motionCanvas = Object.assign(document.createElement('canvas'), MOTION_SIZE);
  private readonly motionCtx = this.motionCanvas.getContext('2d', { alpha: false, willReadFrequently: true })!;
  private previousGray: Float32Array | null = null;
  private readonly tracker = new OcclusionTracker(CAPTURE_CONFIG.blockerOnMs, CAPTURE_CONFIG.blockerOffMs);
  private gates: CaptureGate[] = [new CaptureGate('front', null)];
  private neutral: Neutral | null = null;
  readonly captured = new Set<GuidedSlot>();
  private stopped = false;
  private frameHandle = 0;
  private lastMediaTime = -1;
  private lastAnalysis = -Infinity;
  private lastTimestamp = 0;

  constructor(
    private readonly video: HTMLVideoElement,
    private readonly model: LoadedFaceLandmarker,
    private readonly callbacks: VideoScanCallbacks,
  ) {
    this.schedule();
  }

  get hasNeutral(): boolean {
    return this.neutral !== null;
  }

  stop(): void {
    if (this.stopped) return;
    this.stopped = true;
    if (typeof this.video.cancelVideoFrameCallback === 'function') this.video.cancelVideoFrameCallback(this.frameHandle);
    cancelAnimationFrame(this.frameHandle);
    this.full.width = this.full.height = 0;
  }

  private schedule(): void {
    if (this.stopped) return;
    if (typeof this.video.requestVideoFrameCallback === 'function') {
      this.frameHandle = this.video.requestVideoFrameCallback((now, meta) => this.tick(now, meta.mediaTime));
    } else {
      this.frameHandle = requestAnimationFrame((now) => this.tick(now, this.video.currentTime));
    }
  }

  private tick(now: number, mediaTime: number): void {
    if (this.stopped) return;
    const due = now - this.lastAnalysis >= 1000 / CAPTURE_CONFIG.analysisFps;
    if (due && mediaTime !== this.lastMediaTime && this.video.videoWidth > 0) {
      this.lastAnalysis = now;
      this.lastMediaTime = mediaTime;
      this.analyze(mediaTime * 1000);
    }
    this.schedule();
  }

  private analyze(videoMs: number): void {
    const { video } = this;
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (this.full.width !== width || this.full.height !== height) {
      this.full.width = width;
      this.full.height = height;
    }
    this.fullCtx.drawImage(video, 0, 0, width, height);
    const small = fitLongEdge(width, height, CAPTURE_CONFIG.analysisLongEdge);
    if (this.analysis.width !== small.width || this.analysis.height !== small.height) {
      this.analysis.width = small.width;
      this.analysis.height = small.height;
    }
    this.analysisCtx.drawImage(this.full, 0, 0, small.width, small.height);

    // VIDEO kipindeki model örneği kamera sayfasıyla paylaşılır: zaman damgası kesin artan olmalı.
    const timestamp = Math.max(this.lastTimestamp + 1, Math.round(performance.now()));
    this.lastTimestamp = timestamp;
    const result = this.model.landmarker.detectForVideo(this.analysis, timestamp);
    const landmarks = result.faceLandmarks[0] ?? null;
    const matrix = result.facialTransformationMatrixes?.[0];

    let face: FrameObservation['face'] = null;
    if (landmarks && matrix) {
      let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
      for (const p of landmarks) {
        if (p.x < x0) x0 = p.x;
        if (p.x > x1) x1 = p.x;
        if (p.y < y0) y0 = p.y;
        if (p.y > y1) y1 = p.y;
      }
      face = { pose: headPoseFromMatrix(matrix.data), box: { x0, y0, x1, y1 }, sharpness: this.sharpness(x0, y0, x1, y1, width, height) };
    }

    const facing = face ? this.rules(face ? landmarks : null, result.faceBlendshapes?.[0]?.categories ?? null, timestamp) : this.held(timestamp);
    const motion = this.motion();
    let hint: string | null = null;
    for (const gate of this.gates) {
      if (gate.isDone) continue;
      const slot = gate.stage as GuidedSlot;
      const blocker = FACING_SLOTS.has(slot) ? facing.facingBlocker : facing.anyBlocker;
      const state = gate.update({ time: videoMs, frameWidth: width, frameHeight: height, motion, face, blocker });
      // Düz bakış aranırken neden henüz alınmadığı gösterilir (kamera sayfasındaki ipucu).
      if (slot === 'front' && state.issue) hint = issueHint('front', state.issue);
      if (!state.accepted) continue;
      this.capture(slot);
      if (slot === 'front' && state.neutral) {
        this.neutral = state.neutral;
        // Nötr bakış ölçüldü: kalan açıların hepsi bundan sonra aynı anda aranır.
        this.gates = GUIDED_ORDER.filter((s) => s !== 'front').map((s) => new CaptureGate(s, this.neutral));
        break;
      }
    }
    this.callbacks.onFrame({ landmarks: face ? landmarks : null, blocker: facing.facingBlocker ?? facing.anyBlocker, videoWidth: width, videoHeight: height, hint });
  }

  /** Gözlük her açıda; alın ve ifade yalnızca yüz kameraya dönük açılarda engeldir. */
  private rules(
    landmarks: ReadonlyArray<{ x: number; y: number }> | null,
    blendshapes: ReadonlyArray<{ categoryName: string; score: number }> | null,
    timestamp: number,
  ): { facingBlocker: Blocker | null; anyBlocker: Blocker | null } {
    const expression = measureExpression(blendshapes) !== null;
    let mask: Uint8Array | null = null;
    let mw = this.analysis.width;
    let mh = this.analysis.height;
    this.model.segmenter?.segmentForVideo(this.analysis, timestamp, (result) => {
      const category = result.categoryMask;
      if (!category) return;
      mw = category.width;
      mh = category.height;
      mask = category.getAsUint8Array().slice();
    });
    const found = mask as Uint8Array | null;
    const m = found && landmarks ? measureOcclusion(found, mw, mh, landmarks) : null;
    const active = this.tracker.update(timestamp, {
      expression,
      glasses: m ? m.glasses >= CAPTURE_CONFIG.glassesMinScore : null,
      forehead: m ? m.forehead >= CAPTURE_CONFIG.foreheadMaxCover : null,
    });
    return this.blockers(active);
  }

  /** Yüz görünmüyorken son durum korunur (profilin sonu). */
  private held(timestamp: number): { facingBlocker: Blocker | null; anyBlocker: Blocker | null } {
    return this.blockers(this.tracker.update(timestamp, {}));
  }

  private blockers(active: Record<Blocker, boolean>): { facingBlocker: Blocker | null; anyBlocker: Blocker | null } {
    const anyBlocker: Blocker | null = active.glasses ? 'glasses' : null;
    const facingBlocker: Blocker | null = active.glasses ? 'glasses' : active.forehead ? 'forehead' : active.expression ? 'expression' : null;
    return { facingBlocker, anyBlocker };
  }

  private capture(slot: GuidedSlot): void {
    this.captured.add(slot);
    // Kare ayrı bir tuvale kopyalanır; sonraki analiz ana tuvali değiştirse de kayıt bozulmaz.
    const copy = document.createElement('canvas');
    copy.width = this.full.width;
    copy.height = this.full.height;
    copy.getContext('2d', { alpha: false })!.drawImage(this.full, 0, 0);
    copy.toBlob(
      (blob) => {
        if (!blob) return;
        const file = new File([blob], `${slot}-video.jpg`, { type: blob.type || CAPTURE_CONFIG.imageType, lastModified: Date.now() });
        this.callbacks.onCaptured(slot, file);
        copy.width = copy.height = 0;
      },
      CAPTURE_CONFIG.imageType,
      CAPTURE_CONFIG.imageQuality,
    );
  }

  private motion(): number | null {
    const { width, height } = MOTION_SIZE;
    this.motionCtx.drawImage(this.full, 0, 0, width, height);
    const data = this.motionCtx.getImageData(0, 0, width, height).data;
    const gray = new Float32Array(width * height);
    for (let i = 0, p = 0; i < gray.length; i++, p += 4) gray[i] = 0.299 * data[p]! + 0.587 * data[p + 1]! + 0.114 * data[p + 2]!;
    const previous = this.previousGray;
    this.previousGray = gray;
    if (!previous) return null;
    let sum = 0;
    for (let i = 0; i < gray.length; i++) sum += Math.abs(gray[i]! - previous[i]!);
    return sum / gray.length;
  }

  private sharpness(x0: number, y0: number, x1: number, y1: number, width: number, height: number): number {
    const sx = Math.max(0, Math.floor(x0 * width));
    const sy = Math.max(0, Math.floor(y0 * height));
    const sw = Math.min(width - sx, Math.ceil((x1 - x0) * width));
    const sh = Math.min(height - sy, Math.ceil((y1 - y0) * height));
    if (sw < 8 || sh < 8) return 0;
    const w = SHARPNESS_WIDTH;
    const h = Math.max(8, Math.round((sh / sw) * w));
    if (this.sharp.width !== w || this.sharp.height !== h) {
      this.sharp.width = w;
      this.sharp.height = h;
    }
    this.sharpCtx.drawImage(this.full, sx, sy, sw, sh, 0, 0, w, h);
    return laplacianVariance(this.sharpCtx.getImageData(0, 0, w, h).data, w, h);
  }
}

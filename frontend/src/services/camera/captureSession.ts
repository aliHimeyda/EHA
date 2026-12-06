import { CAPTURE_CONFIG, type GuidedSlot } from './captureConfig';
import { CaptureGate, type CaptureStage, type FrameObservation, type GateState, type Neutral } from './captureGate';
import { measureExpression, type BlendshapeCategory, type ExpressionKind } from './expression';
import type { LoadedFaceLandmarker } from './faceLandmarker';
import { fitLongEdge, laplacianVariance } from './frameGeometry';
import { headPoseFromMatrix } from './headPose';
import { OcclusionTracker, glassesPaint, measureOcclusion, paintMask, SEG, type Blocker, type PaintMask } from './occlusion';

/** Alın kuralı yüz kameraya dönükken ölçülür; profil ve alt açıda alın şeridi güvenilir değildir. */
const FOREHEAD_STAGES: ReadonlySet<CaptureStage> = new Set(['front', 'calibrate', 'right_45', 'left_45']);
/** İfade katsayıları da yalnızca yüz kameraya dönükken güvenilir (bkz. `EXPRESSION_SLOTS`). */
const EXPRESSION_STAGES: ReadonlySet<CaptureStage> = new Set(['front', 'calibrate', 'right_45', 'left_45']);

/** Kural ihlalinin karedeki görünümü: kırmızı ağın çizileceği pikseller (analiz karesi ölçeğinde). */
export interface OcclusionView {
  blocker: Blocker | null;
  /** Alını kapatan: saç mı, nesne (şapka, bant) mı? */
  cover: 'hair' | 'object' | null;
  /** Nötr olmayan ifade (uyarı açıkken); bölge yüz noktalarından çizilir. */
  expression: ExpressionKind | null;
  glasses: PaintMask | null;
  forehead: PaintMask | null;
  maskWidth: number;
  maskHeight: number;
}

/** Netlik için yüz bölgesi bu genişliğe ölçeklenir; böylece uzaklık ölçüyü değiştirmez. */
const SHARPNESS_WIDTH = 160;
/** Kare hareketi (profil beklemesi) bu boyuttaki gri küçük resimlerle ölçülür. */
const MOTION_SIZE = { width: 64, height: 48 };

export interface FrameView {
  stage: CaptureStage;
  state: GateState;
  /**
   * Analiz edilen karedeki yüz noktaları (normalize, aynalanmamış). `z` göreli derinliktir:
   * küçük değer kameraya daha yakındır (burun ucu). Yüz yoksa null.
   */
  landmarks: ReadonlyArray<{ x: number; y: number; z: number }> | null;
  videoWidth: number;
  videoHeight: number;
  /** Gözlük / alın / ifade kuralı. Bölütleyici yüklenemediyse yalnızca ifade denetlenir. */
  occlusion: OcclusionView | null;
}

export interface CaptureSessionCallbacks {
  onFrame(view: FrameView): void;
  /**
   * Aşama kabul edildi. Çekimlerde `file`, analiz edilen karenin kendisidir (özgün çözünürlük,
   * çizim yok). `calibrate` aşamasında dosya üretilmez.
   */
  onAccepted(stage: CaptureStage, file: File | null, neutral: Neutral): void;
  onError(error: unknown): void;
}

/**
 * Canlı videodan kare analizi. Her analizde video karesi önce özgün boyutlu tuvale çizilir, poz bu
 * tuvalin küçültülmüş kopyasında ölçülür. Kare kabul edilirse kaydedilen görüntü aynı özgün tuvaldir:
 * ölçülen poz ile kaydedilen kare aynı andır. Saniyede ~12 analiz yapılır; kuyruk tutulmaz.
 */
export class FaceCaptureSession {
  private readonly full = document.createElement('canvas');
  private readonly analysis = document.createElement('canvas');
  private readonly sharp = document.createElement('canvas');
  private readonly fullCtx = this.full.getContext('2d', { alpha: false })!;
  private readonly analysisCtx = this.analysis.getContext('2d', { alpha: false })!;
  private readonly sharpCtx = this.sharp.getContext('2d', { alpha: false, willReadFrequently: true })!;
  private readonly motionCanvas = Object.assign(document.createElement('canvas'), MOTION_SIZE);
  private readonly motionCtx = this.motionCanvas.getContext('2d', { alpha: false, willReadFrequently: true })!;
  private previousGray: Float32Array | null = null;
  private gate: CaptureGate | null = null;
  private stopped = false;
  /** Kabul edilen kare kaydedilirken analiz durur. */
  private busy = false;
  private frameHandle = 0;
  private usingVideoCallback = false;
  /** requestVideoFrameCallback kare bildirmeyi bırakırsa requestAnimationFrame'e geçilir. */
  private preferAnimationFrame = false;
  private lastTick = performance.now();
  private readonly watchdog: number;
  private lastAnalysis = -Infinity;
  private lastMediaTime = -1;
  private lastTimestamp = 0;
  private readonly tracker = new OcclusionTracker(CAPTURE_CONFIG.blockerOnMs, CAPTURE_CONFIG.blockerOffMs);
  private lastCover: 'hair' | 'object' | null = null;
  private lastExpression: ExpressionKind | null = null;

  constructor(
    private readonly video: HTMLVideoElement,
    private readonly model: LoadedFaceLandmarker,
    private readonly callbacks: CaptureSessionCallbacks,
  ) {
    this.schedule();
    // Bekçi: video kendiliğinden durduysa (ör. iOS'ta sekme arka plandan dönünce) yeniden oynatır;
    // kare bildirimi kesildiyse döngüyü requestAnimationFrame ile sürdürür.
    this.watchdog = window.setInterval(() => {
      if (this.stopped) return;
      if (this.video.paused) void this.video.play().catch(() => undefined);
      if (performance.now() - this.lastTick > 1500 && !this.preferAnimationFrame) {
        if (this.usingVideoCallback) this.video.cancelVideoFrameCallback(this.frameHandle);
        this.preferAnimationFrame = true;
        this.usingVideoCallback = false;
        this.schedule();
      }
    }, 1000);
  }

  /** Yeni aşamaya geç (null: analiz dursun, kamera açık kalsın). */
  setStage(stage: CaptureStage | null, neutral: Neutral | null): void {
    this.gate = stage ? new CaptureGate(stage, neutral) : null;
    this.busy = false;
  }

  get stage(): CaptureStage | null {
    return this.gate?.stage ?? null;
  }

  stop(): void {
    if (this.stopped) return;
    this.stopped = true;
    this.gate = null;
    window.clearInterval(this.watchdog);
    if (this.usingVideoCallback) this.video.cancelVideoFrameCallback(this.frameHandle);
    else cancelAnimationFrame(this.frameHandle);
    this.full.width = this.full.height = 0; // büyük tuval belleği hemen bırakılsın
  }

  private schedule(): void {
    if (this.stopped) return;
    if (!this.preferAnimationFrame && typeof this.video.requestVideoFrameCallback === 'function') {
      this.usingVideoCallback = true;
      this.frameHandle = this.video.requestVideoFrameCallback((now, meta) => this.tick(now, meta.mediaTime));
    } else {
      this.frameHandle = requestAnimationFrame((now) => this.tick(now, this.video.currentTime));
    }
  }

  private tick(now: number, mediaTime: number): void {
    if (this.stopped) return;
    this.lastTick = performance.now();
    const due = now - this.lastAnalysis >= 1000 / CAPTURE_CONFIG.analysisFps;
    // Aynı kare iki kez analiz edilmez; zamanı gelmemişse kare atlanır (kuyruk yok).
    if (due && mediaTime !== this.lastMediaTime && this.gate && !this.busy && this.video.videoWidth > 0) {
      this.lastAnalysis = now;
      this.lastMediaTime = mediaTime;
      try {
        this.analyze();
      } catch (error) {
        this.stop();
        this.callbacks.onError(error);
        return;
      }
    }
    this.schedule();
  }

  private analyze(): void {
    const gate = this.gate!;
    const video = this.video;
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

    // VIDEO kipinde zaman damgası kesin artan olmalı.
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

    const blendshapes = face ? (result.faceBlendshapes?.[0]?.categories ?? null) : null;
    const occlusion = this.occlusion(gate.stage, face ? landmarks : null, blendshapes, timestamp);
    const state = gate.update({ time: timestamp, frameWidth: width, frameHeight: height, motion: this.motion(), face, blocker: occlusion?.blocker ?? null });
    this.callbacks.onFrame({ stage: gate.stage, state, landmarks: face ? landmarks : null, videoWidth: width, videoHeight: height, occlusion });
    if (state.accepted && state.neutral) this.accept(gate.stage, state.neutral);
  }

  /**
   * Gözlük, alın ve nötr ifade kuralı. Bölütleme ve ifade yalnızca yüz görünürken ölçülür; yüz
   * yokken (ör. profilin sonunda) son durum korunur. Uyarı açıksa kapatan nesnenin pikselleri de döner.
   * Bölütleyici yüklenemediyse gözlük ve alın denetlenemez, ifade yine denetlenir.
   */
  private occlusion(
    stage: CaptureStage,
    landmarks: ReadonlyArray<{ x: number; y: number }> | null,
    blendshapes: ReadonlyArray<BlendshapeCategory> | null,
    timestamp: number,
  ): OcclusionView {
    const segmenter = this.model.segmenter;
    let maskWidth = this.analysis.width;
    let maskHeight = this.analysis.height;
    if (!landmarks) {
      const held = this.tracker.update(timestamp, {});
      return this.view(held, null, null, this.lastCover, maskWidth, maskHeight);
    }

    const checksExpression = EXPRESSION_STAGES.has(stage);
    const expression = checksExpression ? measureExpression(blendshapes) : null;
    if (expression) this.lastExpression = expression;

    let mask: Uint8Array | null = null;
    segmenter?.segmentForVideo(this.analysis, timestamp, (result) => {
      const category = result.categoryMask;
      if (!category) return;
      maskWidth = category.width;
      maskHeight = category.height;
      mask = category.getAsUint8Array().slice(); // geri çağrıdan sonra bellek bırakılır
    });
    const found = mask as Uint8Array | null;
    if (!found) {
      const active = this.tracker.update(timestamp, { expression: expression !== null });
      return this.view(active, null, null, this.lastCover, maskWidth, maskHeight);
    }

    const m = measureOcclusion(found, maskWidth, maskHeight, landmarks);
    const checksForehead = FOREHEAD_STAGES.has(stage);
    const active = this.tracker.update(timestamp, {
      glasses: m.glasses >= CAPTURE_CONFIG.glassesMinScore,
      forehead: checksForehead ? m.forehead >= CAPTURE_CONFIG.foreheadMaxCover : false,
      expression: expression !== null,
    });
    if (m.foreheadCover) this.lastCover = m.foreheadCover;
    return this.view(
      active,
      active.glasses ? glassesPaint(m, maskWidth, maskHeight) : null,
      active.forehead ? paintMask(found, maskWidth, maskHeight, m.geometry.foreheadPaint, [SEG.hair, SEG.clothes, SEG.accessory]) : null,
      m.foreheadCover ?? this.lastCover,
      maskWidth,
      maskHeight,
    );
  }

  private view(
    active: Record<Blocker, boolean>,
    glasses: PaintMask | null,
    forehead: PaintMask | null,
    cover: 'hair' | 'object' | null,
    maskWidth: number,
    maskHeight: number,
  ): OcclusionView {
    const blocker: Blocker | null = active.glasses ? 'glasses' : active.forehead ? 'forehead' : active.expression ? 'expression' : null;
    return {
      blocker,
      cover,
      expression: active.expression ? this.lastExpression : null,
      glasses,
      forehead,
      maskWidth,
      maskHeight,
    };
  }

  /** Bir önceki analiz karesine göre ortalama gri farkı (0–255). Yüz görünmezken sabitliği ölçer. */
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

  /** Yüz kutusu (özgün çözünürlükten) sabit genişliğe ölçeklenip Laplace varyansı ölçülür. */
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

  private accept(stage: CaptureStage, neutral: Neutral): void {
    this.busy = true;
    if (stage === 'calibrate') {
      this.callbacks.onAccepted(stage, null, neutral);
      return;
    }
    const slot: GuidedSlot = stage;
    // toBlob tuvalin o anki görüntüsünü alır; analiz zaten durduğu için tuval de değişmez.
    this.full.toBlob(
      (blob) => {
        if (this.stopped) return; // panel kapandıysa eski oturum hiçbir alanı değiştirmez
        if (!blob) {
          this.callbacks.onError(new Error('Kare kaydedilemedi.'));
          return;
        }
        const file = new File([blob], `${slot}-kamera.jpg`, { type: blob.type || CAPTURE_CONFIG.imageType, lastModified: Date.now() });
        this.callbacks.onAccepted(stage, file, neutral);
      },
      CAPTURE_CONFIG.imageType,
      CAPTURE_CONFIG.imageQuality,
    );
  }
}

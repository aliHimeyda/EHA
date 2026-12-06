import { CAPTURE_CONFIG, type CaptureConfig, type GuidedSlot } from './captureConfig';
import type { HeadPose } from './headPose';
import type { Blocker } from './occlusion';

/** Bir aşama: açılardan birinin çekimi ya da ön dosyadan geldiyse yalnızca düz bakış ölçümü. */
export type CaptureStage = GuidedSlot | 'calibrate';

/** Nötr bakış: çaprazlar, profiller ve alt açı bu poza göre ölçülür. */
export type Neutral = Pick<HeadPose, 'yaw' | 'pitch'>;

/** Bir analiz karesinden çıkanlar. Kutu, görüntü boyutuna göre normalize edilmiştir (0–1). */
export interface FrameObservation {
  /** ms (performance.now) */
  time: number;
  frameWidth: number;
  frameHeight: number;
  /** Bir önceki analiz karesine göre ortalama gri farkı (0–255); ilk karede null. */
  motion?: number | null;
  /** Çekimi engelleyen kural ihlali (gözlük, kapalı alın, nötr olmayan ifade); yoksa null. */
  blocker?: Blocker | null;
  face: {
    pose: HeadPose;
    box: { x0: number; y0: number; x1: number; y1: number };
    /** Yüz bölgesinin Laplace varyansı */
    sharpness: number;
  } | null;
}

export type GateIssue =
  | 'no-face'
  | 'too-far'
  | 'too-close'
  | 'off-center'
  | 'tilt'
  | 'moving'
  | 'blurry'
  | 'turn-more'
  | 'turn-less'
  | 'face-camera'
  | 'tilt-more'
  | 'tilt-less'
  | 'glasses'
  | 'forehead'
  | 'expression';

export interface GateState {
  /** Hedefe kalan sorun; yoksa null (bekleme sürüyor ya da tamamlandı). */
  issue: GateIssue | null;
  /** 0–1 bekleme ilerlemesi */
  progress: number;
  /** Yalnızca kabul edilen karede bir kez true olur. */
  accepted: boolean;
  /** Kabul anında, bekleme boyunca ölçülen ortalama bakış (profilde nötr aynen döner). */
  neutral: Neutral | null;
  /** Nötre göre sapma (çapraz, profil, alt) ya da kameraya göre sapma (ön). Yüz yoksa null. */
  yaw: number | null;
  /** Nötre göre eğim (yalnızca alt açıda); diğerlerinde null. */
  pitch: number | null;
  /** Profil: yüz takipten çıktı, sabit kalınca çekilecek. */
  profileHold: boolean;
}

/** Aşamanın kullanıcıya gösterilen ana yönergesi. */
export const STAGE_INSTRUCTION: Record<CaptureStage, string> = {
  front: 'Kameraya düz bakın',
  calibrate: 'Kameraya düz bakın',
  right_45: 'Başınızı kendi sağınıza çevirin',
  left_45: 'Başınızı kendi solunuza çevirin',
  right_90: 'Başınızı tamamen sağınıza çevirin',
  left_90: 'Başınızı tamamen solunuza çevirin',
  base: 'Başınızı iyice geriye yatırın: burun ucu kaş hizasına gelsin',
};

const isProfile = (stage: CaptureStage): stage is 'right_90' | 'left_90' => stage === 'right_90' || stage === 'left_90';
/** Kişinin sağına dönen aşamalar: dönüş pozitif yaw ile ölçülür. */
const turnsRight = (stage: CaptureStage): boolean => stage === 'right_45' || stage === 'right_90';

/** Ana yönergenin altındaki kısa ipucu. */
export function issueHint(stage: CaptureStage, issue: GateIssue): string {
  switch (issue) {
    case 'no-face':
      return isProfile(stage) ? 'Önce kameraya bakın, sonra yavaşça yana dönün' : 'Yüzünüz görünmüyor';
    case 'too-far':
      return 'Biraz yaklaşın';
    case 'too-close':
      return 'Biraz uzaklaşın';
    case 'off-center':
      return 'Yüzünüzü çerçevenin ortasına getirin';
    case 'tilt':
      return stage === 'base' ? 'Başınızı yana yatırmayın' : 'Başınızı dik tutun';
    case 'moving':
      return 'Bir an sabit kalın';
    case 'blurry':
      return 'Görüntü bulanık, bir an sabit kalın';
    case 'turn-more':
      if (isProfile(stage)) return stage === 'left_90' ? 'Daha da sola dönün, tam yana' : 'Daha da sağa dönün, tam yana';
      return stage === 'left_45' ? 'Biraz daha sola dönün' : 'Biraz daha sağa dönün';
    case 'turn-less':
      return 'Biraz geri dönün';
    case 'face-camera':
      return stage === 'base' ? 'Yüzünüzü kameraya doğru tutun' : 'Başınızı kameraya doğru çevirin';
    case 'tilt-more':
      return 'Biraz daha geriye yatırın';
    case 'tilt-less':
      return 'Biraz geri gelin';
    case 'glasses':
      return 'Gözlükle çekim yapılamaz. Gözlüğünüzü çıkarın; çekim kendiliğinden devam eder.';
    case 'forehead':
      return 'Alnınız açık olmalı. Alnınızı kapatan saçı ya da şapkayı kaldırın.';
    case 'expression':
      return 'Yüzünüzü gevşetin; ifadeniz nötr olmalı.';
  }
}

/**
 * Bir aşamanın kabul kapısı. Her analiz karesi `update` ile verilir; tüm koşullar bekleme süresi
 * boyunca kesintisiz sağlanınca tek bir kare kabul edilir. Yüz kaybolursa, poz aralıktan çıkarsa,
 * baş hareket ederse ya da görüntü bulanıklaşırsa bekleme sıfırlanır. Kabulden sonra kapı kilitlenir.
 *
 * Profil: yüz tam yanda takip edilemediği için kişi en az `profileArmYaw` dönüp yüz takipten
 * çıktığında, görüntü sabit kalırsa kare kabul edilir (kurulu bekleme). Kenardan çıkan ya da öne
 * dönen yüz kurulumu bozar; yana kayma profil çekimi başlatmaz.
 */
export class CaptureGate {
  private holdStart: number | null = null;
  private holdSamples: Neutral[] = [];
  private previous: { time: number; pose: HeadPose; cx: number; cy: number; width: number } | null = null;
  private sharpPeak = 0;
  private sharpPeakTime = 0;
  private done = false;
  /** Profil: son kez "yeterince dönmüş ve kenardan uzak" görüldüğü an. */
  private armedAt: number | null = null;
  /** Profil: yüzün kurulu hâldeyken kaybolduğu an. */
  private lostSince: number | null = null;

  constructor(
    readonly stage: CaptureStage,
    private readonly neutral: Neutral | null,
    private readonly config: CaptureConfig = CAPTURE_CONFIG,
  ) {
    if (stage !== 'front' && stage !== 'calibrate' && !neutral) {
      throw new Error('Bu aşama için önce nötr bakış ölçülmeli.');
    }
  }

  get isDone(): boolean {
    return this.done;
  }

  update(frame: FrameObservation): GateState {
    if (this.done) return this.state(null, 1, false, null, null);
    // Kural ihlali her şeyden önce gelir: kaldırılana kadar bekleme başlamaz.
    if (frame.blocker) {
      this.previous = null;
      return this.reset(frame.blocker, null);
    }

    const face = frame.face;
    if (!face) {
      this.previous = null;
      if (isProfile(this.stage)) return this.profileWithoutFace(frame);
      return this.reset('no-face', null);
    }
    this.lostSince = null;

    const { config } = this;
    const pose = face.pose;
    const shortEdge = Math.min(frame.frameWidth, frame.frameHeight);
    const widthPx = (face.box.x1 - face.box.x0) * frame.frameWidth;
    const size = widthPx / shortEdge;
    const cx = ((face.box.x0 + face.box.x1) / 2) * frame.frameWidth;
    const cy = ((face.box.y0 + face.box.y1) / 2) * frame.frameHeight;

    // Hız: bir önceki karedeki yüze göre.
    const prev = this.previous;
    this.previous = { time: frame.time, pose, cx, cy, width: widthPx };
    let moving = false;
    if (prev) {
      const dt = Math.max(1, frame.time - prev.time) / 1000;
      const angular = Math.hypot(pose.yaw - prev.pose.yaw, pose.pitch - prev.pose.pitch, pose.roll - prev.pose.roll) / dt;
      const translation = Math.hypot(cx - prev.cx, cy - prev.cy) / Math.max(1, (widthPx + prev.width) / 2) / dt;
      moving = angular > config.maxAngularSpeed || translation > config.maxTranslationSpeed;
    }

    // Netlik eşiği son karelerin en yüksek değerine göre ayarlanır.
    const decay = Math.pow(0.5, (frame.time - this.sharpPeakTime) / config.sharpnessHalfLifeMs);
    const decayedPeak = this.sharpPeak * (Number.isFinite(decay) ? decay : 0);
    if (face.sharpness >= decayedPeak) {
      this.sharpPeak = face.sharpness;
      this.sharpPeakTime = frame.time;
    }
    const blurry = face.sharpness < Math.max(config.minSharpness, config.relativeSharpness * Math.max(decayedPeak, face.sharpness));

    const isFrontLike = this.stage === 'front' || this.stage === 'calibrate';
    const yaw = isFrontLike ? pose.yaw : pose.yaw - this.neutral!.yaw;
    const pitch = this.stage === 'base' ? pose.pitch - this.neutral!.pitch : null;

    // Profil kurulumu: yeterince dönmüş, kenardan uzak yüz. Öne dönen ya da kenara kayan yüz bozar.
    if (isProfile(this.stage)) {
      const turned = turnsRight(this.stage) ? yaw : -yaw;
      const m = config.profileEdgeMargin;
      const awayFromEdge = face.box.x0 > m && face.box.y0 > m && face.box.x1 < 1 - m && face.box.y1 < 1 - m;
      if (turned >= config.profileArmYaw && awayFromEdge) this.armedAt = frame.time;
      else if (turned < config.profileArmYaw - 10 || !awayFromEdge) this.armedAt = null;
    }

    // Öncelik: kullanıcının önce düzeltmesi gereken sorun önce söylenir.
    let issue: GateIssue | null = null;
    const margin = config.edgeMargin;
    if (size < config.minFaceSize) issue = 'too-far';
    else if (size > config.maxFaceSize) issue = 'too-close';
    else if (face.box.x0 < margin || face.box.y0 < margin || face.box.x1 > 1 - margin || face.box.y1 > 1 - margin) issue = 'off-center';
    else issue = this.poseIssue(yaw, pose);
    if (!issue && moving) issue = 'moving';
    if (!issue && blurry) issue = 'blurry';

    if (issue) return this.reset(issue, yaw, pitch);
    return this.hold(frame.time, config.holdMs, { yaw: pose.yaw, pitch: pose.pitch }, yaw, pitch, false);
  }

  /** Profil aşamasında yüz görünmüyor: kurulu ise sabit görüntüyü bekle. */
  private profileWithoutFace(frame: FrameObservation): GateState {
    const { config } = this;
    if (this.armedAt === null) return this.reset('no-face', null);
    if (this.lostSince === null) {
      // Yüz, son "dönmüş" görüntüden hemen sonra kaybolmalı: dönüşün devamı.
      if (frame.time - this.armedAt > config.profileArmWindowMs) {
        this.armedAt = null;
        return this.reset('no-face', null);
      }
      this.lostSince = frame.time;
    }
    if (frame.time - this.lostSince > config.profileLostTimeoutMs) {
      this.armedAt = null;
      this.lostSince = null;
      return this.reset('no-face', null);
    }
    if (frame.motion == null || frame.motion > config.maxStillMotion) return this.reset('moving', null, null, true);
    return this.hold(frame.time, config.profileHoldMs, null, null, null, true);
  }

  private poseIssue(yaw: number, pose: HeadPose): GateIssue | null {
    const { config } = this;
    if (Math.abs(pose.roll) > config.maxRoll) return 'tilt';

    if (this.stage === 'front' || this.stage === 'calibrate') {
      if (Math.abs(pose.pitch) > config.maxPitchFront) return 'tilt';
      return Math.abs(yaw) > config.frontMaxYaw ? 'face-camera' : null;
    }

    const neutral = this.neutral!;
    if (this.stage === 'base') {
      const lift = pose.pitch - neutral.pitch;
      if (Math.abs(yaw) > config.baseMaxYaw) return 'face-camera';
      if (lift < config.baseMinPitch) return 'tilt-more';
      if (lift > config.baseMaxPitch) return 'tilt-less';
      return null;
    }

    if (Math.abs(pose.pitch - neutral.pitch) > config.maxPitchFromNeutral) return 'tilt';
    // Sola dönüşte sapma negatiftir; işaret çevrilerek iki taraf aynı kuralla ölçülür.
    const turned = turnsRight(this.stage) ? yaw : -yaw;
    if (isProfile(this.stage)) return turned < config.profileTrackedYaw ? 'turn-more' : null;
    if (turned < config.diagonalMinYaw) return 'turn-more';
    if (turned > config.diagonalMaxYaw) return 'turn-less';
    return null;
  }

  private hold(time: number, holdMs: number, sample: Neutral | null, yaw: number | null, pitch: number | null, profileHold: boolean): GateState {
    this.holdStart ??= time;
    if (sample) this.holdSamples.push(sample);
    const progress = Math.min(1, (time - this.holdStart) / holdMs);
    if (progress < 1) return this.state(null, progress, false, null, yaw, pitch, profileHold);

    this.done = true;
    const n = this.holdSamples.length;
    // Profilde yüz ölçülemediği için nötr bakış değişmeden döner.
    const neutral = n
      ? { yaw: this.holdSamples.reduce((sum, s) => sum + s.yaw, 0) / n, pitch: this.holdSamples.reduce((sum, s) => sum + s.pitch, 0) / n }
      : this.neutral;
    return this.state(null, 1, true, neutral, yaw, pitch, profileHold);
  }

  private reset(issue: GateIssue, yaw: number | null, pitch: number | null = null, profileHold = false): GateState {
    this.holdStart = null;
    this.holdSamples = [];
    return this.state(issue, 0, false, null, yaw, pitch, profileHold);
  }

  private state(issue: GateIssue | null, progress: number, accepted: boolean, neutral: Neutral | null, yaw: number | null, pitch: number | null = null, profileHold = false): GateState {
    return { issue, progress, accepted, neutral, yaw, pitch, profileHold };
  }
}

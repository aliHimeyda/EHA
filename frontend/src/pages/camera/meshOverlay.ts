import type { FrameView, OcclusionView } from '@/services/camera/captureSession';
import type { LoadedFaceLandmarker } from '@/services/camera/faceLandmarker';
import { coverTransform, depthBand, faceRelief, type CoverTransform } from '@/services/camera/frameGeometry';
import { expressionPolygons } from '@/services/camera/expression';
import type { PaintMask } from '@/services/camera/occlusion';

/** Tüm ağ çizgilerinin kalınlığı (CSS px). */
const LINE_WIDTH = 0.9;
/** Ağ yüzü sarar: burun ucundan dışa doğru yayılan dalga. */
const REVEAL_MS = 1700;
/** Dalganın önündeki yumuşak geçiş (yüz ölçeğinde). */
const REVEAL_SOFT = 0.14;
/** Yüz bu süreden uzun görünmezse, yeniden bulunduğunda ağ baştan sarar. */
const LOST_RESET_MS = 600;
/** Ağ tamamlandıktan sonra yüzün üstünden yukarıdan aşağı geçen tarama ışığı. */
const SWEEP_MS = 3600;
const SWEEP_WIDTH = 0.07;
/** Kural ihlalinde kırmızı ağın yanıp sönme periyodu. */
const BLINK_MS = 700;
/** Kırmızı ağın göz aralığı (CSS px). */
const NET_SPACING = 7;

const ACCENT = '124 202 216';
const ACCENT_BRIGHT = '190 238 246';
const WARN = '255 92 82';

/** Uyarı ağının kutusu ve ağı kırpan şekil (`destination-in` ile çizilir). */
interface WarningShape {
  rect: { x: number; y: number; w: number; h: number };
  clip: (ctx: CanvasRenderingContext2D) => void;
}

/** Derinlik bantları: geride kalan (koyu, soluk) → öne çıkan (açık, parlak). */
const BANDS = Array.from({ length: 8 }, (_, i) => {
  const k = i / 7;
  const c = Math.pow(k, 1.6);
  const mix = (a: number, b: number) => Math.round(a + (b - a) * c);
  return { rgb: `${mix(28, 210)} ${mix(86, 244)} ${mix(102, 250)}`, alpha: 0.08 + 0.84 * Math.pow(k, 2.2) };
});
/** Açılış sırasında kenarın görünürlüğü dört basamakta toplanır (az çizim çağrısı). */
const LEVELS = [0.25, 0.5, 0.75, 1];

const enum Kind {
  Mesh = 0,
  Feature = 1,
  Oval = 2,
}

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
const easeOut = (t: number) => 1 - Math.pow(1 - t, 3);

/**
 * Video üstündeki yüz ağı. Analiz ~12 kez/sn gelir; çizim kendi döngüsünde (ekran hızında) yapılır,
 * böylece açılış dalgası, tarama ışığı ve uyarının yanıp sönmesi akıcı kalır.
 *
 *  - Yüz bulununca ağ "pat" diye çıkmaz: burun ucundan dışa doğru yayılarak yüzü sarar.
 *  - Sarma bitince yukarıdan aşağı ince bir tarama ışığı aralıklarla geçer (sistem izliyor).
 *  - Gözlük ya da kapalı alında yüz ağı söner; kapatan nesnenin üstünde kırmızı ağ yanıp söner.
 */
export class MeshOverlay {
  private readonly ctx: CanvasRenderingContext2D;
  private readonly edgeA: Uint16Array;
  private readonly edgeB: Uint16Array;
  private readonly edgeKind: Uint8Array;
  private view: FrameView | null = null;
  private relief: Float32Array | null = null;
  private bandOf: Uint8Array | null = null;
  /** Kenarın burun ucuna uzaklığı (0–1), açılış sırası. */
  private revealKey: Float32Array | null = null;
  private revealStart: number | null = null;
  private sweepStart = 0;
  private lostSince: number | null = null;
  private frame = 0;
  private running = false;
  private readonly maskCanvas = document.createElement('canvas');
  private readonly netCanvas = document.createElement('canvas');
  private readonly netCtx = this.netCanvas.getContext('2d')!;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    model: LoadedFaceLandmarker,
    private readonly reducedMotion: boolean,
  ) {
    this.ctx = canvas.getContext('2d')!;
    const lists: [ReadonlyArray<{ start: number; end: number }>, Kind][] = [
      [model.meshConnections, Kind.Mesh],
      [model.featureConnections, Kind.Feature],
      [model.ovalConnections, Kind.Oval],
    ];
    const total = lists.reduce((n, [list]) => n + list.length, 0);
    this.edgeA = new Uint16Array(total);
    this.edgeB = new Uint16Array(total);
    this.edgeKind = new Uint8Array(total);
    let i = 0;
    for (const [list, kind] of lists) {
      for (const { start, end } of list) {
        this.edgeA[i] = start;
        this.edgeB[i] = end;
        this.edgeKind[i] = kind;
        i++;
      }
    }
  }

  /** Yeni analiz sonucu. */
  setView(view: FrameView | null): void {
    const now = performance.now();
    this.view = view;
    const points = view?.landmarks;
    if (!view || !points) {
      this.relief = null;
      this.lostSince ??= now;
      if (now - this.lostSince > LOST_RESET_MS) this.revealStart = null;
      return;
    }
    this.lostSince = null;
    const relief = faceRelief(points, view.videoWidth, view.videoHeight);
    let high = -Infinity;
    let low = Infinity;
    for (const r of relief) {
      if (r > high) high = r;
      if (r < low) low = r;
    }
    const bands = new Uint8Array(points.length);
    for (let i = 0; i < points.length; i++) bands[i] = depthBand(-relief[i]!, -high, -low, BANDS.length);
    this.relief = relief;
    this.bandOf = bands;
    if (this.revealStart === null) this.beginReveal(points, view, now);
  }

  /** Yeni aşamada ağ yeniden sarar. */
  restart(): void {
    this.revealStart = null;
    const points = this.view?.landmarks;
    if (this.view && points) this.beginReveal(points, this.view, performance.now());
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    const loop = (now: number) => {
      if (!this.running) return;
      this.draw(now);
      this.frame = requestAnimationFrame(loop);
    };
    this.frame = requestAnimationFrame(loop);
  }

  stop(): void {
    this.running = false;
    cancelAnimationFrame(this.frame);
    this.clear();
  }

  clear(): void {
    this.ctx.setTransform(1, 0, 0, 1, 0, 0);
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  /** Açılış sırası: kenar ortasının burun ucuna (1) uzaklığı, en uzağa göre normalize. */
  private beginReveal(points: ReadonlyArray<{ x: number; y: number }>, view: FrameView, now: number): void {
    const w = view.videoWidth;
    const h = view.videoHeight;
    const nose = points[1] ?? points[0]!;
    const keys = new Float32Array(this.edgeA.length);
    let max = 0;
    for (let i = 0; i < keys.length; i++) {
      const a = points[this.edgeA[i]!];
      const b = points[this.edgeB[i]!];
      if (!a || !b) continue;
      const d = Math.hypot(((a.x + b.x) / 2 - nose.x) * w, ((a.y + b.y) / 2 - nose.y) * h);
      keys[i] = d;
      if (d > max) max = d;
    }
    for (let i = 0; i < keys.length; i++) keys[i] = max > 0 ? keys[i]! / max : 0;
    this.revealKey = keys;
    this.revealStart = this.reducedMotion ? now - REVEAL_MS : now;
    this.sweepStart = this.revealStart + REVEAL_MS;
  }

  private draw(now: number): void {
    const canvas = this.canvas;
    const ctx = this.ctx;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const pw = Math.round(width * dpr);
    const ph = Math.round(height * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const view = this.view;
    const points = view?.landmarks;
    if (!view || !width || !height) return;
    const t = coverTransform(view.videoWidth, view.videoHeight, width, height);
    const occlusion = view.occlusion;
    const blocked = occlusion?.blocker ?? null;

    if (points && this.relief && this.bandOf) this.drawMesh(now, view, t, blocked !== null);
    if (occlusion && blocked) this.drawWarning(now, occlusion, view, t, width, height, dpr);
  }

  private drawMesh(now: number, view: FrameView, t: CoverTransform, blocked: boolean): void {
    const ctx = this.ctx;
    const points = view.landmarks!;
    const n = points.length;
    const sx = view.videoWidth * t.scale;
    const sy = view.videoHeight * t.scale;
    const xs = new Float32Array(n);
    const ys = new Float32Array(n);
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < n; i++) {
      const p = points[i]!;
      xs[i] = p.x * sx + t.offsetX;
      ys[i] = p.y * sy + t.offsetY;
      if (ys[i]! < minY) minY = ys[i]!;
      if (ys[i]! > maxY) maxY = ys[i]!;
    }

    const started = this.revealStart ?? now;
    const progress = easeOut(clamp01((now - started) / REVEAL_MS)) * (1 + REVEAL_SOFT);
    const revealing = progress < 1 + REVEAL_SOFT - 1e-3;
    const keys = this.revealKey;
    // Tarama ışığı: sarma bittikten sonra, yüzün tepesinden çenesine (ve biraz ötesine).
    const sweepPhase = !revealing && !this.reducedMotion && !blocked ? ((now - this.sweepStart) % SWEEP_MS) / SWEEP_MS : -1;
    const sweepY = sweepPhase >= 0 ? -0.15 + sweepPhase * 1.6 : -10;
    const spanY = Math.max(1, maxY - minY);
    const holding = view.state.issue === null && view.state.progress > 0;
    const dim = blocked ? 0.22 : 1;

    // Kümeler: aynı renk/opaklıktaki kenarlar tek yolda çizilir.
    const paths = new Map<string, { path: Path2D; rgb: string; alpha: number }>();
    const add = (key: string, rgb: string, alpha: number, a: number, b: number) => {
      let entry = paths.get(key);
      if (!entry) paths.set(key, (entry = { path: new Path2D(), rgb, alpha }));
      entry.path.moveTo(xs[a]!, ys[a]!);
      entry.path.lineTo(xs[b]!, ys[b]!);
    };

    const bandOf = this.bandOf!;
    for (let e = 0; e < this.edgeA.length; e++) {
      const a = this.edgeA[e]!;
      const b = this.edgeB[e]!;
      if (a >= n || b >= n) continue;
      let level = 3;
      if (revealing && keys) {
        const ahead = progress - keys[e]!;
        if (ahead <= 0) continue;
        if (ahead < 0.05) {
          // Dalganın ön kenarı: kısa süre parlak.
          add('front', ACCENT_BRIGHT, 0.95 * dim, a, b);
          continue;
        }
        level = Math.min(3, Math.floor(clamp01(ahead / REVEAL_SOFT) * 4));
      }
      const kind = this.edgeKind[e]!;
      if (sweepPhase >= 0) {
        const my = ((ys[a]! + ys[b]!) / 2 - minY) / spanY;
        if (Math.abs(my - sweepY) < SWEEP_WIDTH) {
          add('sweep', ACCENT_BRIGHT, 0.9, a, b);
          continue;
        }
      }
      const levelAlpha = LEVELS[level]!;
      if (kind === Kind.Mesh) {
        const band = Math.max(bandOf[a]!, bandOf[b]!);
        const spec = BANDS[band]!;
        add(`m${band}:${level}`, spec.rgb, spec.alpha * levelAlpha * dim * (holding ? 1 : 0.85), a, b);
      } else {
        add(`f${kind}:${level}`, holding ? ACCENT_BRIGHT : ACCENT, levelAlpha * dim * (holding ? 1 : 0.85), a, b);
      }
    }

    ctx.lineWidth = LINE_WIDTH;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (const { path, rgb, alpha } of paths.values()) {
      ctx.strokeStyle = `rgb(${rgb})`;
      ctx.globalAlpha = Math.min(1, alpha);
      ctx.stroke(path);
    }
    ctx.globalAlpha = 1;
  }

  /**
   * Kural ihlalinin üstünde kırmızı, yanıp sönen ağ ve hafif kırmızı dolgu. Gözlük ve alında ağ
   * kapatan nesnenin piksellerine, ifadede değişen yüz bölgesine (ağız, kaşlar…) kırpılır.
   */
  private drawWarning(now: number, occlusion: OcclusionView, view: FrameView, t: CoverTransform, width: number, height: number, dpr: number): void {
    const shape = occlusion.blocker === 'expression' ? this.expressionShape(occlusion, view, t) : this.maskShape(occlusion, view, t);
    if (!shape) return;
    const blink = this.reducedMotion ? 0.9 : 0.35 + 0.65 * (0.5 + 0.5 * Math.cos((2 * Math.PI * now) / BLINK_MS));
    const rect = shape.rect;

    const nc = this.netCanvas;
    const nctx = this.netCtx;
    if (nc.width !== this.canvas.width || nc.height !== this.canvas.height) {
      nc.width = this.canvas.width;
      nc.height = this.canvas.height;
    }
    // 1) Ağ: üç yönlü üçgen ızgara, nesnenin şekline kırpılmış.
    nctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    nctx.globalCompositeOperation = 'source-over';
    nctx.clearRect(0, 0, width, height);
    nctx.fillStyle = `rgb(${WARN} / 0.22)`;
    nctx.fillRect(rect.x, rect.y, rect.w, rect.h);
    nctx.beginPath();
    for (const angle of [0, Math.PI / 3, (2 * Math.PI) / 3]) {
      const dx = Math.cos(angle);
      const dy = Math.sin(angle);
      // Dikey normal üzerindeki izdüşüm aralığı.
      const corners = [
        [rect.x, rect.y],
        [rect.x + rect.w, rect.y],
        [rect.x, rect.y + rect.h],
        [rect.x + rect.w, rect.y + rect.h],
      ].map(([x, y]) => -dy * x! + dx * y!);
      const lo = Math.floor(Math.min(...corners) / NET_SPACING) * NET_SPACING;
      const hi = Math.max(...corners);
      const reach = rect.w + rect.h;
      const cx = rect.x + rect.w / 2;
      const cy = rect.y + rect.h / 2;
      const c0 = -dy * cx + dx * cy;
      for (let o = lo; o <= hi; o += NET_SPACING) {
        const off = o - c0;
        const px = cx - dy * off;
        const py = cy + dx * off;
        nctx.moveTo(px - dx * reach, py - dy * reach);
        nctx.lineTo(px + dx * reach, py + dy * reach);
      }
    }
    // Koyu alt çizgi: ağ kırmızı nesnede (şapka) ve açık saçta da seçilsin.
    nctx.strokeStyle = 'rgb(8 11 13 / 0.55)';
    nctx.lineWidth = LINE_WIDTH * 2.6;
    nctx.stroke();
    nctx.strokeStyle = `rgb(${WARN})`;
    nctx.lineWidth = LINE_WIDTH * 1.2;
    nctx.stroke();
    nctx.globalCompositeOperation = 'destination-in';
    shape.clip(nctx);
    nctx.globalCompositeOperation = 'source-over';

    const ctx = this.ctx;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = blink;
    ctx.drawImage(nc, 0, 0);
    ctx.restore();
  }

  /** Gözlük / alın: bölütleme maskesinin pikselleri. */
  private maskShape(occlusion: OcclusionView, view: FrameView, t: CoverTransform): WarningShape | null {
    const paint = occlusion.blocker === 'glasses' ? occlusion.glasses : occlusion.forehead;
    if (!paint) return null;
    const rect = this.maskRect(paint, occlusion, view, t);
    const mc = this.maskCanvas;
    if (mc.width !== paint.width || mc.height !== paint.height) {
      mc.width = paint.width;
      mc.height = paint.height;
    }
    mc.getContext('2d')!.putImageData(new ImageData(new Uint8ClampedArray(paint.rgba), paint.width, paint.height), 0, 0);
    return {
      rect,
      clip: (c) => {
        c.imageSmoothingEnabled = true;
        c.drawImage(mc, rect.x, rect.y, rect.w, rect.h);
      },
    };
  }

  /** İfade: değişen yüz bölgesinin çokgenleri (yüz noktalarından, ekran koordinatında). */
  private expressionShape(occlusion: OcclusionView, view: FrameView, t: CoverTransform): WarningShape | null {
    const points = view.landmarks;
    if (!occlusion.expression || !points) return null;
    const sx = view.videoWidth * t.scale;
    const sy = view.videoHeight * t.scale;
    const polygons = expressionPolygons(occlusion.expression, (i) => {
      const p = points[i];
      return p ? { x: p.x * sx + t.offsetX, y: p.y * sy + t.offsetY } : null;
    });
    if (polygons.length === 0) return null;
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    const path = new Path2D();
    for (const poly of polygons) {
      poly.forEach((p, i) => {
        if (i === 0) path.moveTo(p.x, p.y);
        else path.lineTo(p.x, p.y);
        x0 = Math.min(x0, p.x);
        y0 = Math.min(y0, p.y);
        x1 = Math.max(x1, p.x);
        y1 = Math.max(y1, p.y);
      });
      path.closePath();
    }
    return {
      rect: { x: x0, y: y0, w: x1 - x0, h: y1 - y0 },
      clip: (c) => {
        c.fillStyle = '#000';
        c.fill(path);
      },
    };
  }

  /** Maske kutusunun ekrandaki yeri (maske, analiz karesiyle aynı en-boy oranındadır). */
  private maskRect(paint: PaintMask, occlusion: OcclusionView, view: FrameView, t: CoverTransform): { x: number; y: number; w: number; h: number } {
    const kx = (view.videoWidth * t.scale) / occlusion.maskWidth;
    const ky = (view.videoHeight * t.scale) / occlusion.maskHeight;
    return { x: paint.x * kx + t.offsetX, y: paint.y * ky + t.offsetY, w: paint.width * kx, h: paint.height * ky };
  }
}

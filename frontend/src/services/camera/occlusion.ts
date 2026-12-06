/**
 * Gözlük ve alın kapanması: MediaPipe "selfie multiclass" bölütleme maskesi ile yüz noktalarından.
 *
 * Maske sınıfları: 0 arka plan, 1 saç, 2 vücut derisi, 3 yüz derisi, 4 giysi, 5 diğer (aksesuar:
 * gözlük, şapka vb.). Bölgeler yüz noktalarından kurulur, böylece baş dönse de yüzle birlikte döner.
 * Bu dosyadaki fonksiyonlar saf hesaptır (DOM yok); birim testleriyle sınanır.
 */

export const SEG = { background: 0, hair: 1, bodySkin: 2, faceSkin: 3, clothes: 4, accessory: 5 } as const;

type Point = { x: number; y: number };
type Landmarks = ReadonlyArray<{ x: number; y: number }>;

/**
 * Alın: üst yüz çizgisi (saç çizgisine yakın) ile kaşlar arasındaki şerit. Her çift
 * [üst nokta, kaş noktası]; ortadaki kaş noktası iki iç kaş ucunun ortasıdır.
 */
const FOREHEAD_PAIRS: ReadonlyArray<readonly [number, number | readonly [number, number]]> = [
  [54, 70],
  [103, 63],
  [67, 105],
  [109, 66],
  [10, [107, 336]],
  [338, 296],
  [297, 334],
  [332, 293],
  [284, 300],
];
/** Gözlerin dış köşeleri ve burun kökü. */
const EYE_OUTER_RIGHT = 33;
const EYE_OUTER_LEFT = 263;
const NOSE_BRIDGE = 168;
/** Gözlerin iç köşeleri (cam elipslerinin merkezi için). */
const EYE_INNER_RIGHT = 133;
const EYE_INNER_LEFT = 362;

export interface OcclusionGeometry {
  /** Ölçülen alın şeridi (maske pikseli). */
  forehead: Point[];
  /** Kırmızı ağın çizileceği genişletilmiş alın + saç bölgesi. */
  foreheadPaint: Point[];
  /** Gözlük kutusu (döndürülmüş dörtgen, maske pikseli). */
  eyes: Point[];
  /**
   * Gözlük biçimi: iki cam elipsi ve köprü. Uyarı ağı buraya da çizilir; çerçevesiz ya da ince
   * çerçeveli gözlükte maske pikselleri seyrek kaldığından ağ yalnız onlara çizilse görünmez.
   */
  lenses: Point[][];
}

export interface OcclusionMeasure {
  /** Gözlük kutusunda, alına bağlı olmayan aksesuar piksellerinin payı (0–1). */
  glasses: number;
  /** Gözlük sayılan maske pikselleri (kırmızı ağ bunların üstüne çizilir). */
  glassesPixels: number[];
  /** Alın şeridinde saç / giysi / aksesuar payı (0–1). */
  forehead: number;
  /** Alını en çok kapatan: saç mı, nesne mi (şapka, bant…)? */
  foreheadCover: 'hair' | 'object' | null;
  geometry: OcclusionGeometry;
}

const lerp = (a: Point, b: Point, t: number): Point => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });

/** Normalize yüz noktasından maske pikseline. */
function px(landmarks: Landmarks, index: number, w: number, h: number): Point {
  const p = landmarks[index]!;
  return { x: p.x * w, y: p.y * h };
}

export function occlusionGeometry(landmarks: Landmarks, w: number, h: number): OcclusionGeometry {
  const tops: Point[] = [];
  const brows: Point[] = [];
  for (const [top, brow] of FOREHEAD_PAIRS) {
    tops.push(px(landmarks, top, w, h));
    brows.push(typeof brow === 'number' ? px(landmarks, brow, w, h) : lerp(px(landmarks, brow[0], w, h), px(landmarks, brow[1], w, h), 0.5));
  }
  // Ölçüm şeridi: kaşların biraz üstünden (kaş kılları saç sayılmasın) saç çizgisinin biraz altına.
  const forehead = [...tops.map((t, i) => lerp(t, brows[i]!, 0.1)), ...brows.map((b, i) => lerp(b, tops[i]!, 0.3)).reverse()];
  // Boyama bölgesi: aynı şerit, yukarı doğru başın üstüne kadar uzatılmış (perçem ve şapka siperi).
  const foreheadPaint = [...tops.map((t, i) => lerp(brows[i]!, t, 3)), ...brows.map((b, i) => lerp(b, tops[i]!, 0.15)).reverse()];

  // Gözlük kutusu: göz çizgisine hizalı; dış köşelerin biraz ötesine ve kaşlardan yanak üstüne.
  const r = px(landmarks, EYE_OUTER_RIGHT, w, h);
  const l = px(landmarks, EYE_OUTER_LEFT, w, h);
  const c = px(landmarks, NOSE_BRIDGE, w, h);
  const dx = l.x - r.x;
  const dy = l.y - r.y;
  const d = Math.hypot(dx, dy) || 1;
  const ux = dx / d;
  const uy = dy / d; // göz çizgisi
  const vx = -uy;
  const vy = ux; // aşağı (görüntüde y aşağı)
  const mid = lerp(r, l, 0.5);
  // Merkez: göz köşelerinin ortası ile burun kökü arasında.
  const cx = mid.x * 0.6 + c.x * 0.4;
  const cy = mid.y * 0.6 + c.y * 0.4;
  const hw = d * 0.66;
  // Üst sınır kaşların altında kalır: şapka siperi gözlük sayılmasın.
  const up = d * 0.15;
  const down = d * 0.3;
  const eyes = [
    { x: cx - ux * hw - vx * up, y: cy - uy * hw - vy * up },
    { x: cx + ux * hw - vx * up, y: cy + uy * hw - vy * up },
    { x: cx + ux * hw + vx * down, y: cy + uy * hw + vy * down },
    { x: cx - ux * hw + vx * down, y: cy - uy * hw + vy * down },
  ];
  // Camlar: her gözün ortasında, göz çizgisine hizalı elips; köprü iki camın iç kenarını birleştirir.
  const lens = (outer: number, inner: number): Point[] => {
    const o = px(landmarks, outer, w, h);
    const i = px(landmarks, inner, w, h);
    const eyeW = Math.hypot(i.x - o.x, i.y - o.y) || d * 0.3;
    const centre = { x: (o.x + i.x) / 2 - vx * eyeW * 0.1, y: (o.y + i.y) / 2 - vy * eyeW * 0.1 };
    const a = eyeW * 0.85;
    const b = eyeW * 0.6;
    return Array.from({ length: 28 }, (_, k) => {
      const th = (k / 28) * Math.PI * 2;
      const ca = Math.cos(th) * a;
      const sb = Math.sin(th) * b;
      return { x: centre.x + ux * ca + vx * sb, y: centre.y + uy * ca + vy * sb };
    });
  };
  const rightLens = lens(EYE_OUTER_RIGHT, EYE_INNER_RIGHT);
  const leftLens = lens(EYE_OUTER_LEFT, EYE_INNER_LEFT);
  const bridgeY = { x: -vx * d * 0.04, y: -vy * d * 0.04 };
  const half = { x: vx * d * 0.025, y: vy * d * 0.025 };
  const ri = px(landmarks, EYE_INNER_RIGHT, w, h);
  const li = px(landmarks, EYE_INNER_LEFT, w, h);
  const bridge = [
    { x: ri.x + bridgeY.x - half.x, y: ri.y + bridgeY.y - half.y },
    { x: li.x + bridgeY.x - half.x, y: li.y + bridgeY.y - half.y },
    { x: li.x + bridgeY.x + half.x, y: li.y + bridgeY.y + half.y },
    { x: ri.x + bridgeY.x + half.x, y: ri.y + bridgeY.y + half.y },
  ];
  return { forehead, foreheadPaint, eyes, lenses: [rightLens, leftLens, bridge] };
}

/** Çokgenin içindeki her maske pikseli için `visit(index)` çağırır (tarama satırı, çift-tek kuralı). */
export function forEachPixelInPolygon(polygon: readonly Point[], w: number, h: number, visit: (index: number) => void): void {
  if (polygon.length < 3) return;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of polygon) {
    minY = Math.min(minY, p.y);
    maxY = Math.max(maxY, p.y);
  }
  const y0 = Math.max(0, Math.ceil(minY - 0.5));
  const y1 = Math.min(h - 1, Math.floor(maxY - 0.5));
  const xs: number[] = [];
  for (let y = y0; y <= y1; y++) {
    const sy = y + 0.5;
    xs.length = 0;
    for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
      const a = polygon[i]!;
      const b = polygon[j]!;
      if (a.y > sy !== b.y > sy) xs.push(a.x + ((sy - a.y) / (b.y - a.y)) * (b.x - a.x));
    }
    xs.sort((p, q) => p - q);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const x0 = Math.max(0, Math.ceil(xs[k]! - 0.5));
      const x1 = Math.min(w - 1, Math.floor(xs[k + 1]! - 0.5));
      for (let x = x0; x <= x1; x++) visit(y * w + x);
    }
  }
}

/** Bölgedeki sınıf sayıları. */
function histogram(mask: ArrayLike<number>, polygon: readonly Point[], w: number, h: number): number[] {
  const counts = [0, 0, 0, 0, 0, 0, 0];
  forEachPixelInPolygon(polygon, w, h, (i) => {
    const c = mask[i]!;
    counts[c < 6 ? c : 6]!++;
  });
  return counts;
}

/**
 * Maske ve yüz noktalarından gözlük ve alın kapanma payları. Maske görüntüyle aynı en-boy
 * oranındadır (w × h); noktalar görüntüye göre normalizedir.
 */
export function measureOcclusion(mask: ArrayLike<number>, w: number, h: number, landmarks: Landmarks): OcclusionMeasure {
  const geometry = occlusionGeometry(landmarks, w, h);
  let eyeTotal = 0;
  const eyeAccessory: number[] = [];
  forEachPixelInPolygon(geometry.eyes, w, h, (i) => {
    eyeTotal++;
    if (mask[i] === SEG.accessory) eyeAccessory.push(i);
  });
  const glassesPixels = withoutHat(mask, w, h, eyeAccessory, geometry.forehead);
  const brow = histogram(mask, geometry.forehead, w, h);
  const browTotal = brow.reduce((a, b) => a + b, 0);
  const hair = brow[SEG.hair]!;
  const object = brow[SEG.clothes]! + brow[SEG.accessory]!;
  const forehead = browTotal ? (hair + object) / browTotal : 0;
  return {
    glasses: eyeTotal ? glassesPixels.length / eyeTotal : 0,
    glassesPixels,
    forehead,
    foreheadCover: hair + object === 0 ? null : hair >= object ? 'hair' : 'object',
    geometry,
  };
}

let flags = new Uint8Array(0);

/**
 * Göz kutusundaki aksesuar piksellerinden, aksesuar sınıfı içinden alın şeridine ulaşan bileşenleri
 * (şapka siperi, bant) atar; kalanlar gözlüktür. Gözlük çerçevesi alın şeridine ulaşmaz.
 */
function withoutHat(mask: ArrayLike<number>, w: number, h: number, seeds: number[], forehead: readonly Point[]): number[] {
  if (!seeds.length) return seeds;
  const size = w * h;
  if (flags.length < size) flags = new Uint8Array(size);
  else flags.fill(0, 0, size);
  const FOREHEAD = 1;
  const SEEN = 2;
  forEachPixelInPolygon(forehead, w, h, (i) => {
    flags[i] = FOREHEAD;
  });
  const inBox = new Set(seeds);
  const kept: number[] = [];
  const queue: number[] = [];
  for (const seed of seeds) {
    if (flags[seed]! & SEEN) continue;
    // Bu tohumun bileşeni: 4-komşulu, aksesuar sınıfı.
    queue.length = 0;
    queue.push(seed);
    flags[seed]! |= SEEN;
    const members: number[] = [];
    let touchesForehead = false;
    for (let q = 0; q < queue.length; q++) {
      const i = queue[q]!;
      members.push(i);
      if (flags[i]! & FOREHEAD) touchesForehead = true;
      const x = i % w;
      const neighbours = [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w];
      for (const n of neighbours) {
        if (n < 0 || n >= size || flags[n]! & SEEN || mask[n] !== SEG.accessory) continue;
        flags[n]! |= SEEN;
        queue.push(n);
      }
    }
    if (!touchesForehead) for (const i of members) if (inBox.has(i)) kept.push(i);
  }
  return kept;
}

/** Piksel dizininden boyama maskesi. */
export function paintFromPixels(pixels: readonly number[], w: number): PaintMask | null {
  if (!pixels.length) return null;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const i of pixels) {
    const x = i % w;
    const y = (i - x) / w;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const width = maxX - minX + 1;
  const height = maxY - minY + 1;
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (const i of pixels) {
    const x = (i % w) - minX;
    const y = Math.floor(i / w) - minY;
    const o = (y * width + x) * 4;
    rgba[o] = rgba[o + 1] = rgba[o + 2] = rgba[o + 3] = 255;
  }
  return { x: minX, y: minY, width, height, rgba };
}

export interface PaintMask {
  /** Maske pikselinde sınır kutusu. */
  x: number;
  y: number;
  width: number;
  height: number;
  /** Kutunun RGBA pikselleri: kapatan nesne beyaz-opak, gerisi saydam. */
  rgba: Uint8ClampedArray;
}

/**
 * Kırmızı ağın çizileceği pikseller: gözlükte kutudaki aksesuar pikselleri, alında uzatılmış
 * bölgedeki saç / giysi / aksesuar pikselleri. Boşsa null.
 */
export function paintMask(mask: ArrayLike<number>, w: number, h: number, polygon: readonly Point[], classes: readonly number[]): PaintMask | null {
  const hits: number[] = [];
  forEachPixelInPolygon(polygon, w, h, (i) => {
    if (classes.includes(mask[i]!)) hits.push(i);
  });
  return paintFromPixels(hits, w);
}

/** Gözlük uyarısının boyanacağı pikseller: algılanan gözlük pikselleri ile cam / köprü biçimi. */
export function glassesPaint(m: OcclusionMeasure, w: number, h: number): PaintMask | null {
  const hits = new Set(m.glassesPixels);
  for (const shape of m.geometry.lenses) forEachPixelInPolygon(shape, w, h, (i) => hits.add(i));
  return paintFromPixels([...hits], w);
}

/** Çekimi engelleyen kurallar; öncelik bu sıradadır (gözlük önce söylenir). */
export type Blocker = 'glasses' | 'forehead' | 'expression';
const BLOCKERS: readonly Blocker[] = ['glasses', 'forehead', 'expression'];

/**
 * Titremeyi önleyen eşik ve süre: bir sorun `onMs` boyunca sürekli görülünce açılır,
 * `offMs` boyunca hiç görülmeyince kapanır. Ölçülemeyen karede (null) durum korunur.
 */
export class OcclusionTracker {
  private readonly state: Record<Blocker, { active: boolean; since: number | null }> = {
    glasses: { active: false, since: null },
    forehead: { active: false, since: null },
    expression: { active: false, since: null },
  };

  constructor(
    private readonly onMs: number,
    private readonly offMs: number,
  ) {}

  update(time: number, observed: Partial<Record<Blocker, boolean | null>>): Record<Blocker, boolean> {
    for (const key of BLOCKERS) {
      const seen = observed[key];
      if (seen == null) continue;
      const s = this.state[key];
      if (seen === s.active) {
        s.since = null;
        continue;
      }
      s.since ??= time;
      if (time - s.since >= (seen ? this.onMs : this.offMs)) {
        s.active = seen;
        s.since = null;
      }
    }
    return { glasses: this.state.glasses.active, forehead: this.state.forehead.active, expression: this.state.expression.active };
  }

  reset(): void {
    for (const s of Object.values(this.state)) {
      s.active = false;
      s.since = null;
    }
  }
}

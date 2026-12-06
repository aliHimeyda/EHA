import type { PhotoSlot } from '@/contracts';
import { CAPTURE_CONFIG } from './captureConfig';

/**
 * Nötr ifade kuralı. 3B model yüzün gevşek hâlinden kurulur; gülümseme, açık ağız ya da kalkık kaş
 * yüzeyi (özellikle burun çevresini) değiştirir. Ölçüm MediaPipe yüz modelinin ifade katsayılarıyla
 * (blendshape, 0–1) yapılır; eşikler `CAPTURE_CONFIG.expression` içindedir.
 *
 * Göz kısma (eyeSquint) ve dudak bastırma (mouthPress) nötr yüzlerde de 0,5–0,86 ölçüldüğü için
 * kullanılmaz.
 */
export type ExpressionKind = 'mouth-open' | 'smile' | 'lips' | 'brows-raised' | 'brows-down' | 'eyes-closed' | 'nose' | 'cheeks';

export interface BlendshapeCategory {
  categoryName: string;
  score: number;
}

/** Katsayılar yalnızca yüz kameraya dönükken güvenilir: ön ve çapraz açılar. */
export const EXPRESSION_SLOTS: ReadonlySet<PhotoSlot> = new Set(['front', 'right_45', 'left_45']);

/** Kamerada üstteki yönerge ve dosya kartındaki uyarı. */
export const EXPRESSION_COPY: Record<ExpressionKind, { title: string; hint: string; file: string }> = {
  'mouth-open': {
    title: 'Ağzınızı kapatın',
    hint: 'Dudaklarınız hafifçe birleşik, yüzünüz gevşek olsun.',
    file: 'Ağız açık görünüyor. Ağzın kapalı, yüzün gevşek olduğu bir fotoğraf seçin.',
  },
  smile: {
    title: 'Gülümsemeyin',
    hint: 'Yüzünüz nötr olmalı; dudaklarınızı ve yanaklarınızı gevşetin.',
    file: 'Gülümseme algılandı. Nötr ifadeli (gülümsemeyen) bir fotoğraf seçin.',
  },
  lips: {
    title: 'Dudaklarınızı gevşetin',
    hint: 'Dudaklarınızı büzmeyin; ağzınız doğal hâlinde kalsın.',
    file: 'Dudaklar büzülmüş görünüyor. Ağzın doğal hâlinde olduğu bir fotoğraf seçin.',
  },
  'brows-raised': {
    title: 'Kaşlarınızı indirin',
    hint: 'Kaşlarınızı kaldırmayın; alnınız gevşek olsun.',
    file: 'Kaşlar kalkık görünüyor. Yüzün gevşek olduğu nötr bir fotoğraf seçin.',
  },
  'brows-down': {
    title: 'Kaşlarınızı çatmayın',
    hint: 'Alnınızı ve kaşlarınızı gevşetin.',
    file: 'Kaşlar çatık görünüyor. Yüzün gevşek olduğu nötr bir fotoğraf seçin.',
  },
  'eyes-closed': {
    title: 'Gözlerinizi açın',
    hint: 'Gözleriniz açık, bakışınız kamerada olsun.',
    file: 'Gözler kapalı görünüyor. Gözlerin açık olduğu bir fotoğraf seçin.',
  },
  nose: {
    title: 'Burnunuzu kırıştırmayın',
    hint: 'Yüzünüzü gevşetin; burun çevresi doğal hâlinde olmalı.',
    file: 'Burun çevresi kırışık görünüyor. Yüzün gevşek olduğu nötr bir fotoğraf seçin.',
  },
  cheeks: {
    title: 'Yanaklarınızı şişirmeyin',
    hint: 'Yanaklarınızı ve dudaklarınızı gevşetin.',
    file: 'Yanaklar şişirilmiş görünüyor. Yüzün gevşek olduğu nötr bir fotoğraf seçin.',
  },
};

/**
 * Uyarıda kırmızı ağın çizileceği yüz bölgeleri (MediaPipe yüz noktası indisleri). Her liste
 * kendi içinde dışbükey zarfla kapatılır; bir bölge birden çok parçadan oluşabilir (iki kaş).
 */
const MOUTH = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146];
const BROW_RIGHT = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 108, 69, 104, 68];
const BROW_LEFT = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276, 337, 299, 333, 298];
const EYE_RIGHT = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7];
const EYE_LEFT = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249];
const NOSE = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 64, 294, 48, 278, 49, 279, 129, 358, 219, 439, 102, 331];
const CHEEK_RIGHT = [50, 101, 118, 117, 123, 147, 187, 205, 36, 206, 216, 192];
const CHEEK_LEFT = [280, 330, 347, 346, 352, 376, 411, 425, 266, 426, 436, 416];

export const EXPRESSION_REGIONS: Record<ExpressionKind, { parts: number[][]; grow: number }> = {
  'mouth-open': { parts: [MOUTH], grow: 1.25 },
  smile: { parts: [MOUTH, CHEEK_RIGHT, CHEEK_LEFT], grow: 1.1 },
  lips: { parts: [MOUTH], grow: 1.25 },
  'brows-raised': { parts: [BROW_RIGHT, BROW_LEFT], grow: 1.15 },
  'brows-down': { parts: [BROW_RIGHT, BROW_LEFT], grow: 1.15 },
  'eyes-closed': { parts: [EYE_RIGHT, EYE_LEFT], grow: 1.45 },
  nose: { parts: [NOSE], grow: 1.1 },
  cheeks: { parts: [CHEEK_RIGHT, CHEEK_LEFT], grow: 1.15 },
};

/**
 * Katsayılardan nötr olmayan ifadeyi bulur; birden çoksa önce düzeltilmesi gereken (en belirgin
 * değişikliği yapan) döner. Nötr yüzde null.
 */
export function measureExpression(
  categories: ReadonlyArray<BlendshapeCategory> | null | undefined,
  limits = CAPTURE_CONFIG.expression,
): ExpressionKind | null {
  if (!categories || categories.length === 0) return null;
  const s = new Map(categories.map((c) => [c.categoryName, c.score]));
  const get = (name: string) => s.get(name) ?? 0;
  const mean = (a: string, b: string) => (get(a) + get(b)) / 2;

  if (get('jawOpen') >= limits.jawOpen || mean('mouthLowerDownLeft', 'mouthLowerDownRight') >= limits.mouthLowerDown) return 'mouth-open';
  if (mean('mouthSmileLeft', 'mouthSmileRight') >= limits.smile) return 'smile';
  if (get('mouthPucker') >= limits.pucker || get('mouthFunnel') >= limits.funnel) return 'lips';
  if (get('browInnerUp') >= limits.browInnerUp && mean('browOuterUpLeft', 'browOuterUpRight') >= limits.browOuterUp) return 'brows-raised';
  if (mean('browDownLeft', 'browDownRight') >= limits.browDown) return 'brows-down';
  if (Math.min(get('eyeBlinkLeft'), get('eyeBlinkRight')) >= limits.eyeBlink) return 'eyes-closed';
  if (mean('noseSneerLeft', 'noseSneerRight') >= limits.noseSneer) return 'nose';
  if (get('cheekPuff') >= limits.cheekPuff) return 'cheeks';
  return null;
}

/** Bölgenin ekrandaki çokgenleri: her parçanın dışbükey zarfı, ağırlık merkezinden `grow` kat büyütülmüş. */
export function expressionPolygons(
  kind: ExpressionKind,
  project: (index: number) => { x: number; y: number } | null,
): { x: number; y: number }[][] {
  const { parts, grow } = EXPRESSION_REGIONS[kind];
  const polygons: { x: number; y: number }[][] = [];
  for (const part of parts) {
    const points = part.map(project).filter((p): p is { x: number; y: number } => p !== null);
    if (points.length < 3) continue;
    const hull = convexHull(points);
    const cx = hull.reduce((sum, p) => sum + p.x, 0) / hull.length;
    const cy = hull.reduce((sum, p) => sum + p.y, 0) / hull.length;
    polygons.push(hull.map((p) => ({ x: cx + (p.x - cx) * grow, y: cy + (p.y - cy) * grow })));
  }
  return polygons;
}

/** Andrew'un tek yönlü zincir algoritması. */
export function convexHull(points: { x: number; y: number }[]): { x: number; y: number }[] {
  const sorted = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
  if (sorted.length < 3) return sorted;
  const cross = (o: { x: number; y: number }, a: { x: number; y: number }, b: { x: number; y: number }) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower: { x: number; y: number }[] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2]!, lower[lower.length - 1]!, p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: { x: number; y: number }[] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i]!;
    while (upper.length >= 2 && cross(upper[upper.length - 2]!, upper[upper.length - 1]!, p) <= 0) upper.pop();
    upper.push(p);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

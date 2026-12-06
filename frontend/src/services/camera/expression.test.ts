import { describe, expect, it } from 'vitest';
import { CAPTURE_CONFIG } from './captureConfig';
import { CaptureGate, issueHint, type FrameObservation } from './captureGate';
import { EXPRESSION_COPY, EXPRESSION_REGIONS, convexHull, expressionPolygons, measureExpression, type ExpressionKind } from './expression';
import { OcclusionTracker } from './occlusion';

const shapes = (scores: Record<string, number>) => Object.entries(scores).map(([categoryName, score]) => ({ categoryName, score }));

/** Ölçümde nötr portrelerde görülen en yüksek değerlere yakın, ama eşik altı bir yüz. */
const NEUTRAL = {
  jawOpen: 0.06,
  mouthLowerDownLeft: 0.1,
  mouthLowerDownRight: 0.11,
  mouthSmileLeft: 0.3,
  mouthSmileRight: 0.28,
  mouthPucker: 0.29,
  browInnerUp: 0.41,
  browOuterUpLeft: 0.47,
  browOuterUpRight: 0.45,
  browDownLeft: 0.29,
  browDownRight: 0.2,
  eyeBlinkLeft: 0.26,
  eyeBlinkRight: 0.2,
  // Nötrde de yüksek çıkabilen, kullanılmayan katsayılar.
  eyeSquintLeft: 0.86,
  eyeSquintRight: 0.8,
  mouthPressLeft: 0.66,
  mouthPressRight: 0.6,
};

describe('measureExpression', () => {
  it('nötr yüzde (göz kısma, dudak bastırma yüksek olsa da) uyarı yok', () => {
    expect(measureExpression(shapes(NEUTRAL))).toBeNull();
    expect(measureExpression([])).toBeNull();
    expect(measureExpression(null)).toBeNull();
  });

  it.each<[ExpressionKind, Record<string, number>]>([
    ['smile', { mouthSmileLeft: 0.5, mouthSmileRight: 0.46 }],
    ['mouth-open', { jawOpen: 0.25 }],
    ['mouth-open', { mouthLowerDownLeft: 0.35, mouthLowerDownRight: 0.33 }],
    ['lips', { mouthPucker: 0.6 }],
    ['lips', { mouthFunnel: 0.4 }],
    ['brows-raised', { browInnerUp: 0.7, browOuterUpLeft: 0.58, browOuterUpRight: 0.56 }],
    ['brows-down', { browDownLeft: 0.62, browDownRight: 0.6 }],
    ['eyes-closed', { eyeBlinkLeft: 0.55, eyeBlinkRight: 0.6 }],
    ['nose', { noseSneerLeft: 0.6, noseSneerRight: 0.55 }],
    ['cheeks', { cheekPuff: 0.5 }],
  ])('%s algılanır', (kind, scores) => {
    expect(measureExpression(shapes({ ...NEUTRAL, ...scores }))).toBe(kind);
  });

  it('tek taraflı ya da tek kaslı hareket uyarı değildir (göz kırpma, tek kaş)', () => {
    expect(measureExpression(shapes({ ...NEUTRAL, eyeBlinkLeft: 0.9 }))).toBeNull();
    expect(measureExpression(shapes({ ...NEUTRAL, browInnerUp: 0.8 }))).toBeNull();
    expect(measureExpression(shapes({ ...NEUTRAL, mouthSmileLeft: 0.6, mouthSmileRight: 0.1 }))).toBeNull();
  });

  it('kahkaha (gülümseme + açık ağız) önce ağzı kapatmayı ister', () => {
    expect(measureExpression(shapes({ ...NEUTRAL, mouthSmileLeft: 0.8, mouthSmileRight: 0.8, jawOpen: 0.4 }))).toBe('mouth-open');
  });

  it('eşikler nötr ölçümlerin üstünde, ifadeli ölçümlerin altında', () => {
    const e = CAPTURE_CONFIG.expression;
    expect(e.smile).toBeGreaterThan(0.3);
    expect(e.smile).toBeLessThan(0.48);
    expect(e.jawOpen).toBeGreaterThan(0.06);
    expect(e.jawOpen).toBeLessThan(0.19);
    expect(e.browDown).toBeGreaterThan(0.29);
    expect(e.browDown).toBeLessThan(0.61);
  });

  it('her ifadenin yönergesi ve dosya uyarısı var', () => {
    for (const kind of Object.keys(EXPRESSION_REGIONS) as ExpressionKind[]) {
      expect(EXPRESSION_COPY[kind].title.length).toBeGreaterThan(0);
      expect(EXPRESSION_COPY[kind].file.length).toBeGreaterThan(0);
    }
  });
});

describe('expressionPolygons', () => {
  it('dışbükey zarf köşeleri ve iç noktayı atar', () => {
    const hull = convexHull([
      { x: 0, y: 0 },
      { x: 2, y: 0 },
      { x: 1, y: 1 },
      { x: 2, y: 2 },
      { x: 0, y: 2 },
    ]);
    expect(hull).toHaveLength(4);
    expect(hull).not.toContainEqual({ x: 1, y: 1 });
  });

  it('bölge her parça için ayrı, ağırlık merkezinden büyütülmüş çokgen verir', () => {
    // Noktalar indise göre bir çember üstünde: her parçanın zarfı dolu bir çokgen olur.
    const project = (i: number) => ({ x: 100 + 50 * Math.cos(i), y: 100 + 50 * Math.sin(i) });
    const brows = expressionPolygons('brows-raised', project);
    expect(brows).toHaveLength(2);
    const mouth = expressionPolygons('mouth-open', project)[0]!;
    const raw = convexHull(EXPRESSION_REGIONS['mouth-open'].parts[0]!.map(project));
    const span = (poly: { x: number }[]) => Math.max(...poly.map((p) => p.x)) - Math.min(...poly.map((p) => p.x));
    expect(span(mouth)).toBeCloseTo(span(raw) * EXPRESSION_REGIONS['mouth-open'].grow, 6);
  });

  it('görünmeyen noktalar atlanır; üçten azsa çokgen yok', () => {
    expect(expressionPolygons('smile', () => null)).toEqual([]);
  });
});

describe('ifade engeli', () => {
  it('izleyici ifadeyi de gecikmeli açar ve kapatır', () => {
    const tracker = new OcclusionTracker(CAPTURE_CONFIG.blockerOnMs, CAPTURE_CONFIG.blockerOffMs);
    expect(tracker.update(0, { expression: true }).expression).toBe(false);
    expect(tracker.update(CAPTURE_CONFIG.blockerOnMs + 10, { expression: true }).expression).toBe(true);
    expect(tracker.update(CAPTURE_CONFIG.blockerOnMs + 100, { expression: false }).expression).toBe(true);
    expect(tracker.update(CAPTURE_CONFIG.blockerOnMs + 120 + CAPTURE_CONFIG.blockerOffMs, { expression: false }).expression).toBe(false);
  });

  it('gülümserken doğru pozda bile çekilmez; yüz gevşeyince çekim kendiliğinden sürer', () => {
    const frame = (time: number, blocker: FrameObservation['blocker']): FrameObservation => ({
      time,
      frameWidth: 1280,
      frameHeight: 720,
      blocker,
      face: { pose: { yaw: 0, pitch: 0, roll: 0 }, box: { x0: 0.4, y0: 0.31, x1: 0.6, y1: 0.69 }, sharpness: 400 },
    });
    const gate = new CaptureGate('front', null);
    for (let t = 0; t < 1500; t += 80) {
      const state = gate.update(frame(t, 'expression'));
      expect(state.issue).toBe('expression');
      expect(state.accepted).toBe(false);
    }
    expect(issueHint('front', 'expression')).toMatch(/nötr/);
    let accepted = -1;
    for (let t = 1500; t < 2500 && accepted < 0; t += 80) if (gate.update(frame(t, null)).accepted) accepted = t;
    expect(accepted).toBeGreaterThanOrEqual(1500 + CAPTURE_CONFIG.holdMs);
  });
});

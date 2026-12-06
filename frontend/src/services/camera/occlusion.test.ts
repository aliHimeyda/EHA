import { describe, expect, it } from 'vitest';
import { CAPTURE_CONFIG } from './captureConfig';
import { CaptureGate, type FrameObservation } from './captureGate';
import { OcclusionTracker, SEG, forEachPixelInPolygon, glassesPaint, measureOcclusion, occlusionGeometry } from './occlusion';

/** 200×200 maske üzerinde düz bakan yapay bir yüz: gözler y=0.45, kaşlar y=0.38, alın üstü y=0.2. */
const W = 200;
const H = 200;

function landmarks(): { x: number; y: number }[] {
  const points = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.6 }));
  const set = (i: number, x: number, y: number) => (points[i] = { x, y });
  set(33, 0.35, 0.45); // sağ göz dış köşe
  set(133, 0.45, 0.45); // sağ göz iç köşe
  set(362, 0.55, 0.45); // sol göz iç köşe
  set(263, 0.65, 0.45); // sol göz dış köşe
  set(168, 0.5, 0.45); // burun kökü
  const tops = [54, 103, 67, 109, 10, 338, 297, 332, 284];
  const brows = [70, 63, 105, 66, 107, 296, 334, 293, 300];
  tops.forEach((index, k) => set(index, 0.3 + k * 0.05, 0.2));
  brows.forEach((index, k) => set(index, 0.3 + k * 0.05, 0.38));
  set(336, 0.5, 0.38); // orta kaş noktası 107 ile 336'nın ortası
  set(107, 0.5, 0.38);
  return points;
}

function faceMask(): Uint8Array {
  return new Uint8Array(W * H).fill(SEG.faceSkin);
}

function fillRect(mask: Uint8Array, x0: number, y0: number, x1: number, y1: number, value: number): void {
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) mask[y * W + x] = value;
}

describe('forEachPixelInPolygon', () => {
  it('eksene hizalı karede alan kadar piksel ziyaret eder', () => {
    let count = 0;
    forEachPixelInPolygon(
      [
        { x: 10, y: 10 },
        { x: 30, y: 10 },
        { x: 30, y: 20 },
        { x: 10, y: 20 },
      ],
      W,
      H,
      () => count++,
    );
    expect(count).toBeGreaterThanOrEqual(19 * 9);
    expect(count).toBeLessThanOrEqual(21 * 11);
  });

  it('görüntü dışına taşan çokgeni kırpar', () => {
    const seen: number[] = [];
    forEachPixelInPolygon(
      [
        { x: -50, y: -50 },
        { x: 5, y: -50 },
        { x: 5, y: 5 },
        { x: -50, y: 5 },
      ],
      W,
      H,
      (i) => seen.push(i),
    );
    expect(seen.every((i) => i >= 0 && i < W * H && i % W <= 5)).toBe(true);
  });
});

describe('measureOcclusion', () => {
  it('temiz yüz: gözlük ve alın payı sıfır', () => {
    const m = measureOcclusion(faceMask(), W, H, landmarks());
    expect(m.glasses).toBe(0);
    expect(m.forehead).toBe(0);
    expect(m.foreheadCover).toBeNull();
  });

  it('göz hizasındaki çerçeve gözlük sayılır', () => {
    const mask = faceMask();
    fillRect(mask, 62, 88, 138, 91, SEG.accessory); // çerçevenin üst kenarı ve köprü
    const m = measureOcclusion(mask, W, H, landmarks());
    expect(m.glasses).toBeGreaterThanOrEqual(CAPTURE_CONFIG.glassesMinScore);
    expect(m.forehead).toBe(0);
  });

  it('alına bağlı şapka siperi gözlük sayılmaz, alın kapalı (nesne) sayılır', () => {
    const mask = faceMask();
    fillRect(mask, 40, 0, 160, 86, SEG.accessory); // tepe, alın ve göz kutusuna inen siper tek parça
    const m = measureOcclusion(mask, W, H, landmarks());
    expect(m.glasses).toBe(0);
    expect(m.forehead).toBeGreaterThanOrEqual(CAPTURE_CONFIG.foreheadMaxCover);
    expect(m.foreheadCover).toBe('object');
  });

  it('perçem alın kapalı (saç) sayılır', () => {
    const mask = faceMask();
    fillRect(mask, 40, 30, 160, 70, SEG.hair);
    const m = measureOcclusion(mask, W, H, landmarks());
    expect(m.forehead).toBeGreaterThanOrEqual(CAPTURE_CONFIG.foreheadMaxCover);
    expect(m.foreheadCover).toBe('hair');
    expect(m.glasses).toBe(0);
  });

  it('kaş kılları (şeridin altında) alını kapatmaz', () => {
    const mask = faceMask();
    fillRect(mask, 55, 72, 145, 77, SEG.hair); // y≈0.36–0.385
    expect(measureOcclusion(mask, W, H, landmarks()).forehead).toBeLessThan(CAPTURE_CONFIG.foreheadMaxCover);
  });
});

describe('uyarı boyaması', () => {
  it('gözlük ağı seyrek çerçevede de iki camı ve köprüyü kaplar', () => {
    const mask = faceMask();
    fillRect(mask, 62, 88, 138, 89, SEG.accessory);
    const m = measureOcclusion(mask, W, H, landmarks());
    const paint = glassesPaint(m, W, H)!;
    expect(paint).not.toBeNull();
    // İki camın dış kenarları: göz köşelerinin ötesi (x≈0.35·200 ve 0.65·200)
    expect(paint.x).toBeLessThan(70);
    expect(paint.x + paint.width).toBeGreaterThan(130);
    let opaque = 0;
    for (let i = 3; i < paint.rgba.length; i += 4) if (paint.rgba[i]) opaque++;
    expect(opaque).toBeGreaterThan(m.glassesPixels.length * 4);
  });

  it('cam elipsleri göz merkezlerinde', () => {
    const [right, left] = occlusionGeometry(landmarks(), W, H).lenses;
    const centre = (shape: { x: number; y: number }[]) => shape.reduce((a, p) => ({ x: a.x + p.x / shape.length, y: a.y + p.y / shape.length }), { x: 0, y: 0 });
    expect(centre(right!).x).toBeCloseTo(80, 0);
    expect(centre(left!).x).toBeCloseTo(120, 0);
    expect(centre(right!).y).toBeLessThan(90); // biraz yukarı (kaşa doğru)
  });
});

describe('OcclusionTracker', () => {
  it('sorun açılmak için onMs, kapanmak için offMs boyunca sürmeli; bilgi yoksa durum korunur', () => {
    const tracker = new OcclusionTracker(350, 600);
    expect(tracker.update(0, { glasses: true }).glasses).toBe(false);
    expect(tracker.update(300, { glasses: true }).glasses).toBe(false);
    expect(tracker.update(360, { glasses: true }).glasses).toBe(true);
    expect(tracker.update(400, { glasses: false }).glasses).toBe(true);
    expect(tracker.update(700, {}).glasses).toBe(true); // yüz yok: değişmez
    expect(tracker.update(900, { glasses: false }).glasses).toBe(true);
    expect(tracker.update(1001, { glasses: false }).glasses).toBe(false);
  });

  it('kısa titremeler uyarıyı açmaz', () => {
    const tracker = new OcclusionTracker(350, 600);
    for (let t = 0; t < 2000; t += 100) expect(tracker.update(t, { forehead: t % 400 === 0 }).forehead).toBe(false);
  });
});

describe('CaptureGate engelleri', () => {
  const frame = (time: number, blocker: FrameObservation['blocker']): FrameObservation => ({
    time,
    frameWidth: 1280,
    frameHeight: 720,
    blocker,
    face: { pose: { yaw: 0, pitch: 0, roll: 0 }, box: { x0: 0.4, y0: 0.31, x1: 0.6, y1: 0.69 }, sharpness: 400 },
  });

  it('gözlük varken doğru pozda bile çekilmez; kaldırılınca çekim kendiliğinden sürer', () => {
    const gate = new CaptureGate('front', null);
    for (let t = 0; t < 2000; t += 80) {
      const state = gate.update(frame(t, 'glasses'));
      expect(state.issue).toBe('glasses');
      expect(state.accepted).toBe(false);
      expect(state.progress).toBe(0);
    }
    let accepted = -1;
    for (let t = 2000; t < 3000 && accepted < 0; t += 80) if (gate.update(frame(t, null)).accepted) accepted = t;
    expect(accepted).toBeGreaterThanOrEqual(2000 + CAPTURE_CONFIG.holdMs);
  });

  it('bekleme sürerken alın kapanırsa bekleme baştan başlar', () => {
    const gate = new CaptureGate('front', null);
    for (let t = 0; t < 400; t += 80) gate.update(frame(t, null));
    expect(gate.update(frame(400, 'forehead')).issue).toBe('forehead');
    const state = gate.update(frame(480, null));
    expect(state.accepted).toBe(false);
    expect(state.progress).toBeLessThan(0.2);
  });
});

import { describe, expect, it } from 'vitest';
import { CAPTURE_CONFIG } from './captureConfig';
import { CaptureGate, type FrameObservation } from './captureGate';
import { initialTargets, nextStage } from './capturePlan';
import { coverTransform, depthBand, faceRelief, fitLongEdge, laplacianVariance, mapNormalizedPoint } from './frameGeometry';
import { headPoseFromMatrix, matrixFromHeadPose, type HeadPose } from './headPose';

const FRAME_MS = 80;
const SHARP = 400;

function frame(time: number, pose: Partial<HeadPose> | null, options: { cx?: number; cy?: number; size?: number; sharpness?: number } = {}): FrameObservation {
  const { cx = 0.5, cy = 0.5, size = 0.3, sharpness = SHARP } = options;
  // 1280×720: yüz genişliği kısa kenarın `size` katı
  const halfW = (size * 720) / 1280 / 2;
  const halfH = size / 1.6;
  return {
    time,
    frameWidth: 1280,
    frameHeight: 720,
    face: pose
      ? { pose: { yaw: 0, pitch: 0, roll: 0, ...pose }, box: { x0: cx - halfW, y0: cy - halfH, x1: cx + halfW, y1: cy + halfH }, sharpness }
      : null,
  };
}

/** Aynı pozla `count` kare verir; ilk kabul edilen karenin zamanını döndürür. */
function feed(gate: CaptureGate, start: number, count: number, pose: Partial<HeadPose> | null, options?: Parameters<typeof frame>[2]) {
  const states = [];
  for (let i = 0; i < count; i++) states.push({ time: start + i * FRAME_MS, ...gate.update(frame(start + i * FRAME_MS, pose, options)) });
  return states;
}

describe('headPoseFromMatrix', () => {
  it('poz → matris → poz aynı açıları verir', () => {
    for (const pose of [
      { yaw: 0, pitch: 0, roll: 0 },
      { yaw: 45, pitch: 5, roll: -3 },
      { yaw: -40, pitch: -10, roll: 8 },
    ]) {
      const back = headPoseFromMatrix(matrixFromHeadPose(pose));
      expect(back.yaw).toBeCloseTo(pose.yaw, 6);
      expect(back.pitch).toBeCloseTo(pose.pitch, 6);
      expect(back.roll).toBeCloseTo(pose.roll, 6);
    }
  });

  it('kişi kendi sağına dönünce burun kanonik −x yönüne gider ve yaw pozitif olur', () => {
    // Sütun öncelikli: ileri ekseni (R02, R12, R22) = data[8], data[9], data[10]
    const turnRight = matrixFromHeadPose({ yaw: 45, pitch: 0, roll: 0 });
    expect(turnRight[8]).toBeLessThan(0);
    expect(headPoseFromMatrix(turnRight).yaw).toBeCloseTo(45, 6);
  });

  it('öteleme açıyı değiştirmez', () => {
    const a = headPoseFromMatrix(matrixFromHeadPose({ yaw: 3, pitch: 0, roll: 0 }, [0, 0, -50]));
    const b = headPoseFromMatrix(matrixFromHeadPose({ yaw: 3, pitch: 0, roll: 0 }, [15, -4, -50]));
    expect(b.yaw).toBeCloseTo(a.yaw, 9);
  });
});

describe('CaptureGate', () => {
  it('ön: ±8° içinde 500 ms kalınca tek kare kabul edilir ve kilitlenir', () => {
    const gate = new CaptureGate('front', null);
    const states = feed(gate, 0, 12, { yaw: 4 });
    const accepted = states.filter((s) => s.accepted);
    expect(accepted).toHaveLength(1);
    expect(accepted[0]!.time).toBeGreaterThanOrEqual(CAPTURE_CONFIG.holdMs);
    expect(accepted[0]!.neutral!.yaw).toBeCloseTo(4, 6);
    expect(gate.isDone).toBe(true);
  });

  it('ön: 8° dışında kabul yok', () => {
    const gate = new CaptureGate('front', null);
    const states = feed(gate, 0, 20, { yaw: 12 });
    expect(states.some((s) => s.accepted)).toBe(false);
    expect(states.at(-1)!.issue).toBe('face-camera');
  });

  it('sağ çapraz: nötre göre 35–55° aralığı', () => {
    const neutral = { yaw: 5, pitch: 0 };
    const tooLittle = feed(new CaptureGate('right_45', neutral), 0, 20, { yaw: 5 + 30 });
    expect(tooLittle.some((s) => s.accepted)).toBe(false);
    expect(tooLittle.at(-1)!.issue).toBe('turn-more');

    const tooMuch = feed(new CaptureGate('right_45', neutral), 0, 20, { yaw: 5 + 60 });
    expect(tooMuch.some((s) => s.accepted)).toBe(false);
    expect(tooMuch.at(-1)!.issue).toBe('turn-less');

    const ok = feed(new CaptureGate('right_45', neutral), 0, 20, { yaw: 5 + 44 });
    expect(ok.filter((s) => s.accepted)).toHaveLength(1);
  });

  it('sol çapraz yalnızca kişinin kendi soluna dönüşüyle (negatif yaw) kabul edilir', () => {
    const neutral = { yaw: 0, pitch: 0 };
    expect(feed(new CaptureGate('left_45', neutral), 0, 20, { yaw: 45 }).some((s) => s.accepted)).toBe(false);
    expect(feed(new CaptureGate('left_45', neutral), 0, 20, { yaw: -45 }).filter((s) => s.accepted)).toHaveLength(1);
  });

  it('başı çevirmeden yana kaymak çapraz çekim başlatmaz', () => {
    const gate = new CaptureGate('right_45', { yaw: 0, pitch: 0 });
    const states = [];
    for (let i = 0; i < 60; i++) {
      const cx = 0.25 + (i % 30) * 0.017; // yavaşça yana kayma
      states.push(gate.update(frame(i * FRAME_MS, { yaw: 2 }, { cx })));
    }
    expect(states.some((s) => s.accepted)).toBe(false);
  });

  it('yüz kaybolunca bekleme sıfırlanır', () => {
    const gate = new CaptureGate('front', null);
    feed(gate, 0, 5, { yaw: 0 }); // 320 ms
    const lost = gate.update(frame(400, null));
    expect(lost.issue).toBe('no-face');
    expect(lost.progress).toBe(0);
    const after = feed(gate, 480, 6, { yaw: 0 });
    // Kayıptan sonra sayaç yeniden başlar: 480 + 400 ms'de henüz kabul yok
    expect(after.slice(0, 6).some((s) => s.accepted)).toBe(false);
  });

  it('aralık dışına çıkınca bekleme sıfırlanır', () => {
    const gate = new CaptureGate('front', null);
    feed(gate, 0, 5, { yaw: 0 });
    const out = gate.update(frame(400, { yaw: 15 }));
    expect(out.progress).toBe(0);
    expect(out.issue).toBe('face-camera');
  });

  it('bulanık kare beklemeyi sıfırlar', () => {
    const gate = new CaptureGate('front', null);
    feed(gate, 0, 5, { yaw: 0 }, { sharpness: SHARP });
    const blurred = gate.update(frame(400, { yaw: 0 }, { sharpness: SHARP * 0.2 }));
    expect(blurred.issue).toBe('blurry');
    expect(blurred.progress).toBe(0);
  });

  it('hızlı baş hareketi beklemeyi sıfırlar', () => {
    const gate = new CaptureGate('right_45', { yaw: 0, pitch: 0 });
    gate.update(frame(0, { yaw: 38 }));
    const fast = gate.update(frame(FRAME_MS, { yaw: 50 })); // 12° / 80 ms = 150°/sn
    expect(fast.issue).toBe('moving');
  });

  it('eğik baş ve yakınlık uyarıları', () => {
    expect(new CaptureGate('front', null).update(frame(0, { roll: 20 })).issue).toBe('tilt');
    expect(new CaptureGate('front', null).update(frame(0, {}, { size: 0.1 })).issue).toBe('too-far');
    expect(new CaptureGate('front', null).update(frame(0, {}, { cx: 0.05 })).issue).toBe('off-center');
  });

  it('çapraz aşama nötr bakış olmadan kurulamaz', () => {
    expect(() => new CaptureGate('left_45', null)).toThrow();
  });
});

describe('çekim planı', () => {
  const none = { front: false, right_45: false, left_45: false, right_90: false, left_90: false, base: false };
  const required = { ...none, front: true, right_45: true, left_45: true };

  it('hepsi boşsa ön → sağ → sol, ardından sol profil → sağ profil → alt', () => {
    const { targets } = initialTargets(none);
    expect(targets).toEqual(['front', 'right_45', 'left_45', 'left_90', 'right_90', 'base']);
    expect(nextStage(targets, new Set(), false)).toBe('front');
    expect(nextStage(targets, new Set(['front']), true)).toBe('right_45');
    expect(nextStage(targets, new Set(['front', 'right_45']), true)).toBe('left_45');
    expect(nextStage(targets, new Set(['front', 'right_45', 'left_45']), true)).toBe('left_90');
    expect(nextStage(targets, new Set(['front', 'right_45', 'left_45', 'left_90', 'right_90']), true)).toBe('base');
    expect(nextStage(targets, new Set(targets), true)).toBeNull();
  });

  it('ön dosyadan geldiyse önü çekmez, önce düz bakışı ölçer', () => {
    const { targets } = initialTargets({ ...none, front: true });
    expect(targets).toEqual(['right_45', 'left_45', 'left_90', 'right_90', 'base']);
    expect(nextStage(targets, new Set(), false)).toBe('calibrate');
    expect(nextStage(targets, new Set(), true)).toBe('right_45');
  });

  it('zorunlu üçü doluysa seçim istenir; eksik ek açılar önerilir', () => {
    expect(initialTargets(required)).toEqual({ targets: [], needsChoice: true, suggested: ['left_90', 'right_90', 'base'] });
    expect(initialTargets({ ...required, base: true, left_90: true, right_90: true })).toEqual({ targets: [], needsChoice: true, suggested: [] });
  });

  it('"Yeniden çek" yalnızca o alanı hedefler; yalnız alt açı için önce düz bakış ölçülür', () => {
    expect(initialTargets(required, ['right_45']).targets).toEqual(['right_45']);
    expect(initialTargets(none, ['left_45', 'front']).targets).toEqual(['front', 'left_45']);
    expect(nextStage(['base'], new Set(), false)).toBe('calibrate');
  });
});

describe('profil ve alt açı kapısı', () => {
  const neutral = { yaw: 2, pitch: 4 };

  /** Dönüş: ölçülen yaw adım adım artar, sonra yüz kaybolur ve görüntü sabit kalır. */
  function turnThenLose(gate: CaptureGate, sign: 1 | -1, options: { motion?: number; lostAt?: { cx: number } } = {}) {
    const states = [];
    let t = 0;
    for (const yaw of [10, 25, 40, 47, 50]) {
      states.push(gate.update(frame((t += FRAME_MS), { yaw: neutral.yaw + sign * yaw, pitch: neutral.pitch }, options.lostAt)));
    }
    for (let i = 0; i < 20; i++) states.push({ time: (t += FRAME_MS), ...gate.update({ ...frame(t, null), motion: options.motion ?? 0.5 }) });
    return states;
  }

  it('sağ profil: 45°+ dönüp takipten çıkan yüz, görüntü sabitse çekilir', () => {
    const states = turnThenLose(new CaptureGate('right_90', neutral), 1);
    const accepted = states.filter((s) => s.accepted);
    expect(accepted).toHaveLength(1);
    expect(accepted[0]!.profileHold).toBe(true);
    expect(accepted[0]!.neutral).toEqual(neutral);
  });

  it('profil: yanlış yöne dönüş, hareketli görüntü ya da kenardan çıkma çekim başlatmaz', () => {
    expect(turnThenLose(new CaptureGate('right_90', neutral), -1).some((s) => s.accepted)).toBe(false);
    expect(turnThenLose(new CaptureGate('left_90', neutral), 1).some((s) => s.accepted)).toBe(false);
    expect(turnThenLose(new CaptureGate('left_90', neutral), -1).filter((s) => s.accepted)).toHaveLength(1);
    expect(turnThenLose(new CaptureGate('right_90', neutral), 1, { motion: 12 }).some((s) => s.accepted)).toBe(false);
    expect(turnThenLose(new CaptureGate('right_90', neutral), 1, { lostAt: { cx: 0.1 } }).some((s) => s.accepted)).toBe(false);
  });

  it('profil: dönmeden kaybolan yüz (çerçeveden çıkma) çekilmez', () => {
    const gate = new CaptureGate('right_90', neutral);
    gate.update(frame(0, { yaw: neutral.yaw, pitch: neutral.pitch }));
    const states = Array.from({ length: 20 }, (_, i) => gate.update({ ...frame((i + 1) * FRAME_MS, null), motion: 0 }));
    expect(states.some((s) => s.accepted)).toBe(false);
    expect(states.at(-1)!.issue).toBe('no-face');
  });

  it('alt açı: nötre göre çene 28–50° yukarıdayken çekilir', () => {
    const lift = (deg: number) => ({ yaw: neutral.yaw, pitch: neutral.pitch + deg });
    expect(feed(new CaptureGate('base', neutral), 0, 20, lift(15)).at(-1)!.issue).toBe('tilt-more');
    expect(feed(new CaptureGate('base', neutral), 0, 20, lift(60)).at(-1)!.issue).toBe('tilt-less');
    expect(feed(new CaptureGate('base', neutral), 0, 20, { ...lift(35), yaw: neutral.yaw + 20 }).at(-1)!.issue).toBe('face-camera');
    expect(feed(new CaptureGate('base', neutral), 0, 20, lift(35)).filter((s) => s.accepted)).toHaveLength(1);
  });
});

describe('kare geometrisi', () => {
  it('cover: yatay video dikey kutuda yanlardan kırpılır', () => {
    const t = coverTransform(1280, 720, 390, 700);
    expect(t.scale).toBeCloseTo(700 / 720, 9);
    expect(t.offsetY).toBeCloseTo(0, 9);
    expect(t.offsetX).toBeCloseTo((390 - 1280 * (700 / 720)) / 2, 9);
    // Görüntü merkezi kutunun merkezine düşer
    const c = mapNormalizedPoint(t, 1280, 720, 0.5, 0.5);
    expect(c.x).toBeCloseTo(195, 6);
    expect(c.y).toBeCloseTo(350, 6);
  });

  it('cover: dikey video yatay kutuda üstten ve alttan kırpılır', () => {
    const t = coverTransform(720, 1280, 800, 600);
    expect(t.scale).toBeCloseTo(800 / 720, 9);
    expect(t.offsetX).toBeCloseTo(0, 9);
    expect(t.offsetY).toBeLessThan(0);
  });

  it('derinlik bandı: burun ucu (en yakın) en üstte, dudak ortada, yanak altta', () => {
    const near = -0.08; // burun ucu
    const far = 0.04; // yüz kenarı
    expect(depthBand(near, near, far, 6)).toBe(5);
    expect(depthBand(far, near, far, 6)).toBe(0);
    const lip = depthBand(-0.04, near, far, 6);
    expect(lip).toBeGreaterThan(0);
    expect(lip).toBeLessThan(5);
    expect(depthBand(0, 0, 0, 6)).toBe(5); // düz yüzeyde bölme hatası yok
  });

  it('yüz kabartması baş dönse de burnu en yüksek, dudağı ortada bulur', () => {
    // Düz bir yüz ızgarası; 0. nokta "dudak" (az çıkıntı), 1. nokta "burun ucu" (çok çıkıntı)
    const local: [number, number, number][] = [[0, 0.25, -0.02], [0, 0, -0.08]];
    for (let i = -4; i <= 4; i++) for (let j = -5; j <= 5; j++) local.push([i * 0.03, j * 0.03, 0]);
    for (const yawDeg of [0, 45, -40]) {
      const a = (yawDeg * Math.PI) / 180;
      const pts = local.map(([x, y, z]) => ({ x: 0.5 + (x * Math.cos(a) + z * Math.sin(a)) / 1.333, y: 0.5 + y, z: -x * Math.sin(a) + z * Math.cos(a) }));
      const relief = faceRelief(pts, 1333, 1000);
      const flatMax = Math.max(...Array.from(relief.slice(2)).map(Math.abs));
      expect(relief[1]).toBeGreaterThan(relief[0]!);
      expect(relief[0]).toBeGreaterThan(flatMax);
    }
  });

  it('analiz boyutu uzun kenara göre küçülür, büyütülmez', () => {
    expect(fitLongEdge(1920, 1080, 640)).toEqual({ width: 640, height: 360 });
    expect(fitLongEdge(1080, 1920, 640)).toEqual({ width: 360, height: 640 });
    expect(fitLongEdge(320, 240, 640)).toEqual({ width: 320, height: 240 });
  });

  it('Laplace varyansı keskin desende yüksek, düz yüzeyde sıfır', () => {
    const w = 32;
    const flat = new Uint8ClampedArray(w * w * 4).fill(128);
    const checker = new Uint8ClampedArray(w * w * 4);
    for (let i = 0; i < w * w; i++) checker.fill(((i % w) + Math.floor(i / w)) % 2 ? 255 : 0, i * 4, i * 4 + 4);
    expect(laplacianVariance(flat, w, w)).toBe(0);
    expect(laplacianVariance(checker, w, w)).toBeGreaterThan(1000);
  });
});

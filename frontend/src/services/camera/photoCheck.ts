import type { FaceLandmarker, ImageSegmenter } from '@mediapipe/tasks-vision';
import type { PhotoSlot } from '@/contracts';
import { CAPTURE_CONFIG } from './captureConfig';
import { EXPRESSION_SLOTS, measureExpression, type ExpressionKind } from './expression';
import { createSegmenter } from './faceLandmarker';
import { measureOcclusion } from './occlusion';

export type PhotoRuleIssue =
  | { kind: 'glasses' }
  | { kind: 'forehead'; cover: 'hair' | 'object' }
  | { kind: 'expression'; expression: ExpressionKind };

/** Alın kuralı yalnızca yüzün kameraya dönük olduğu açılarda denetlenir (canlı çekimle aynı). */
const FOREHEAD_SLOTS: ReadonlySet<PhotoSlot> = new Set(['front', 'right_45', 'left_45']);

interface StillModels {
  landmarker: FaceLandmarker;
  segmenter: ImageSegmenter | null;
}

let pending: Promise<StillModels> | null = null;
/** Görevler eşzamanlı çalışır; denetimler sırayla yapılır. */
let queue: Promise<unknown> = Promise.resolve();

function loadStillModels(): Promise<StillModels> {
  pending ??= (async () => {
    const vision = await import('@mediapipe/tasks-vision');
    const base = new URL(`${import.meta.env.BASE_URL}mediapipe/`, window.location.href).href;
    const fileset = await vision.FilesetResolver.forVisionTasks(`${base}wasm`);
    const options = (delegate: 'GPU' | 'CPU') => ({
      baseOptions: { modelAssetPath: `${base}face_landmarker.task`, delegate },
      runningMode: 'IMAGE' as const,
      numFaces: 1,
      outputFaceBlendshapes: true,
    });
    let landmarker: FaceLandmarker;
    try {
      landmarker = await vision.FaceLandmarker.createFromOptions(fileset, options('GPU'));
    } catch {
      landmarker = await vision.FaceLandmarker.createFromOptions(fileset, options('CPU'));
    }
    const segmenter = await createSegmenter(vision, fileset, base, 'IMAGE');
    return { landmarker, segmenter };
  })().catch((error: unknown) => {
    pending = null;
    throw error;
  });
  return pending;
}

/**
 * Seçilen fotoğrafta gözlük, kapalı alın ve nötr ifade denetimi (cihazda; hiçbir yere
 * gönderilmez). Yüz bulunamazsa ya da yüz modeli yüklenemezse boş döner: o durumları sunucu zaten
 * bildirir. Bölütleyici yüklenemezse yalnızca ifade denetlenir.
 */
export function checkPhotoRules(file: Blob, slot: PhotoSlot): Promise<PhotoRuleIssue[]> {
  const run = queue.then(() => check(file, slot));
  queue = run.catch(() => undefined);
  return run.catch((error: unknown) => {
    console.warn('[foto] kural denetimi yapılamadı', error);
    return [];
  });
}

async function check(file: Blob, slot: PhotoSlot): Promise<PhotoRuleIssue[]> {
  const { landmarker, segmenter } = await loadStillModels();
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, CAPTURE_CONFIG.analysisLongEdge / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  canvas.getContext('2d')!.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();

  const detected = landmarker.detect(canvas);
  const landmarks = detected.faceLandmarks[0];
  if (!landmarks) return [];
  const issues: PhotoRuleIssue[] = [];
  const expression = EXPRESSION_SLOTS.has(slot) ? measureExpression(detected.faceBlendshapes?.[0]?.categories) : null;
  if (expression) issues.push({ kind: 'expression', expression });
  if (!segmenter) return issues;

  let mask: Uint8Array | null = null;
  let width = canvas.width;
  let height = canvas.height;
  segmenter.segment(canvas, (result) => {
    const category = result.categoryMask;
    if (!category) return;
    width = category.width;
    height = category.height;
    mask = category.getAsUint8Array().slice();
  });
  const found = mask as Uint8Array | null;
  if (!found) return issues;
  const m = measureOcclusion(found, width, height, landmarks);
  if (m.glasses >= CAPTURE_CONFIG.glassesMinScore) issues.push({ kind: 'glasses' });
  if (FOREHEAD_SLOTS.has(slot) && m.forehead >= CAPTURE_CONFIG.foreheadMaxCover) issues.push({ kind: 'forehead', cover: m.foreheadCover ?? 'hair' });
  return issues;
}

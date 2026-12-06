import type { FaceLandmarker, FaceLandmarkerOptions, ImageSegmenter, ImageSegmenterOptions } from '@mediapipe/tasks-vision';

type Connections = ReadonlyArray<{ start: number; end: number }>;

export interface LoadedFaceLandmarker {
  landmarker: FaceLandmarker;
  /** Yüz dış çizgisinin nokta çiftleri (mavi kontur). */
  ovalConnections: Connections;
  /** Yüz yüzeyini örten üçgen ağı (ince çizgiler, derinliğe göre tonlanır). */
  meshConnections: Connections;
  /** Göz, kaş ve dudak çizgileri. */
  featureConnections: Connections;
  delegate: 'GPU' | 'CPU';
  /**
   * Saç / giysi / aksesuar bölütlemesi (gözlük ve kapalı alın kuralları). Yüklenemezse null:
   * kamera yine çalışır, yalnızca bu iki kural denetlenemez.
   */
  segmenter: ImageSegmenter | null;
}

let pending: Promise<LoadedFaceLandmarker> | null = null;

/**
 * MediaPipe FaceLandmarker'ı ve bölütleyiciyi yalnızca kamera sayfası açıldığında yükler. Kitaplık ayrı bir parça
 * olarak dinamik içe aktarılır; WASM `/mediapipe/wasm/`, model `/mediapipe/face_landmarker.task`
 * adresinden, yani bu sunucudan gelir (CDN yok). Yüklenen örnek oturumlar arasında yeniden kullanılır.
 */
export function loadFaceLandmarker(): Promise<LoadedFaceLandmarker> {
  pending ??= load().catch((error: unknown) => {
    pending = null; // sonraki deneme baştan yüklesin
    throw error;
  });
  return pending;
}

async function load(): Promise<LoadedFaceLandmarker> {
  const vision = await import('@mediapipe/tasks-vision');
  const base = new URL(`${import.meta.env.BASE_URL}mediapipe/`, window.location.href).href;
  const fileset = await vision.FilesetResolver.forVisionTasks(`${base}wasm`);
  const options = (delegate: 'GPU' | 'CPU'): FaceLandmarkerOptions => ({
    baseOptions: { modelAssetPath: `${base}face_landmarker.task`, delegate },
    runningMode: 'VIDEO',
    numFaces: 1,
    // İfade katsayıları: nötr ifade kuralı (gülümseme, açık ağız, kalkık kaş…).
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  let delegate: 'GPU' | 'CPU' = 'GPU';
  let landmarker: FaceLandmarker;
  try {
    landmarker = await vision.FaceLandmarker.createFromOptions(fileset, options('GPU'));
  } catch {
    // WebGL yoksa ya da sürücü desteklemiyorsa işlemci üzerinde çalışır.
    delegate = 'CPU';
    landmarker = await vision.FaceLandmarker.createFromOptions(fileset, options('CPU'));
  }
  const segmenter = await createSegmenter(vision, fileset, base, 'VIDEO');
  const { FACE_LANDMARKS_FACE_OVAL, FACE_LANDMARKS_TESSELATION, FACE_LANDMARKS_CONTOURS } = vision.FaceLandmarker;
  const oval = new Set(FACE_LANDMARKS_FACE_OVAL.map((c) => `${c.start}-${c.end}`));
  return {
    landmarker,
    ovalConnections: FACE_LANDMARKS_FACE_OVAL,
    meshConnections: FACE_LANDMARKS_TESSELATION,
    // Dış çizgi ayrıca kalın çizildiği için özellik çizgilerinden çıkarılır.
    featureConnections: FACE_LANDMARKS_CONTOURS.filter((c) => !oval.has(`${c.start}-${c.end}`)),
    delegate,
    segmenter,
  };
}

type Vision = typeof import('@mediapipe/tasks-vision');

/** Çok sınıflı bölütleyici (GPU, olmazsa CPU). Hiç yüklenemezse null döner. */
export async function createSegmenter(
  vision: Vision,
  fileset: Awaited<ReturnType<Vision['FilesetResolver']['forVisionTasks']>>,
  base: string,
  runningMode: 'VIDEO' | 'IMAGE',
): Promise<ImageSegmenter | null> {
  const options = (delegate: 'GPU' | 'CPU'): ImageSegmenterOptions => ({
    baseOptions: { modelAssetPath: `${base}selfie_multiclass_256x256.tflite`, delegate },
    runningMode,
    outputCategoryMask: true,
    outputConfidenceMasks: false,
  });
  try {
    return await vision.ImageSegmenter.createFromOptions(fileset, options('GPU'));
  } catch {
    try {
      return await vision.ImageSegmenter.createFromOptions(fileset, options('CPU'));
    } catch (error) {
      console.error('[kamera] bölütleme modeli yüklenemedi; gözlük ve alın denetimi kapalı', error);
      return null;
    }
  }
}

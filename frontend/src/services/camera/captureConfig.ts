import { REQUIRED_PHOTO_SLOTS, type PhotoSlot } from '@/contracts';

/** Kamerayla çekilebilen açılar: üç zorunlu açı, iki profil ve alt açı. */
export type GuidedSlot = PhotoSlot;

/**
 * Çekim sırası. Önce zorunlu üç açı; ardından baş hareketinin doğal akışıyla sol profil (sol
 * çaprazdan devam), sağ profil ve alt açı. İsteğe bağlı açılar panelde atlanabilir.
 */
export const GUIDED_ORDER: readonly GuidedSlot[] = ['front', 'right_45', 'left_45', 'left_90', 'right_90', 'base'];

export const isRequiredSlot = (slot: GuidedSlot): boolean => (REQUIRED_PHOTO_SLOTS as readonly GuidedSlot[]).includes(slot);

/**
 * "Kamerayla çek" eşiklerinin tek kaynağı. Açılar derece, süreler milisaniyedir.
 * Sapma (yaw) her zaman kişinin anatomik yönüne göredir: pozitif = kişi kendi sağına döndü.
 */
export const CAPTURE_CONFIG = {
  /** Saniyedeki en fazla analiz sayısı (~12). Kuyruk tutulmaz; geç kalan kare atlanır. */
  analysisFps: 12,
  /** Analiz görüntüsünün uzun kenarı (px). Kaydedilen kare her zaman özgün çözünürlüktedir. */
  analysisLongEdge: 640,

  /** Ön: kameraya göre ±8°. */
  frontMaxYaw: 8,
  /** Çaprazlar: nötr bakıştan 35–55°. */
  diagonalMinYaw: 35,
  diagonalMaxYaw: 55,
  /** Hedef aralıkta kesintisiz kalma süresi. */
  holdMs: 500,

  /**
   * Profil (±90°): MediaPipe yüzü gerçek ~65–70° dönüşte kaybeder (o anda ~50° ölçer), tam profil
   * doğrudan ölçülemez. Bu yüzden ölçülen dönüş `profileArmYaw` değerini geçtikten sonra yüz takipten
   * çıkarsa ve görüntü `profileHoldMs` boyunca sabit kalırsa kare profil olarak çekilir.
   */
  profileArmYaw: 45,
  /** Yüz hâlâ takip ediliyorsa bu ölçülen dönüşte de profil kabul edilir (normal bekleme ile). */
  profileTrackedYaw: 60,
  /** Kurulduktan sonra yüzün bu süre içinde kaybolması gerekir (dönüşün devamı). */
  profileArmWindowMs: 1500,
  /** Yüz bu süreden uzun görünmezse kurulum bozulur; kişi yeniden dönmelidir. */
  profileLostTimeoutMs: 8000,
  profileHoldMs: 700,
  /** Profil beklemesinde ardışık analiz kareleri arasındaki en fazla ortalama gri farkı (0–255). */
  maxStillMotion: 3,
  /** Kurulum anında yüz kutusunun kenara uzaklığı: kenardan çıkan yüz profil sayılmaz. */
  profileEdgeMargin: 0.06,

  /**
   * Basal açı (rinoplasti standardı): baş iyice geride, burun ucu kaş hizasında, iki delik ve columella görünür.
   * MediaPipe ~41°'ye kadar ölçebildiği için alt sınır bu tavana yakın tutulur; sağa/sola dönüş sıkı.
   */
  baseMinPitch: 34,
  baseMaxPitch: 55,
  baseMaxYaw: 8,

  /**
   * Gözlük: göz kutusunda (alına bağlı olmayan) aksesuar pikseli payı. Ölçümde gözlüklü
   * portrelerde 0,034–0,049, gözlüksüzlerde 0 çıktı.
   */
  glassesMinScore: 0.012,
  /**
   * Alın: kaşların üstündeki şeritte saç / şapka payı. Perçem ve şapkada 0,34–0,82, açık alında
   * en çok 0,02 ölçüldü.
   */
  foreheadMaxCover: 0.15,
  /**
   * Nötr ifade: MediaPipe ifade katsayıları (0–1). Eşikler 22 nötr ve 27 ifadeli portrede ölçüldü
   * (nötrde en yüksek → ifadede en düşük): gülümseme (iki yan ortalaması) 0,30 → 0,48; ağız
   * açıklığı 0,06 → 0,19 (alt dudak inişi 0,11 → 0,33); kaş kaldırma iç 0,41 / dış 0,47 → 0,70 / 0,57;
   * kaş çatma 0,29 → 0,61; göz kapama (iki göz birden) 0,26 → 0,50. Dudak büzme, burun kırıştırma
   * ve yanak şişirme nötrde 0,29 / 0 / 0 ölçüldü.
   */
  expression: {
    jawOpen: 0.15,
    mouthLowerDown: 0.3,
    smile: 0.4,
    pucker: 0.5,
    funnel: 0.35,
    browInnerUp: 0.6,
    browOuterUp: 0.5,
    browDown: 0.55,
    eyeBlink: 0.5,
    noseSneer: 0.5,
    cheekPuff: 0.4,
  },
  /** Kural ihlali bu süre kesintisiz görülünce uyarı açılır, bu süre görülmeyince kapanır. */
  blockerOnMs: 350,
  blockerOffMs: 600,

  /** Baş öne/arkaya eğikliği: önde kameraya göre, çaprazlarda nötr bakışa göre. */
  maxPitchFront: 20,
  maxPitchFromNeutral: 15,
  /** Başın yana yatması. */
  maxRoll: 12,

  /** Bu hızların üstünde bekleme sıfırlanır ("Bir an sabit kalın"). */
  maxAngularSpeed: 45, // derece/sn
  maxTranslationSpeed: 0.6, // yüz genişliği/sn

  /** Yüz genişliği / görüntünün kısa kenarı. */
  minFaceSize: 0.18,
  maxFaceSize: 0.85,
  /** Yüz kutusunun görüntü kenarına en yakın mesafesi (normalize). */
  edgeMargin: 0.02,

  /** Netlik: yüz bölgesinin Laplace varyansı. */
  minSharpness: 12,
  /** Son karelerdeki en yüksek netliğin bu oranının altı bulanık sayılır. */
  relativeSharpness: 0.45,
  /** En yüksek netlik değerinin yarı ömrü; ışık değişince eşik kendini toparlar. */
  sharpnessHalfLifeMs: 1500,

  /** Kaydedilen kare. */
  imageType: 'image/jpeg',
  imageQuality: 0.92,
  /** Bir çekimden sonra sonraki adıma geçmeden önceki kısa onay. */
  acceptedPauseMs: 650,

  /** Kamera isteği: önce ön kamera, görüntü özgün çözünürlükte kaydedilir. */
  video: { facingMode: 'user', width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } },
} as const;

export type CaptureConfig = typeof CAPTURE_CONFIG;

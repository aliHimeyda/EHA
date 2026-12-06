import type { ServerPipeline } from '@/services/api/reconstructionApi';
import type {
  CompareMode,
  NoseParameters,
  NoseToolId,
  SourceSlot,
  StandardView,
} from '@/contracts';
import type { AppError, AppErrorCode } from '@/core/errors';
import { Store } from '@/core/store';
import { ZERO_PARAMETERS } from '@/nose';

// ---------------------------------------------------------------- Çekimler

export type SlotStatus = 'empty' | 'preparing' | 'ready' | 'error';

export interface SlotError {
  code: AppErrorCode;
  badge: string;
  message: string;
}

/** Fotoğraf kuralı uyarısı (dosyadan seçilen fotoğrafta gözlük, kapalı alın ya da nötr olmayan ifade). */
export interface SlotWarning {
  kind: 'glasses' | 'forehead' | 'expression';
  title: string;
  message: string;
}

export interface SlotState {
  status: SlotStatus;
  file: File | null;
  previewUrl: string | null;
  error: SlotError | null;
  /** Kural uyarısı; model oluşturmayı engellemez, kartta gösterilir. */
  warning?: SlotWarning | null;
  /** Kural denetimi sürüyor. */
  checking?: boolean;
}

// ---------------------------------------------------------------- Üretim

export type StageId = 'check' | 'geometry' | 'texture' | 'editor';
export type StageStatus = 'pending' | 'active' | 'done';
export type ReconstructionStatus = 'idle' | 'running' | 'failed' | 'ready';

export interface ReconstructionState {
  status: ReconstructionStatus;
  reconstructionId: string | null;
  /** Hız ölçümü: fotoğraflar gönderildiği an */
  startedAt: number | null;
  /** Hız ölçümü: düzenlenebilir model hazır olduğu an */
  finishedAt: number | null;
  stages: Record<StageId, StageStatus>;
  error: AppError | null;
  /** Modeli üreten sunucu hattı; `sample` ise model kişinin fotoğraflarından üretilmemiştir. */
  pipeline: ServerPipeline | null;
}

// ---------------------------------------------------------------- Editör ve görünüm

export interface EditorState {
  parameters: NoseParameters;
  activeTool: NoseToolId;
  /** Geri alma geçmişi: tamamlanmış her hareketten önceki parametre kopyası */
  history: NoseParameters[];
  /** Gerçek rig yoksa true (araçlar geometriyi değiştirmez) */
  placeholderRig: boolean;
}

export interface ViewState {
  /** 'free': kullanıcı modeli elle döndürdü */
  view: StandardView | 'free';
  /** Yakınlaştırma yüzdesi (100 = standart kadraj) */
  zoom: number;
}

export interface CompareState {
  /** null → cihaza göre varsayılan (masaüstü yan yana, mobil perdeli) */
  mode: CompareMode | null;
  /** Perde ayırıcısının yüzde konumu */
  split: number;
}

export interface AppState {
  capture: Record<SourceSlot, SlotState>;
  reconstruction: ReconstructionState;
  editor: EditorState;
  view: ViewState;
  compare: CompareState;
}

export const emptySlot = (): SlotState => ({ status: 'empty', file: null, previewUrl: null, error: null });

export const initialStages = (): Record<StageId, StageStatus> => ({
  check: 'pending',
  geometry: 'pending',
  texture: 'pending',
  editor: 'pending',
});

export const initialEditorState = (): EditorState => ({
  parameters: { ...ZERO_PARAMETERS },
  activeTool: 'tip_projection',
  history: [],
  placeholderRig: false,
});

const initialState: AppState = {
  capture: {
    front: emptySlot(),
    right_45: emptySlot(),
    left_45: emptySlot(),
    right_90: emptySlot(),
    left_90: emptySlot(),
    base: emptySlot(),
    video: emptySlot(),
  },
  reconstruction: {
    status: 'idle',
    reconstructionId: null,
    startedAt: null,
    finishedAt: null,
    stages: initialStages(),
    error: null,
    pipeline: null,
  },
  editor: initialEditorState(),
  view: { view: 'right_90', zoom: 100 },
  compare: { mode: null, split: 50 },
};

export const appStore = new Store<AppState>(initialState);

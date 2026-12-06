import type { CompareMode, NoseParameters, NoseToolId, SourceSlot, StandardView } from '@/contracts';
import { AppError } from '@/core/errors';
import { errorManager } from '@/core/errorManager';
import { prepareImageFile, prepareVideoFile } from '@/services/media';
import { checkPhotoRules, type PhotoRuleIssue } from '@/services/camera/photoCheck';
import { EXPRESSION_COPY } from '@/services/camera/expression';
import { ZERO_PARAMETERS } from '@/nose';
import { appStore, emptySlot, initialEditorState, type SlotState, type SlotWarning } from './appState';
import { cameraBus } from './cameraBus';
import { toolSpec } from './selectors';

// =============================================================== Çekimler

function setSlot(slot: SourceSlot, next: SlotState): void {
  appStore.update('capture', (capture) => {
    const previous = capture[slot];
    if (previous.previewUrl && previous.previewUrl !== next.previewUrl) URL.revokeObjectURL(previous.previewUrl);
    return { ...capture, [slot]: next };
  });
}

const slotRequests = new Map<SourceSlot, number>();

/** Kural ihlalinin kartta gösterilen metni (canlı çekimdeki yönergelerle aynı dil). */
function warningFor(issues: PhotoRuleIssue[]): SlotWarning | null {
  const glasses = issues.find((issue) => issue.kind === 'glasses');
  if (glasses) return { kind: 'glasses', title: 'Gözlük algılandı', message: 'Fotoğraflar gözlüksüz olmalı. Gözlüksüz bir fotoğrafla değiştirin.' };
  const forehead = issues.find((issue) => issue.kind === 'forehead');
  if (forehead && forehead.kind === 'forehead') {
    return {
      kind: 'forehead',
      title: 'Alın kapalı',
      message:
        forehead.cover === 'object'
          ? 'Şapka ya da bant alnı kapatıyor. Alnın açık olduğu bir fotoğraf seçin.'
          : 'Saç alnı kapatıyor. Saçın geriye alındığı, alnın açık olduğu bir fotoğraf seçin.',
    };
  }
  const expression = issues.find((issue) => issue.kind === 'expression');
  if (expression && expression.kind === 'expression') {
    return { kind: 'expression', title: 'Nötr ifade gerekli', message: EXPRESSION_COPY[expression.expression].file };
  }
  return null;
}

export const captureActions = {
  /**
   * Seçilen dosyayı doğrular, gerekirse dönüştürür ve alana yerleştirir. Fotoğraflarda gözlük,
   * kapalı alın ve nötr ifade kuralı cihazda denetlenir; kamerayla çekilen kareler (`verified`) çekim sırasında
   * denetlendiği için yeniden denetlenmez.
   */
  async selectFile(slot: SourceSlot, file: File, options: { verified?: boolean } = {}): Promise<void> {
    const request = (slotRequests.get(slot) ?? 0) + 1;
    slotRequests.set(slot, request);
    setSlot(slot, { ...appStore.get().capture[slot], status: 'preparing', error: null });

    try {
      const prepared = slot === 'video' ? prepareVideoFile(file) : await prepareImageFile(file);
      if (slotRequests.get(slot) !== request) return; // bu arada başka dosya seçildi
      const check = slot !== 'video' && !options.verified;
      setSlot(slot, {
        status: 'ready',
        file: prepared,
        previewUrl: slot === 'video' ? null : URL.createObjectURL(prepared),
        error: null,
        warning: null,
        checking: check,
      });
      if (check) {
        const issues = await checkPhotoRules(prepared, slot);
        if (slotRequests.get(slot) !== request) return;
        const current = appStore.get().capture[slot];
        if (current.file === prepared) setSlot(slot, { ...current, checking: false, warning: warningFor(issues) });
      }
    } catch (error) {
      if (slotRequests.get(slot) !== request) return;
      const appError = errorManager.report(error, { context: `capture.${slot}`, toast: false });
      if (appError) captureActions.setFieldError(slot, appError);
    }
  },

  clear(slot: SourceSlot): void {
    slotRequests.set(slot, (slotRequests.get(slot) ?? 0) + 1);
    setSlot(slot, emptySlot());
  },

  /** Sunucunun veya istemcinin bir alana ait hatasını o alanın kartında gösterir. */
  setFieldError(slot: SourceSlot, error: AppError): void {
    const current = appStore.get().capture[slot];
    setSlot(slot, {
      ...current,
      status: 'error',
      error: { code: error.code, badge: error.badge, message: error.message },
    });
  },
};

// =============================================================== Editör

let gestureSnapshot: NoseParameters | null = null;

const sameParameters = (a: NoseParameters, b: NoseParameters): boolean =>
  (Object.keys(a) as NoseToolId[]).every((key) => a[key] === b[key]);

function pushHistory(snapshot: NoseParameters): void {
  appStore.update('editor', (editor) => ({ ...editor, history: [...editor.history, { ...snapshot }].slice(-100) }));
}

export const editorActions = {
  /** Kaydırıcı sürüklemesi başladı: ara kareler tek geçmiş kaydı olur. */
  beginGesture(): void {
    gestureSnapshot ??= { ...appStore.get().editor.parameters };
  },

  endGesture(): void {
    const snapshot = gestureSnapshot;
    gestureSnapshot = null;
    if (snapshot && !sameParameters(snapshot, appStore.get().editor.parameters)) pushHistory(snapshot);
  },

  setParameter(tool: NoseToolId, rawValue: number): void {
    const spec = toolSpec(tool);
    if (!Number.isFinite(rawValue)) return;
    const value = Math.round(Math.min(spec.max, Math.max(spec.min, rawValue)) * 100) / 100;
    const before = appStore.get().editor.parameters;
    if (before[tool] === value) return;
    if (!gestureSnapshot) pushHistory(before); // tek adımlı değişiklik (klavye vb.)
    appStore.update('editor', (editor) => ({ ...editor, parameters: { ...editor.parameters, [tool]: value } }));
  },

  /**
   * Etkin aracı değiştirir. Kamera bilerek oynatılmaz: kullanıcı modeli hangi açıda bıraktıysa
   * düzenleme o açıda sürer (değişen bölge modelde kırmızı ağla gösterilir).
   */
  selectTool(tool: NoseToolId): void {
    if (appStore.get().editor.activeTool === tool) return;
    appStore.update('editor', (editor) => ({ ...editor, activeTool: tool }));
  },

  undo(): void {
    const { history } = appStore.get().editor;
    const previous = history[history.length - 1];
    if (!previous) return;
    gestureSnapshot = null;
    appStore.update('editor', (editor) => ({
      ...editor,
      parameters: { ...previous },
      history: editor.history.slice(0, -1),
    }));
  },

  resetAll(): void {
    const { parameters } = appStore.get().editor;
    if (sameParameters(parameters, ZERO_PARAMETERS)) return;
    gestureSnapshot = null;
    pushHistory(parameters);
    appStore.update('editor', (editor) => ({ ...editor, parameters: { ...ZERO_PARAMETERS } }));
  },

  /** Yeni kişi için temiz editör durumu. */
  resetSession(placeholderRig: boolean): void {
    gestureSnapshot = null;
    appStore.set((s) => ({
      ...s,
      editor: { ...initialEditorState(), placeholderRig },
      view: { view: toolSpec(initialEditorState().activeTool).defaultView, zoom: 100 },
      compare: { mode: null, split: 50 },
    }));
  },
};

// =============================================================== Kamera

export const ZOOM_MIN = 60;
export const ZOOM_MAX = 200;
export const ZOOM_STEP = 15;

const clampZoom = (zoom: number): number => Math.round(Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, zoom)));

export const viewActions = {
  setView(view: StandardView, animate = true): void {
    appStore.update('view', (v) => ({ ...v, view }));
    cameraBus.emit({ type: 'view', view, animate });
  },

  zoomBy(delta: number): void {
    const zoom = clampZoom(appStore.get().view.zoom + delta);
    appStore.update('view', (v) => ({ ...v, zoom }));
    cameraBus.emit({ type: 'zoom', zoom });
  },

  /** Kadrajı sıfırla: geçerli standart görünüm, %100. */
  frame(): void {
    appStore.update('view', (v) => ({ ...v, zoom: 100 }));
    cameraBus.emit({ type: 'frame' });
  },

  /** Sahne kullanıcı tarafından döndürüldü / yakınlaştırıldı. */
  reportUserCamera(zoom: number, rotated: boolean): void {
    appStore.update('view', (v) => {
      const next = { view: rotated ? ('free' as const) : v.view, zoom: clampZoom(zoom) };
      return next.view === v.view && next.zoom === v.zoom ? v : next;
    });
  },
};

// =============================================================== Karşılaştırma

export const compareActions = {
  setMode(mode: CompareMode): void {
    appStore.update('compare', (c) => (c.mode === mode ? c : { ...c, mode }));
  },
  setSplit(split: number): void {
    const value = Math.min(95, Math.max(5, split));
    appStore.update('compare', (c) => (c.split === value ? c : { ...c, split: value }));
  },
};

import type { CaptureFiles } from '@/contracts';
import { router } from '@/app/router';
import { errorManager } from '@/core/errorManager';
import { isAbortError } from '@/core/errors';
import { HeadModelSession } from '@/model/headModelSession';
import { sessionManager } from '@/model/sessionManager';
import { captureActions, editorActions } from '@/state/actions';
import { appStore, initialStages, type ReconstructionState, type StageId, type StageStatus } from '@/state/appState';
import { canStartReconstruction } from '@/state/selectors';
import { requestReconstructionWithProgress, type ReconstructionPhase } from './api/reconstructionApi';
import { config } from '@/config';

let controller: AbortController | null = null;

/** Demo modunda "Editör hazırlanıyor" aşamasının en kısa görünme süresi (ms). */
const DEMO_EDITOR_STAGE_MS = 1400;

const setReconstruction = (patch: Partial<ReconstructionState>) =>
  appStore.update('reconstruction', (r) => ({ ...r, ...patch }));

const setStages = (stages: Partial<Record<StageId, StageStatus>>) =>
  appStore.update('reconstruction', (r) => ({ ...r, stages: { ...r.stages, ...stages } }));

const PHASE_STAGES: Record<ReconstructionPhase, Partial<Record<StageId, StageStatus>>> = {
  uploading: { check: 'active' },
  processing: { check: 'done', geometry: 'active' },
  downloading: { check: 'done', geometry: 'done', texture: 'active' },
};

function buildCaptureFiles(): CaptureFiles {
  const { capture } = appStore.get();
  const file = (slot: keyof CaptureFiles) => (capture[slot].status === 'ready' ? capture[slot].file ?? undefined : undefined);
  return {
    front: file('front')!,
    right_45: file('right_45')!,
    left_45: file('left_45')!,
    right_90: file('right_90'),
    left_90: file('left_90'),
    video: config.enableVideo ? file('video') : undefined,
  };
}

/**
 * Fotoğrafları gönderir, GLB'yi açar, burun editörünü kurar ve editöre geçer.
 * Hız ölçümü (F18) fotoğrafların gönderildiği andan editörün hazır olduğu ana kadardır.
 */
export async function startReconstruction(): Promise<void> {
  if (!canStartReconstruction(appStore.get())) return;

  controller?.abort();
  const current = new AbortController();
  controller = current;
  sessionManager.set(null);

  const files = buildCaptureFiles();
  setReconstruction({
    status: 'running',
    reconstructionId: null,
    startedAt: performance.now(),
    finishedAt: null,
    stages: { ...initialStages(), check: 'active' },
    error: null,
  });
  router.navigate('/processing');

  try {
    const result = await requestReconstructionWithProgress(files, {
      signal: current.signal,
      onPhase: (phase) => {
        if (controller === current) setStages(PHASE_STAGES[phase]);
      },
    });
    if (controller !== current) return;
    setStages({ check: 'done', geometry: 'done', texture: 'done', editor: 'active' });
    setReconstruction({ reconstructionId: result.reconstructionId });

    // Demo modunda son aşama (editör hazırlanıyor) da kısa bir süre görünür kalır.
    const [session] = await Promise.all([
      HeadModelSession.create(result),
      result.source === 'sample' ? new Promise<void>((resolve) => setTimeout(resolve, DEMO_EDITOR_STAGE_MS)) : null,
    ]);
    if (controller !== current) {
      session.dispose();
      return;
    }
    sessionManager.set(session);
    editorActions.resetSession(session.placeholderRig);
    setReconstruction({
      status: 'ready',
      reconstructionId: session.reconstructionId,
      finishedAt: performance.now(),
      stages: { check: 'done', geometry: 'done', texture: 'done', editor: 'done' },
    });
    controller = null;
    router.navigate('/editor', { replace: true });
  } catch (error) {
    if (controller !== current || isAbortError(error)) return;
    controller = null;
    const appError = errorManager.report(error, { context: 'reconstruction', toast: false });
    if (!appError) return;
    if (appError.field) captureActions.setFieldError(appError.field, appError);
    setReconstruction({ status: 'failed', error: appError, finishedAt: performance.now() });
  }
}

/** Kullanıcı fotoğraflara döndü: istek iptal edilir, yüklenen fotoğraflar korunur. */
export function cancelReconstruction(): void {
  controller?.abort();
  controller = null;
  const { status } = appStore.get().reconstruction;
  if (status === 'running' || status === 'failed') {
    setReconstruction({ status: sessionManager.current ? 'ready' : 'idle', stages: initialStages(), error: null });
  }
}


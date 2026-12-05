import type { SourceSlot } from '@/contracts';
import { REQUIRED_PHOTO_SLOTS } from '@/contracts';
import { config } from '@/config';
import { AppError } from '@/core/errors';
import { errorManager } from '@/core/errorManager';
import { IMAGE_ACCEPT, VIDEO_ACCEPT, pickFile } from '@/services/media';
import { captureActions } from '@/state/actions';

/** Dosya seçtirir ve alana yerleştirir. `camera`: telefonda doğrudan kamerayı açar. */
export async function chooseFile(slot: SourceSlot, source: 'any' | 'camera' | 'gallery' = 'any'): Promise<void> {
  const file = await pickFile({
    accept: slot === 'video' ? VIDEO_ACCEPT : IMAGE_ACCEPT,
    capture: source === 'camera' ? 'environment' : undefined,
  });
  if (file) await captureActions.selectFile(slot, file);
}

export function dropFile(slot: SourceSlot, event: DragEvent): void {
  event.preventDefault();
  const file = event.dataTransfer?.files?.[0];
  if (file) void captureActions.selectFile(slot, file);
}

/** "Örnek fotoğrafları doldur": public/samples/{front,right_45,left_45}.jpg */
export async function fillSamplePhotos(): Promise<void> {
  const missing: string[] = [];
  await Promise.all(
    REQUIRED_PHOTO_SLOTS.map(async (slot) => {
      const url = `${config.samplePhotosBase}${slot}.jpg`;
      try {
        const response = await fetch(url);
        const type = response.headers.get('content-type') ?? '';
        if (!response.ok || !type.startsWith('image/')) throw new Error(String(response.status));
        const blob = await response.blob();
        await captureActions.selectFile(slot, new File([blob], `${slot}.jpg`, { type: blob.type || 'image/jpeg' }));
      } catch {
        missing.push(url);
      }
    }),
  );
  if (missing.length) {
    errorManager.report(
      new AppError({ code: 'SAMPLE_NOT_FOUND', message: `Örnek fotoğraf bulunamadı: ${missing.join(', ')}` }),
      { context: 'samples' },
    );
  }
}

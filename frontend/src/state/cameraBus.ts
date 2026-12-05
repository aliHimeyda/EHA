import type { StandardView } from '@/contracts';

export type CameraCommand =
  | { type: 'view'; view: StandardView; animate: boolean }
  | { type: 'zoom'; zoom: number }
  | { type: 'frame' };

type Listener = (command: CameraCommand) => void;

/**
 * Kamera komutları sahnedeki tüm görünümlere aynı anda gider.
 * Karşılaştırmada öncesi/sonrası aynı kamerayı bu sayede paylaşır.
 */
class CameraBus {
  private readonly listeners = new Set<Listener>();

  emit(command: CameraCommand): void {
    for (const listener of [...this.listeners]) listener(command);
  }

  subscribe(listener: Listener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }
}

export const cameraBus = new CameraBus();

import { appStore } from '@/state/appState';
import type { HeadModelSession } from './headModelSession';

type SessionListener = (session: HeadModelSession | null) => void;

/** Ekranlar arasında paylaşılan tek model oturumu (GLB baytları ve Three.js nesneleri store dışında tutulur). */
class SessionManager {
  private session: HeadModelSession | null = null;
  private readonly listeners = new Set<SessionListener>();

  get current(): HeadModelSession | null {
    return this.session;
  }

  set(session: HeadModelSession | null): void {
    if (this.session === session) return;
    this.session?.dispose();
    this.session = session;
    for (const listener of [...this.listeners]) listener(session);
  }

  onChange(listener: SessionListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /** Kaydırıcı değerleri değişince düzenlenen yüzeyi yeniden hesaplatır (API çağrısı yok). */
  bindToStore(): void {
    appStore.select(
      (s) => s.editor.parameters,
      (parameters) => this.session?.scheduleApply(parameters),
      { immediate: false },
    );
  }
}

export const sessionManager = new SessionManager();

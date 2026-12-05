import { Store } from './store';

export type ToastKind = 'info' | 'success' | 'warning' | 'error';

export interface Toast {
  id: number;
  kind: ToastKind;
  message: string;
}

class ToastManager {
  readonly store = new Store<{ toasts: Toast[] }>({ toasts: [] });
  private nextId = 1;

  show(kind: ToastKind, message: string, durationMs = kind === 'error' ? 6000 : 3500): number {
    const id = this.nextId++;
    const toasts = this.store.get().toasts.filter((t) => t.message !== message).slice(-2);
    this.store.set({ toasts: [...toasts, { id, kind, message }] });
    if (durationMs > 0) window.setTimeout(() => this.dismiss(id), durationMs);
    return id;
  }

  dismiss(id: number): void {
    this.store.set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));
  }
}

export const toastManager = new ToastManager();

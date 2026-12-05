import { Store } from './store';

export type LayoutMode = 'mobile' | 'desktop';

/** Mobil tasarımlar (≤ md) için tek bir kırılma noktası: Tailwind `md` = 768px. */
const MOBILE_QUERY = '(max-width: 767.98px)';

class BreakpointManager {
  private readonly query = window.matchMedia(MOBILE_QUERY);
  readonly store = new Store<{ mode: LayoutMode }>({ mode: this.query.matches ? 'mobile' : 'desktop' });

  constructor() {
    this.query.addEventListener('change', (event) => {
      this.store.set({ mode: event.matches ? 'mobile' : 'desktop' });
    });
  }

  get mode(): LayoutMode {
    return this.store.get().mode;
  }

  get isMobile(): boolean {
    return this.mode === 'mobile';
  }

  onChange(listener: (mode: LayoutMode) => void): () => void {
    return this.store.select((s) => s.mode, (mode, previous) => {
      if (previous !== undefined) listener(mode);
    });
  }
}

export const breakpoints = new BreakpointManager();

export const prefersReducedMotion = (): boolean =>
  window.matchMedia('(prefers-reduced-motion: reduce)').matches;

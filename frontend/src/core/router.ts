import type { Component } from './component';

export type RoutePath = '/upload' | '/camera' | '/processing' | '/editor' | '/compare';

export interface RouteDefinition {
  path: RoutePath;
  title: string;
  create: () => Component<any>;
  /** true → gir; RoutePath → oraya yönlendir. */
  guard?: () => true | RoutePath;
}

type RouteListener = (path: RoutePath) => void;

/**
 * Hash tabanlı yönlendirici. Hash kullanmamızın nedeni: telefon aynı yerel ağdan
 * statik sunucuya bağlandığında sunucu tarafında yönlendirme ayarı gerekmemesi.
 */
export class Router {
  private readonly routes = new Map<RoutePath, RouteDefinition>();
  private current: { path: RoutePath; page: Component<any> } | null = null;
  private readonly listeners = new Set<RouteListener>();
  private outlet: HTMLElement | null = null;

  constructor(
    private readonly fallback: RoutePath,
    private readonly appTitle: string,
  ) {}

  register(...definitions: RouteDefinition[]): this {
    for (const d of definitions) this.routes.set(d.path, d);
    return this;
  }

  start(outlet: HTMLElement): void {
    this.outlet = outlet;
    window.addEventListener('hashchange', () => this.resolve());
    this.resolve();
  }

  get currentPath(): RoutePath | null {
    return this.current?.path ?? null;
  }

  navigate(path: RoutePath, options: { replace?: boolean } = {}): void {
    const hash = `#${path}`;
    if (location.hash === hash) {
      this.resolve();
      return;
    }
    if (options.replace) {
      history.replaceState(null, '', hash);
      this.resolve();
    } else {
      location.hash = hash; // hashchange → resolve
    }
  }

  /** Görünüm (mobil/masaüstü) değiştiğinde geçerli sayfayı yeniden kurar; durum store'da kalır. */
  refresh(): void {
    if (this.current) this.mount(this.current.path, true);
  }

  canEnter(path: RoutePath): boolean {
    const definition = this.routes.get(path);
    return !definition?.guard || definition.guard() === true;
  }

  onChange(listener: RouteListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private resolve(): void {
    const raw = location.hash.replace(/^#/, '').split('?')[0] || this.fallback;
    const path = (this.routes.has(raw as RoutePath) ? raw : this.fallback) as RoutePath;
    if (path !== raw) {
      history.replaceState(null, '', `#${path}`);
    }
    this.mount(path, false);
  }

  private mount(path: RoutePath, force: boolean, depth = 0): void {
    const definition = this.routes.get(path);
    if (!definition || !this.outlet) return;

    const verdict = definition.guard?.() ?? true;
    if (verdict !== true) {
      if (depth > 4) throw new Error(`Yönlendirme döngüsü: ${path}`);
      history.replaceState(null, '', `#${verdict}`);
      this.mount(verdict, force, depth + 1);
      return;
    }

    if (!force && this.current?.path === path) return;

    this.current?.page.destroy();
    const page = definition.create();
    this.current = { path, page };
    document.title = `${definition.title} — ${this.appTitle}`;
    page.mount(this.outlet);
    // Yalnızca opaklık: transform, sayfadaki sabit (fixed) alt çubukların konumunu bozardı.
    page.element.classList.add('animate-fade-in');
    window.scrollTo(0, 0);
    for (const listener of [...this.listeners]) listener(path);
  }
}

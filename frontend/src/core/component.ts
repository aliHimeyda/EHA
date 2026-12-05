/**
 * Bileşen yaşam döngüsü: render → (DOM'a takılınca) onAttach → destroy.
 * Abonelikler `own()` ile kaydedilir ve destroy sırasında otomatik bırakılır.
 */
export type Disposer = () => void;

export abstract class Component<P = void> {
  private _el: HTMLElement | null = null;
  private readonly disposers: Disposer[] = [];
  private readonly children = new Set<Component<any>>();
  private attached = false;
  private destroyed = false;

  constructor(protected readonly props: P) {}

  protected abstract render(): HTMLElement;

  /** DOM'a takıldıktan sonra (ölçü gerektiren işler, WebGL vb.). */
  protected onAttach(): void {}

  protected onDestroy(): void {}

  get element(): HTMLElement {
    this._el ??= this.render();
    return this._el;
  }

  get isDestroyed(): boolean {
    return this.destroyed;
  }

  get isAttached(): boolean {
    return this.attached;
  }

  mount(parent: Element, before: Node | null = null): this {
    parent.insertBefore(this.element, before);
    this.notifyAttached();
    return this;
  }

  /** Render içinde oluşturulan alt bileşeni kaydeder; üst bileşen takılınca alt da takılır. */
  protected child<C extends Component<any>>(component: C): C {
    this.children.add(component);
    if (this.attached) queueMicrotask(() => component.notifyAttached());
    return component;
  }

  /** Alt bileşeni hemen bir kapsayıcıya yerleştirir. */
  protected mountChild<C extends Component<any>>(component: C, container: Element): C {
    this.children.add(component);
    container.appendChild(component.element);
    if (this.attached) component.notifyAttached();
    return component;
  }

  protected removeChild(component: Component<any> | null | undefined): void {
    if (!component) return;
    this.children.delete(component);
    component.destroy();
  }

  protected own(disposer: Disposer): void {
    if (this.destroyed) disposer();
    else this.disposers.push(disposer);
  }

  protected listen<K extends keyof WindowEventMap>(
    target: Window,
    type: K,
    handler: (event: WindowEventMap[K]) => void,
    options?: AddEventListenerOptions,
  ): void;
  protected listen<K extends keyof DocumentEventMap>(
    target: Document,
    type: K,
    handler: (event: DocumentEventMap[K]) => void,
    options?: AddEventListenerOptions,
  ): void;
  protected listen<K extends keyof HTMLElementEventMap>(
    target: HTMLElement,
    type: K,
    handler: (event: HTMLElementEventMap[K]) => void,
    options?: AddEventListenerOptions,
  ): void;
  protected listen(
    target: EventTarget,
    type: string,
    handler: (event: any) => void,
    options?: AddEventListenerOptions,
  ): void {
    target.addEventListener(type, handler, options);
    this.own(() => target.removeEventListener(type, handler, options));
  }

  private notifyAttached(): void {
    if (this.attached || this.destroyed) return;
    this.attached = true;
    this.onAttach();
    for (const c of this.children) c.notifyAttached();
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const c of this.children) c.destroy();
    this.children.clear();
    while (this.disposers.length) {
      try {
        this.disposers.pop()!();
      } catch (error) {
        console.error(error);
      }
    }
    this.onDestroy();
    this._el?.remove();
  }
}

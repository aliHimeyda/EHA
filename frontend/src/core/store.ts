/** Değişmez (immutable) güncellemeli küçük gözlemlenebilir depo. */
export type Listener<S> = (state: S, previous: S) => void;

export class Store<S extends object> {
  private state: S;
  private readonly listeners = new Set<Listener<S>>();

  constructor(initial: S) {
    this.state = initial;
  }

  get(): S {
    return this.state;
  }

  set(next: S | ((state: S) => S)): void {
    const previous = this.state;
    const value = typeof next === 'function' ? (next as (s: S) => S)(previous) : next;
    if (value === previous) return;
    this.state = value;
    for (const listener of [...this.listeners]) listener(value, previous);
  }

  /** Tek bir üst düzey dilimi günceller. */
  update<K extends keyof S>(key: K, updater: (slice: S[K]) => S[K]): void {
    this.set((s) => {
      const nextSlice = updater(s[key]);
      return nextSlice === s[key] ? s : { ...s, [key]: nextSlice };
    });
  }

  subscribe(listener: Listener<S>): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /** Seçilen değer değiştiğinde çağrılır; varsayılan olarak hemen bir kez de çalışır. */
  select<T>(
    selector: (state: S) => T,
    listener: (value: T, previous: T | undefined) => void,
    options: { equals?: (a: T, b: T) => boolean; immediate?: boolean } = {},
  ): () => void {
    const equals = options.equals ?? Object.is;
    let current = selector(this.state);
    if (options.immediate !== false) listener(current, undefined);
    return this.subscribe((state) => {
      const next = selector(state);
      if (equals(next, current)) return;
      const previous = current;
      current = next;
      listener(next, previous);
    });
  }
}

export function shallowEqual<T>(a: T, b: T): boolean {
  if (Object.is(a, b)) return true;
  if (typeof a !== 'object' || typeof b !== 'object' || !a || !b) return false;
  const ka = Object.keys(a) as (keyof T)[];
  const kb = Object.keys(b) as (keyof T)[];
  if (ka.length !== kb.length) return false;
  return ka.every((k) => Object.is(a[k], b[k]));
}

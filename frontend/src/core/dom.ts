/**
 * Küçük, tipli DOM yardımcıları. innerHTML kullanılmaz; kullanıcı ve sunucu metinleri
 * daima textContent olarak eklenir.
 */

export type Child = Node | string | number | null | undefined | false | readonly Child[];

type EventHandlers = {
  [K in keyof HTMLElementEventMap as `on${Capitalize<K>}`]?: (event: HTMLElementEventMap[K]) => void;
};

export type Attrs = EventHandlers & {
  class?: string;
  style?: Partial<CSSStyleDeclaration> | string;
  dataset?: Record<string, string | undefined>;
  [attribute: string]: unknown;
};

const BOOLEAN_PROPS = new Set(['disabled', 'hidden', 'checked', 'open', 'multiple', 'selected', 'required']);
const VALUE_PROPS = new Set(['value', 'min', 'max', 'step']);

function applyAttrs(el: Element, attrs: Attrs | null | undefined): void {
  if (!attrs) return;
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) {
      if (BOOLEAN_PROPS.has(key)) (el as unknown as Record<string, boolean>)[key] = false;
      continue;
    }
    if (key === 'class') {
      el.setAttribute('class', String(value));
    } else if (key === 'style') {
      if (typeof value === 'string') el.setAttribute('style', value);
      else Object.assign((el as HTMLElement).style, value);
    } else if (key === 'dataset') {
      for (const [dk, dv] of Object.entries(value as Record<string, string | undefined>)) {
        if (dv !== undefined) (el as HTMLElement).dataset[dk] = dv;
      }
    } else if (key.startsWith('on') && typeof value === 'function') {
      const type = key.slice(2).replace(/^[A-Z]/, (c) => c.toLowerCase());
      el.addEventListener(type, value as EventListener);
    } else if (BOOLEAN_PROPS.has(key)) {
      (el as unknown as Record<string, boolean>)[key] = Boolean(value);
    } else if (VALUE_PROPS.has(key) && el instanceof HTMLInputElement) {
      el.setAttribute(key, String(value));
      if (key === 'value') el.value = String(value);
    } else if (value === true) {
      el.setAttribute(key, '');
    } else {
      el.setAttribute(key, String(value));
    }
  }
}

function appendChildren(el: Node, children: readonly Child[]): void {
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    if (Array.isArray(child)) appendChildren(el, child);
    else if (child instanceof Node) el.appendChild(child);
    else el.appendChild(document.createTextNode(String(child)));
  }
}

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs?: Attrs | null,
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  applyAttrs(el, attrs);
  appendChildren(el, children);
  return el;
}

const SVG_NS = 'http://www.w3.org/2000/svg';

export function svg<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs?: Record<string, string | number | undefined> | null,
  ...children: Child[]
): SVGElementTagNameMap[K] {
  const el = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const [key, value] of Object.entries(attrs)) {
      if (value !== undefined) el.setAttribute(key, String(value));
    }
  }
  appendChildren(el, children);
  return el;
}

/** Material Symbols ikonu; her zaman dekoratiftir (aria-hidden). */
export function icon(name: string, className = 'text-title-md'): HTMLSpanElement {
  return h('span', { class: `material-symbols-outlined ${className}`.trim(), 'aria-hidden': 'true' }, name);
}

export function replaceContent(el: Element, ...children: Child[]): void {
  el.replaceChildren();
  appendChildren(el, children);
}

export function setClass(el: Element, className: string): void {
  if (el.getAttribute('class') !== className) el.setAttribute('class', className);
}

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(' ');
}

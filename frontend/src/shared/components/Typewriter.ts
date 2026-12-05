import { prefersReducedMotion } from '@/core/breakpoint';
import { h } from '@/core/dom';

export interface TypewriterOptions {
  /** Saniyedeki karakter. */
  cps?: number;
  /** Yazarken sonda yanıp sönen imleç. */
  caret?: boolean;
}

/**
 * Metni harf harf yazar. Aynı metin yeniden verilirse hiçbir şey yapmaz; yeni metin gelirse
 * baştan yazar. Ekran okuyucular için ayrı bir canlı bölge kullanılmalıdır: bu öğe `aria-hidden`.
 * Az hareket tercihinde metin hemen görünür.
 */
export class Typewriter {
  private text = '';
  private shown = 0;
  private frame = 0;
  private last = 0;
  private readonly node = document.createTextNode('');
  private readonly caret: HTMLElement | null;
  private readonly cps: number;

  constructor(
    readonly element: HTMLElement,
    options: TypewriterOptions = {},
  ) {
    this.cps = options.cps ?? 42;
    this.caret = options.caret ? h('span', { class: 'tw-caret', 'aria-hidden': 'true' }) : null;
    element.setAttribute('aria-hidden', 'true');
    element.append(this.node);
    if (this.caret) element.append(this.caret);
  }

  get value(): string {
    return this.text;
  }

  set(text: string, options: { instant?: boolean } = {}): void {
    if (text === this.text) return;
    cancelAnimationFrame(this.frame);
    this.text = text;
    this.shown = 0;
    if (options.instant || !text || prefersReducedMotion()) {
      this.render(text.length);
      return;
    }
    this.caret?.removeAttribute('data-done');
    this.last = performance.now();
    this.render(0);
    this.frame = requestAnimationFrame(this.step);
  }

  stop(): void {
    cancelAnimationFrame(this.frame);
  }

  private readonly step = (now: number): void => {
    const dt = Math.min(100, now - this.last);
    this.last = now;
    this.shown = Math.min(this.text.length, this.shown + (dt / 1000) * this.cps);
    this.render(Math.floor(this.shown));
    if (this.shown < this.text.length) this.frame = requestAnimationFrame(this.step);
  };

  private render(count: number): void {
    this.node.data = this.text.slice(0, count);
    if (this.caret) {
      if (count >= this.text.length) this.caret.setAttribute('data-done', '');
      else this.caret.removeAttribute('data-done');
    }
  }
}

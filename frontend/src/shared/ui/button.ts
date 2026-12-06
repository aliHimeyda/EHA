import { h, icon, setClass, cx, type Attrs } from '@/core/dom';

export type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'accent' | 'stage';

export interface ButtonOptions {
  variant: ButtonVariant;
  label?: string;
  icon?: string;
  /** İkon rengi/boyu (ör. 'text-title-md text-light-primary') */
  iconClass?: string;
  labelClass?: string;
  /** Boyut ve yerleşim sınıfları (ör. 'px-3 py-1.5') */
  className?: string;
  /** İkon etikettten sonra gelsin mi? */
  iconTrailing?: boolean;
  disabled?: boolean;
  ariaLabel?: string;
  href?: string;
  onClick?: (event: MouseEvent) => void;
  attrs?: Attrs;
}

const BASE =
  'group/btn relative overflow-hidden isolate inline-flex items-center justify-center gap-1.5 rounded select-none whitespace-nowrap transition-[background-color,border-color,color,box-shadow,transform] duration-state-change ease-out';

/** Basılınca 1px iner: tıklamanın alındığı hissedilir. */
const PRESS = 'active:translate-y-px';

const VARIANT: Record<ButtonVariant, string> = {
  primary: `btn-sheen bg-light-primary text-light-on-primary shadow-btn hover:bg-light-primary-container hover:shadow-btn-hover hover:-translate-y-px ${PRESS}`,
  /** Gece stüdyosunda ikincil eylem: ince çizgili, yarı saydam yüzey (3B sahnenin üstünde de okunur). */
  stage: `bg-white/[0.05] text-studio-text ring-1 ring-inset ring-white/[0.1] backdrop-blur-md hover:bg-white/[0.09] hover:ring-white/[0.18] ${PRESS}`,
  /** Koyu 3B sahne üzerindeki ana eylem */
  accent: `btn-sheen bg-stage-accent text-stage-ink font-semibold shadow-float hover:bg-[#95D6E2] hover:-translate-y-px ${PRESS}`,
  secondary: `bg-light-surface text-light-on-surface border border-light-outline-variant shadow-card hover:border-light-outline hover:bg-light-surface-container-low ${PRESS}`,
  ghost: `text-light-on-surface-variant hover:bg-light-surface-container hover:text-light-on-surface ${PRESS}`,
};

/** Devre dışı birincil eylem: dolgu kalkar, yerini sakin bir yüzey alır. */
const DISABLED_PRIMARY =
  'cursor-not-allowed bg-light-surface-container-high text-light-on-surface-variant/80 border border-light-outline-variant';
const DISABLED_OTHER = 'cursor-not-allowed opacity-50';

const optionsByElement = new WeakMap<HTMLElement, ButtonOptions>();

function classFor(options: ButtonOptions): string {
  const disabled = options.disabled
    ? options.variant === 'primary'
      ? DISABLED_PRIMARY
      : cx(VARIANT[options.variant].replace(/(hover|active):\S+/g, ''), DISABLED_OTHER)
    : VARIANT[options.variant];
  return cx(BASE, disabled, options.className);
}

/** Basılan noktadan yayılan dalga: tıklamanın nereye düştüğü görülür. */
function ripple(el: HTMLElement, event: PointerEvent): void {
  const rect = el.getBoundingClientRect();
  const size = Math.max(rect.width, rect.height) * 2.2;
  const wave = h('span', {
    class: 'btn-ripple',
    'aria-hidden': 'true',
    style: { width: `${size}px`, height: `${size}px`, left: `${event.clientX - rect.left}px`, top: `${event.clientY - rect.top}px` },
  });
  el.appendChild(wave);
  wave.addEventListener('animationend', () => wave.remove(), { once: true });
  window.setTimeout(() => wave.remove(), 800);
}

function contentFor(options: ButtonOptions): Node[] {
  const nodes: Node[] = [];
  // Sondaki ok simgesi, üzerine gelince ilerleme yönünde kayar.
  const nudge = options.iconTrailing ? ' transition-transform duration-state-change group-hover/btn:translate-x-0.5' : '';
  const iconNode = options.icon ? icon(options.icon, (options.iconClass ?? 'text-title-md') + nudge) : null;
  const labelNode = options.label
    ? h('span', { class: options.labelClass ?? 'font-label text-label-lg' }, options.label)
    : null;
  if (iconNode && !options.iconTrailing) nodes.push(iconNode);
  if (labelNode) nodes.push(labelNode);
  if (iconNode && options.iconTrailing) nodes.push(iconNode);
  return nodes;
}

/** Tasarım sistemindeki düğme. `href` verilirse bağlantı olarak oluşturulur. */
export function button(options: ButtonOptions): HTMLButtonElement | HTMLAnchorElement {
  const el = options.href
    ? h('a', { href: options.href, ...options.attrs })
    : h('button', { type: 'button', ...options.attrs });
  if (options.onClick) {
    el.addEventListener('click', (event) => {
      if (optionsByElement.get(el)?.disabled) {
        event.preventDefault();
        return;
      }
      options.onClick!(event as MouseEvent);
    });
  }
  el.addEventListener('pointerdown', (event) => {
    if (!optionsByElement.get(el)?.disabled) ripple(el, event as PointerEvent);
  });
  optionsByElement.set(el, options);
  applyButton(el, options);
  return el;
}

/** Düğmenin durumunu veya etiketini sonradan değiştirir. */
export function updateButton(el: HTMLElement, patch: Partial<ButtonOptions>): void {
  const current = optionsByElement.get(el);
  if (!current) return;
  const next = { ...current, ...patch };
  const contentChanged = next.label !== current.label || next.icon !== current.icon;
  optionsByElement.set(el, next);
  setClass(el, classFor(next));
  if (contentChanged) el.replaceChildren(...contentFor(next));
  setDisabledAttr(el, Boolean(next.disabled));
}

function applyButton(el: HTMLElement, options: ButtonOptions): void {
  setClass(el, classFor(options));
  el.replaceChildren(...contentFor(options));
  if (options.ariaLabel) el.setAttribute('aria-label', options.ariaLabel);
  setDisabledAttr(el, Boolean(options.disabled));
}

function setDisabledAttr(el: HTMLElement, disabled: boolean): void {
  if (el instanceof HTMLButtonElement) el.disabled = disabled;
  else if (disabled) el.setAttribute('aria-disabled', 'true');
  else el.removeAttribute('aria-disabled');
}

import { Component } from '@/core/component';
import { h, icon } from '@/core/dom';
import { toastManager, type ToastKind } from '@/core/toastManager';

const TONE: Record<ToastKind, { className: string; icon: string; iconClass: string }> = {
  error: { className: 'bg-light-surface text-light-on-surface border border-light-error/40', icon: 'error', iconClass: 'text-light-error' },
  warning: { className: 'bg-light-surface text-light-on-surface border border-light-outline-variant', icon: 'warning', iconClass: 'text-light-tertiary' },
  success: { className: 'bg-light-surface text-light-on-surface border border-success/40', icon: 'check_circle', iconClass: 'text-success' },
  info: { className: 'bg-light-inverse-surface text-light-inverse-on-surface', icon: 'info', iconClass: 'text-light-inverse-primary' },
};

/**
 * Genel bildirimler (alan dışı hatalar, uyarılar). Her bildirim kendi öğesini korur:
 * yenisi eklenince yalnızca o canlanır, kapanan söner ve sonra kaldırılır.
 */
export class ToastHost extends Component {
  protected render(): HTMLElement {
    const region = h('div', {
      class: 'fixed bottom-24 md:bottom-6 left-1/2 -translate-x-1/2 z-40 flex flex-col items-center gap-2 w-[calc(100%-2rem)] max-w-md pointer-events-none',
      role: 'status',
      'aria-live': 'polite',
    });
    const shown = new Map<number, HTMLElement>();

    this.own(
      toastManager.store.select(
        (s) => s.toasts,
        (toasts) => {
          const ids = new Set(toasts.map((toast) => toast.id));
          for (const [id, el] of shown) {
            if (ids.has(id)) continue;
            shown.delete(id);
            el.classList.replace('animate-toast-in', 'animate-toast-out');
            window.setTimeout(() => el.remove(), 170);
          }
          for (const toast of toasts) {
            if (shown.has(toast.id)) continue;
            const tone = TONE[toast.kind];
            const el = h(
              'div',
              { class: `pointer-events-auto w-full pl-3.5 pr-2 py-2.5 rounded-md shadow-raised flex items-start gap-2.5 animate-toast-in ${tone.className}` },
              icon(tone.icon, `text-title-md shrink-0 mt-px icon-filled ${tone.iconClass}`),
              h('p', { class: 'flex-1 font-body text-body-md py-px' }, toast.message),
              h(
                'button',
                {
                  type: 'button',
                  'aria-label': 'Bildirimi kapat',
                  class: 'shrink-0 w-7 h-7 -my-0.5 rounded-full flex items-center justify-center opacity-70 hover:opacity-100 hover:bg-black/5 transition-[opacity,background-color] duration-state-change',
                  onClick: () => toastManager.dismiss(toast.id),
                },
                icon('close', 'text-body-md'),
              ),
            );
            shown.set(toast.id, el);
            region.appendChild(el);
          }
        },
      ),
    );
    return region;
  }
}

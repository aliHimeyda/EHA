import type { Component } from './component';
import { h } from './dom';

interface OpenModal {
  component: Component<any>;
  overlay: HTMLElement;
  previousFocus: Element | null;
  onClose?: () => void;
}

/**
 * Pencereleri (dialog) yönetir: karartılmış katman, Esc ile kapatma, dış tıklama,
 * odak hapsi ve kapanınca odağı geri verme. Aynı anda tek pencere açılır.
 */
class ModalManager {
  private root: HTMLElement | null = null;
  private current: OpenModal | null = null;

  attach(root: HTMLElement): void {
    this.root = root;
    document.addEventListener('keydown', (event) => {
      if (!this.current) return;
      if (event.key === 'Escape') {
        event.preventDefault();
        this.close();
      } else if (event.key === 'Tab') {
        this.trapFocus(event);
      }
    });
  }

  get isOpen(): boolean {
    return this.current !== null;
  }

  open(component: Component<any>, options: { onClose?: () => void } = {}): void {
    if (!this.root) throw new Error('ModalManager.attach çağrılmadı.');
    this.close();
    const overlay = h('div', {
      class: 'fixed inset-0 bg-light-inverse-surface/55 backdrop-blur-[3px] flex items-center justify-center p-4 z-30 animate-fade-in',
      onMousedown: (event: MouseEvent) => {
        if (event.target === overlay) this.close();
      },
    });
    this.current = { component, overlay, previousFocus: document.activeElement, onClose: options.onClose };
    this.root.appendChild(overlay);
    component.mount(overlay);
    component.element.classList.add('animate-dialog-in');
    document.body.style.overflow = 'hidden';
    queueMicrotask(() => {
      const first = overlay.querySelector<HTMLElement>('[autofocus], button, a[href], input');
      first?.focus();
    });
  }

  close(): void {
    const modal = this.current;
    if (!modal) return;
    this.current = null;
    // Çıkış girişten kısa: katman ve pencere birlikte söner, sonra DOM'dan kaldırılır.
    const { overlay, component } = modal;
    overlay.style.pointerEvents = 'none';
    overlay.classList.replace('animate-fade-in', 'animate-fade-out');
    component.element.classList.replace('animate-dialog-in', 'animate-dialog-out');
    const finish = () => {
      component.destroy();
      overlay.remove();
    };
    window.setTimeout(finish, 170);
    document.body.style.overflow = '';
    if (modal.previousFocus instanceof HTMLElement) modal.previousFocus.focus();
    modal.onClose?.();
  }

  private trapFocus(event: KeyboardEvent): void {
    const focusables = [
      ...this.current!.overlay.querySelectorAll<HTMLElement>(
        'button:not([disabled]), a[href], input:not([disabled]), [tabindex]:not([tabindex="-1"])',
      ),
    ];
    if (focusables.length === 0) return;
    const first = focusables[0]!;
    const last = focusables[focusables.length - 1]!;
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  }
}

export const modalManager = new ModalManager();

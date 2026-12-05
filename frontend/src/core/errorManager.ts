import { AppError, isAbortError } from './errors';
import { toastManager } from './toastManager';

export interface ReportOptions {
  /** Hata nerede oluştu (konsol kaydı için) */
  context?: string;
  /** Genel bildirim gösterilsin mi? Alan hataları kendi kartında gösterildiği için false verilir. */
  toast?: boolean;
}

type ErrorListener = (error: AppError, options: ReportOptions) => void;

/**
 * Tüm hatalar buradan geçer: tek biçime (AppError) çevrilir, kaydedilir ve
 * kullanıcıya uygun yerde (alan kartı, durum kutusu veya bildirim) gösterilir.
 */
class ErrorManager {
  private readonly listeners = new Set<ErrorListener>();
  private installed = false;

  normalize(error: unknown): AppError {
    if (error instanceof AppError) return error;
    if (error instanceof TypeError && /fetch|network/i.test(error.message)) {
      return new AppError({ code: 'NETWORK_ERROR', cause: error });
    }
    return new AppError({ code: 'UNEXPECTED', cause: error });
  }

  report(error: unknown, options: ReportOptions = {}): AppError | null {
    if (isAbortError(error)) return null;
    const appError = this.normalize(error);
    console.error(`[${options.context ?? 'app'}] ${appError.code}: ${appError.message}`, appError.cause ?? appError);
    if (options.toast !== false) toastManager.show('error', appError.message);
    for (const listener of [...this.listeners]) listener(appError, options);
    return appError;
  }

  warn(message: string): void {
    console.warn(message);
    toastManager.show('warning', message);
  }

  onError(listener: ErrorListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /** Yakalanmamış hataları da aynı yoldan geçirir. */
  installGlobalHandlers(): void {
    if (this.installed) return;
    this.installed = true;
    window.addEventListener('error', (event) => {
      this.report(event.error ?? event.message, { context: 'window.error' });
    });
    window.addEventListener('unhandledrejection', (event) => {
      this.report(event.reason, { context: 'unhandledrejection' });
    });
  }
}

export const errorManager = new ErrorManager();

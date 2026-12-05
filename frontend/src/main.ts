import './styles/main.css';
import { router } from '@/app/router';
import { routes } from '@/app/routes';
import { breakpoints } from '@/core/breakpoint';
import { h } from '@/core/dom';
import { errorManager } from '@/core/errorManager';
import { modalManager } from '@/core/modalManager';
import { sessionManager } from '@/model/sessionManager';
import { ToastHost } from '@/shared/components/ToastHost';

/**
 * Uygulama kabuğu:
 *  #app
 *   ├─ sayfa alanı (router)
 *   ├─ pencere katmanı (modalManager)
 *   └─ bildirimler (ToastHost)
 */
function bootstrap(): void {
  errorManager.installGlobalHandlers();
  sessionManager.bindToStore();

  const root = document.getElementById('app');
  if (!root) throw new Error('#app bulunamadı');
  const outlet = h('div', { id: 'page' });
  const modalRoot = h('div', { id: 'modal-root' });
  root.append(outlet, modalRoot);
  new ToastHost().mount(root);
  modalManager.attach(modalRoot);

  router.register(...routes);
  router.onChange(() => modalManager.close());
  // Mobil ↔ masaüstü geçişinde sayfa uygun düzenle yeniden kurulur; durum store'da kalır.
  breakpoints.onChange(() => router.refresh());
  router.start(outlet);
}

bootstrap();

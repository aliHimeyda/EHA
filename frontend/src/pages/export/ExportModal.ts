import { Component } from '@/core/component';
import { h, icon, replaceContent } from '@/core/dom';
import { errorManager } from '@/core/errorManager';
import { modalManager } from '@/core/modalManager';
import { sessionManager } from '@/model/sessionManager';
import { buildChangesExport, changesExportBlob, downloadBlob, glbBlob } from '@/services/exportService';
import { appStore } from '@/state/appState';
import { changedTools } from '@/state/selectors';
import { formatBytes, formatToolValue } from '@/shared/format';
import { button, updateButton } from '@/shared/ui/button';

/** Dışa aktar penceresi (F12): orijinal dokulu GLB + değişiklik JSON'u. */
export class ExportModal extends Component<{ returnLabel: string }> {
  protected render(): HTMLElement {
    const session = sessionManager.current;
    const feedback = h('p', { class: 'px-3 py-2 rounded-md bg-success-container text-on-success-container font-label text-label-md flex items-center gap-2', hidden: true, role: 'status' });

    if (!session) {
      queueMicrotask(() => modalManager.close());
      return h('div');
    }

    const parameters = appStore.get().editor.parameters;
    const changes = changedTools(parameters);
    const changesData = buildChangesExport(session.metadata, parameters);
    const jsonBlob = changesExportBlob(changesData);

    const showFeedback = (text: string) => {
      replaceContent(feedback, icon('check_circle', 'text-title-md icon-filled text-success animate-pop-in'), h('span', null, text));
      feedback.hidden = false;
      feedback.classList.remove('animate-rise-in');
      void feedback.offsetWidth; // aynı mesaj yeniden gösterildiğinde de canlansın
      feedback.classList.add('animate-rise-in');
    };

    const downloadGlb = () => downloadBlob(glbBlob(session.glbBytes), session.glbFileName);
    const downloadJson = () => downloadBlob(jsonBlob, session.changesFileName);
    const run = (action: () => void, done: string) => {
      try {
        action();
        showFeedback(done);
      } catch (error) {
        errorManager.report(error, { context: 'export' });
      }
    };

    /** İndirme düğmesi kısa süre "İndirildi" onayına dönüşür. */
    const confirmDownload = (btn: HTMLElement) => {
      updateButton(btn, { label: 'İndirildi', icon: 'check', iconClass: 'text-title-md text-success animate-pop-in' });
      window.setTimeout(() => {
        if (btn.isConnected) updateButton(btn, { label: 'İndir', icon: 'download', iconClass: 'text-title-md text-light-primary' });
      }, 2200);
    };
    let cardIndex = 0;

    const fileCard = (iconName: string, title: string, detail: string, onDownload: (btn: HTMLElement) => void) => {
      const download: HTMLElement = button({
        variant: 'secondary',
        icon: 'download',
        iconClass: 'text-title-md text-light-primary',
        label: 'İndir',
        labelClass: 'font-label text-label-md',
        className: 'shrink-0 px-3 py-1.5 min-w-[104px]',
        onClick: () => onDownload(download),
      });
      return h(
        'article',
        {
          class:
            'group p-3.5 rounded-md border border-light-outline-variant bg-light-surface shadow-card flex items-center justify-between gap-4 transition-[border-color,box-shadow,transform] duration-surface-enter ease-out-expo hover:border-light-outline hover:shadow-raised hover:-translate-y-px animate-rise-in',
          style: { animationDelay: `${140 + cardIndex++ * 70}ms` },
        },
        h(
          'div',
          { class: 'flex items-center gap-3 min-w-0' },
          h(
            'span',
            { class: 'w-10 h-10 rounded-md bg-light-secondary-container text-light-on-secondary-container flex items-center justify-center shrink-0 transition-colors duration-state-change group-hover:bg-light-primary group-hover:text-light-on-primary' },
            icon(iconName, 'text-title-md'),
          ),
          h(
            'div',
            { class: 'min-w-0' },
            h('h2', { class: 'font-label text-label-lg font-semibold text-light-on-surface' }, title),
            h('p', { class: 'font-body text-body-sm text-light-on-surface-variant truncate' }, detail),
          ),
        ),
        download,
      );
    };

    return h(
      'div',
      {
        role: 'dialog',
        'aria-modal': 'true',
        'aria-labelledby': 'export-modal-title',
        class: 'w-full max-w-lg max-h-[calc(100dvh-2rem)] overflow-y-auto bg-light-surface border border-light-outline-variant rounded-xl shadow-overlay',
      },
      h(
        'header',
        { class: 'px-5 sm:px-6 pt-5 pb-4 border-b border-light-outline-variant flex items-start justify-between gap-4' },
        h(
          'div',
          null,
          h('h1', { id: 'export-modal-title', class: 'font-headline text-headline-md text-light-on-surface' }, 'Dışa aktar'),
          h('p', { class: 'font-body text-body-sm text-light-on-surface-variant mt-0.5' }, 'Orijinal dokulu 3B kafa ve yapılan düzenleme parametreleri indirilir.'),
        ),
        h(
          'button',
          {
            type: 'button',
            'aria-label': 'Pencereyi kapat',
            class:
              'inline-flex items-center justify-center w-9 h-9 -mr-1.5 rounded-full text-light-on-surface-variant hover:bg-light-surface-container hover:text-light-on-surface active:scale-95 transition-[background-color,color,transform] duration-state-change shrink-0',
            onClick: () => modalManager.close(),
          },
          icon('close', 'text-title-md'),
        ),
      ),
      h(
        'div',
        { class: 'p-5 sm:p-6 flex flex-col gap-4' },
        h(
          'div',
          { class: 'p-4 rounded-md bg-light-primary-soft border border-light-primary/15 animate-rise-in [animation-delay:80ms]' },
          h('p', { class: 'font-label text-label-md text-light-on-surface-variant mb-2' }, 'Uygulanan değişiklikler'),
          changes.length
            ? h(
                'ul',
                { class: 'flex flex-col divide-y divide-light-primary/10' },
                changes.map((spec) =>
                  h(
                    'li',
                    { class: 'flex items-center justify-between gap-3 py-1.5 first:pt-0 last:pb-0' },
                    h('span', { class: 'font-body text-body-md text-light-on-surface' }, spec.label),
                    h('span', { class: 'font-mono text-mono-md text-light-primary' }, formatToolValue(parameters[spec.id], spec.unit)),
                  ),
                ),
              )
            : h('p', { class: 'font-body text-body-md text-light-on-surface-variant' }, 'Henüz değişiklik yapılmadı. Model orijinal hâliyle aktarılır.'),
        ),
        h(
          'div',
          { class: 'flex flex-col gap-2.5' },
          fileCard('deployed_code', 'Orijinal dokulu model (.glb)', `Kişiye özgü ten dokulu 3B kafa · ${formatBytes(session.glbBytes.byteLength)}`, (btn) =>
            run(() => {
              downloadGlb();
              confirmDownload(btn);
            }, 'Orijinal dokulu model (.glb) indirildi.'),
          ),
          fileCard('data_object', 'Uygulanan değişiklikler (.json)', `${changes.length} araç değişikliği ve birimler · ${formatBytes(jsonBlob.size)}`, (btn) =>
            run(() => {
              downloadJson();
              confirmDownload(btn);
            }, 'Uygulanan değişiklikler (.json) indirildi.'),
          ),
        ),
        feedback,
      ),
      h(
        'footer',
        { class: 'px-5 sm:px-6 py-4 bg-light-surface-container-low border-t border-light-outline-variant flex flex-wrap items-center justify-end gap-3' },
        button({ variant: 'secondary', label: this.props.returnLabel, className: 'px-4 py-2', onClick: () => modalManager.close() }),
        button({
          variant: 'primary',
          icon: 'download_for_offline',
          label: 'İki dosyayı indir',
          className: 'px-4 py-2',
          onClick: () =>
            run(() => {
              downloadGlb();
              // Bazı tarayıcılar aynı anda iki indirmeyi engeller; ikincisi kısa gecikmeyle başlar.
              window.setTimeout(downloadJson, 400);
            }, 'Orijinal dokulu model (.glb) ve Uygulanan değişiklikler (.json) indirildi.'),
        }),
      ),
    );
  }
}

export function openExportModal(returnLabel = 'Editöre dön'): void {
  modalManager.open(new ExportModal({ returnLabel }));
}

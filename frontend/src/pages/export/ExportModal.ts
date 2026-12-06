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
    const feedback = h('p', {
      class: 'px-3.5 py-2.5 rounded-lg bg-stage-accent/[0.08] ring-1 ring-inset ring-stage-accent/25 text-studio-text font-label text-label-md flex items-center gap-2',
      hidden: true,
      role: 'status',
    });

    if (!session) {
      queueMicrotask(() => modalManager.close());
      return h('div');
    }

    const parameters = appStore.get().editor.parameters;
    const changes = changedTools(parameters);
    const changesData = buildChangesExport(session.metadata, parameters);
    const jsonBlob = changesExportBlob(changesData);

    const showFeedback = (text: string) => {
      replaceContent(feedback, icon('check_circle', 'text-title-md icon-filled text-stage-accent animate-pop-in'), h('span', null, text));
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
      updateButton(btn, { label: 'İndirildi', icon: 'check', iconClass: 'text-title-md text-stage-accent animate-pop-in' });
      window.setTimeout(() => {
        if (btn.isConnected) updateButton(btn, { label: 'İndir', icon: 'download', iconClass: 'text-title-md text-stage-accent' });
      }, 2200);
    };
    let cardIndex = 0;

    /** Dosya satırı: kart değil, ince çizgiyle ayrılan satır; simge kutusu üzerine gelince petrol ışık alır. */
    const fileRow = (iconName: string, title: string, detail: string, onDownload: (btn: HTMLElement) => void) => {
      const download: HTMLElement = button({
        variant: 'stage',
        icon: 'download',
        iconClass: 'text-title-md text-stage-accent',
        label: 'İndir',
        labelClass: 'font-label text-label-md',
        className: 'shrink-0 px-3 py-2 min-w-[104px] rounded-lg',
        onClick: () => onDownload(download),
      });
      return h(
        'li',
        {
          class: 'group py-3.5 flex items-center justify-between gap-4 animate-rise-in',
          style: { animationDelay: `${140 + cardIndex++ * 70}ms` },
        },
        h(
          'div',
          { class: 'flex items-center gap-3.5 min-w-0' },
          h(
            'span',
            {
              class:
                'w-10 h-10 rounded-lg bg-white/[0.04] ring-1 ring-inset ring-white/[0.08] text-studio-muted flex items-center justify-center shrink-0 transition-[background-color,color,box-shadow] duration-state-change group-hover:bg-stage-accent/[0.1] group-hover:text-stage-accent group-hover:ring-stage-accent/30',
            },
            icon(iconName, 'text-title-md'),
          ),
          h(
            'div',
            { class: 'min-w-0' },
            h('h2', { class: 'font-label text-label-lg font-medium text-studio-text' }, title),
            h('p', { class: 'mt-0.5 font-body text-body-sm text-studio-muted truncate' }, detail),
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
        class:
          'studio-ground on-stage w-full max-w-lg max-h-[calc(100dvh-2rem)] overflow-y-auto rounded-2xl ring-1 ring-white/[0.1] shadow-overlay text-studio-text',
      },
      h(
        'header',
        { class: 'px-6 pt-6 pb-5 flex items-start justify-between gap-4' },
        h(
          'div',
          null,
          h('h1', { id: 'export-modal-title', class: 'font-display font-medium text-[26px] leading-[32px] tracking-[-0.025em] text-studio-text' }, 'Dışa aktar'),
          h('p', { class: 'mt-1.5 font-body text-body-sm text-studio-muted max-w-[44ch]' }, 'Orijinal dokulu 3B kafa ve yapılan düzenleme parametreleri indirilir.'),
        ),
        h(
          'button',
          {
            type: 'button',
            'aria-label': 'Pencereyi kapat',
            class:
              'inline-flex items-center justify-center w-9 h-9 -mr-1.5 -mt-1 rounded-full text-studio-muted hover:bg-white/[0.08] hover:text-studio-text active:scale-95 transition-[background-color,color,transform] duration-state-change shrink-0',
            onClick: () => modalManager.close(),
          },
          icon('close', 'text-title-md'),
        ),
      ),
      h(
        'div',
        { class: 'px-6 pb-6 flex flex-col gap-5' },
        h(
          'section',
          { class: 'rounded-xl px-4 py-3.5 bg-white/[0.03] ring-1 ring-inset ring-white/[0.07] animate-rise-in [animation-delay:80ms]', 'aria-label': 'Uygulanan değişiklikler' },
          h('p', { class: 'font-label text-label-md text-studio-faint mb-2' }, 'Uygulanan değişiklikler'),
          changes.length
            ? h(
                'ul',
                { class: 'flex flex-col divide-y divide-white/[0.06]' },
                changes.map((spec) =>
                  h(
                    'li',
                    { class: 'flex items-center justify-between gap-3 py-2 first:pt-0 last:pb-0' },
                    h('span', { class: 'font-body text-body-md text-studio-text' }, spec.label),
                    h('span', { class: 'font-mono text-mono-md tabular-nums text-stage-accent' }, formatToolValue(parameters[spec.id], spec.unit)),
                  ),
                ),
              )
            : h('p', { class: 'font-body text-body-md text-studio-muted' }, 'Henüz değişiklik yapılmadı. Model orijinal hâliyle aktarılır.'),
        ),
        h(
          'ul',
          { class: 'flex flex-col divide-y divide-white/[0.07] border-y border-white/[0.07]', 'aria-label': 'Dosyalar' },
          fileRow('deployed_code', 'Orijinal dokulu model (.glb)', `Kişiye özgü ten dokulu 3B kafa · ${formatBytes(session.glbBytes.byteLength)}`, (btn) =>
            run(() => {
              downloadGlb();
              confirmDownload(btn);
            }, 'Orijinal dokulu model (.glb) indirildi.'),
          ),
          fileRow('data_object', 'Uygulanan değişiklikler (.json)', `${changes.length} araç değişikliği ve birimler · ${formatBytes(jsonBlob.size)}`, (btn) =>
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
        { class: 'px-6 py-4 border-t border-white/[0.07] bg-black/20 flex flex-wrap items-center justify-end gap-2.5' },
        button({ variant: 'stage', label: this.props.returnLabel, className: 'px-4 py-2.5 rounded-lg', onClick: () => modalManager.close() }),
        button({
          variant: 'accent',
          icon: 'download_for_offline',
          label: 'İki dosyayı indir',
          labelClass: 'font-label text-label-lg font-semibold',
          className: 'px-4 py-2.5 rounded-lg',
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

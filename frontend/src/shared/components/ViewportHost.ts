import { Component } from '@/core/component';
import { h, cx } from '@/core/dom';
import { errorManager } from '@/core/errorManager';
import { sessionManager } from '@/model/sessionManager';
import { viewActions } from '@/state/actions';
import { appStore } from '@/state/appState';
import { cameraBus } from '@/state/cameraBus';
import type { CameraPose } from '@/three/cameraViews';
import { HeadViewport } from '@/three/HeadViewport';

export type ViewportMode = 'edited' | 'original' | 'wipe';

/** Ekranlar arasında geçerken son serbest kamera konumu korunur. */
let rememberedPose: CameraPose | null = null;

/** Her model oturumu sahneye bir kez netleşerek girer; sonraki görünümler kısa bir geçişle açılır. */
const revealedSessions = new WeakSet<object>();

/**
 * Three.js görünümünü bileşen yaşam döngüsüne bağlar:
 * model oturumu, kamera komutları, kullanıcı hareketi ve kaydırıcı güncellemeleri.
 */
export class ViewportHost extends Component<{ mode: ViewportMode; className?: string }> {
  private viewport: HeadViewport | null = null;
  private readonly readyCallbacks: ((viewport: HeadViewport) => void)[] = [];

  protected render(): HTMLElement {
    return h('div', { class: cx(this.props.className ?? 'relative w-full h-full') });
  }

  /** Görünüm oluşunca çağrılır (karşılaştırmada iki kamerayı bağlamak için). */
  whenReady(callback: (viewport: HeadViewport) => void): void {
    if (this.viewport) callback(this.viewport);
    else this.readyCallbacks.push(callback);
  }

  protected override onAttach(): void {
    const session = sessionManager.current;
    if (!session) return;

    let viewport: HeadViewport;
    try {
      viewport = new HeadViewport(this.element);
    } catch (error) {
      errorManager.report(error, { context: 'webgl' });
      this.element.appendChild(
        h('p', { class: 'absolute inset-0 flex items-center justify-center p-6 text-center font-body text-body-md text-stage-muted' },
          'Bu tarayıcı 3B görüntülemeyi (WebGL) desteklemiyor.'),
      );
      return;
    }
    this.viewport = viewport;

    const { mode } = this.props;
    const main = session.createInstance(mode === 'original' ? 'original' : 'edited');
    const before = mode === 'wipe' ? session.createInstance('original') : null;
    viewport.setContent(main, session.bounds, before);
    const firstReveal = !revealedSessions.has(session);
    revealedSessions.add(session);
    this.element.querySelector('canvas')?.classList.add(firstReveal ? 'animate-model-reveal' : 'animate-model-fade');

    const { view, zoom } = appStore.get().view;
    if (view === 'free' && rememberedPose) viewport.setPose(rememberedPose);
    else {
      viewport.setView(view === 'free' ? 'front' : view, false);
      viewport.setZoom(zoom);
    }

    if (mode === 'wipe') {
      this.own(appStore.select((s) => s.compare.split, (split) => viewport.setWipe(split)));
    }
    if (mode !== 'original') this.own(session.onGeometryChange(() => viewport.requestRender()));

    this.own(
      cameraBus.subscribe((command) => {
        if (command.type === 'view') viewport.setView(command.view, command.animate);
        else if (command.type === 'zoom') viewport.setZoom(command.zoom);
        else viewport.frame();
      }),
    );
    this.own(viewport.onUserCameraChange((zoomValue, rotated) => viewActions.reportUserCamera(zoomValue, rotated)));
    this.own(() => {
      rememberedPose = viewport.getPose();
      viewport.dispose();
      this.viewport = null;
    });

    this.readyCallbacks.splice(0).forEach((callback) => callback(viewport));
  }
}

/** İki görünümün kamerasını eşler: biri döndürülünce diğeri aynı konuma gelir. */
export function linkViewports(a: HeadViewport, b: HeadViewport): () => void {
  let syncing = false;
  const mirror = (from: HeadViewport, to: HeadViewport) => () => {
    if (syncing) return;
    syncing = true;
    to.setPose(from.getPose());
    syncing = false;
  };
  const offA = a.onCameraChange(mirror(a, b));
  const offB = b.onCameraChange(mirror(b, a));
  return () => {
    offA();
    offB();
  };
}

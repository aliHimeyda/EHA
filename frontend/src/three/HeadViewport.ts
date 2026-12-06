import {
  DirectionalLight,
  HemisphereLight,
  MathUtils,
  Object3D,
  PerspectiveCamera,
  Quaternion,
  Scene,
  Sphere,
  SRGBColorSpace,
  Vector3,
  WebGLRenderer,
} from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { StandardView } from '@/contracts';
import { prefersReducedMotion } from '@/core/breakpoint';
import { VIEW_DIRECTIONS, type CameraPose } from './cameraViews';

const FOV = 28;
const FRAME_MARGIN = 1.08;
const ANIMATION_MS = 220;
const ZOOM_LIMITS = { min: 60, max: 200 };

interface CameraAnimation {
  start: number;
  fromDirection: Vector3;
  rotation: Quaternion;
  fromDistance: number;
  toDistance: number;
}

type UserCameraListener = (zoom: number, rotated: boolean) => void;
type CameraListener = () => void;
/** Her karede çağrılır; true dönerse bir sonraki kare de çizilir. */
type Animator = (time: number) => boolean;

/**
 * Tek bir Three.js görünümü. Yalnızca gerektiğinde çizer (kaydırıcı, kamera, boyut değişimi).
 * Perde kipinde aynı kamerayla solda "öncesi", sağda "sonrası" çizilir.
 */
export class HeadViewport {
  readonly canvas: HTMLCanvasElement;
  private readonly renderer: WebGLRenderer;
  private readonly scene = new Scene();
  private readonly camera = new PerspectiveCamera(FOV, 1, 0.005, 20);
  private readonly controls: OrbitControls;
  private readonly resizeObserver: ResizeObserver;

  private main: Object3D | null = null;
  private before: Object3D | null = null;
  private wipeSplit: number | null = null;
  private bounds = new Sphere(new Vector3(), 0.12);
  private baseDistance = 1;
  private frameHandle = 0;
  private animation: CameraAnimation | null = null;
  private currentView: StandardView = 'front';
  private interaction: { direction: Vector3 } | null = null;
  private readonly userListeners = new Set<UserCameraListener>();
  private readonly cameraListeners = new Set<CameraListener>();
  private readonly animators = new Set<Animator>();
  private disposed = false;

  constructor(private readonly container: HTMLElement) {
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'viewport-canvas';
    this.canvas.setAttribute('aria-label', 'Dokulu 3B kafa modeli. Sürükleyerek döndürün, tekerlek veya iki parmakla yakınlaştırın.');
    this.canvas.setAttribute('role', 'img');
    container.appendChild(this.canvas);

    this.renderer = new WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: true, preserveDrawingBuffer: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = SRGBColorSpace;
    this.renderer.setClearColor(0x000000, 0);

    // Işık kameraya bağlı: hangi açıdan bakılırsa bakılsın yüz aynı biçimde aydınlanır.
    this.scene.add(new HemisphereLight(0xffffff, 0xb8bcc6, 2.0));
    const key = new DirectionalLight(0xffffff, 1.3);
    key.position.set(0.35, 0.45, 1);
    const keyTarget = new Object3D();
    keyTarget.position.set(0, 0, -1);
    key.target = keyTarget;
    // Arkadan gelen soğuk kenar ışığı: koyu sahnede kafanın silueti zeminden ayrılır.
    const rim = new DirectionalLight(0xd6ecf2, 0.55);
    rim.position.set(-0.7, 0.6, -3);
    const rimTarget = new Object3D();
    rimTarget.position.set(0, 0, -2);
    rim.target = rimTarget;
    this.camera.add(key, keyTarget, rim, rimTarget);
    this.scene.add(this.camera);

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enablePan = false;
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.rotateSpeed = 0.8;
    this.controls.zoomSpeed = 0.8;
    this.controls.addEventListener('change', this.handleControlsChange);
    this.controls.addEventListener('start', this.handleInteractionStart);
    this.controls.addEventListener('end', this.handleInteractionEnd);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();
    this.applyView('front', false);
  }

  // ------------------------------------------------------------ İçerik

  /** `main`: gösterilen model. `before`: perde kipinde solda çizilecek orijinal model. */
  setContent(main: Object3D, bounds: Sphere, before: Object3D | null = null): void {
    if (this.main) this.scene.remove(this.main);
    if (this.before) this.scene.remove(this.before);
    this.main = main;
    this.before = before;
    this.scene.add(main);
    if (before) this.scene.add(before);
    this.bounds = bounds.clone();
    this.controls.target.copy(this.bounds.center);
    this.updateFraming();
    this.applyView(this.currentView, false);
  }

  /** Perde ayırıcısı (yüzde). null → perde kapalı. */
  setWipe(split: number | null): void {
    this.wipeSplit = split;
    this.requestRender();
  }

  /** Modelin üstünde çizilen yardımcı katman (ör. bölge vurgusu). Kaldırma işlevi döner. */
  addOverlay(object: Object3D): () => void {
    this.scene.add(object);
    this.requestRender();
    return () => {
      this.scene.remove(object);
      this.requestRender();
    };
  }

  /** Kare döngüsüne adım işlevi ekler; görünüm yalnızca biri sürdükçe çizmeye devam eder. */
  addAnimator(animator: Animator): () => void {
    this.animators.add(animator);
    return () => this.animators.delete(animator);
  }

  get pixelRatio(): number {
    return this.renderer.getPixelRatio();
  }

  // ------------------------------------------------------------ Kamera

  setView(view: StandardView, animate = true): void {
    this.applyView(view, animate && !prefersReducedMotion());
  }

  setZoom(zoom: number): void {
    const distance = this.distanceForZoom(zoom);
    const direction = this.camera.position.clone().sub(this.controls.target).normalize();
    this.camera.position.copy(this.controls.target).addScaledVector(direction, distance);
    this.controls.update();
    this.emitCameraChange();
    this.requestRender();
  }

  /** Geçerli standart görünüme %100 yakınlıkta döner. */
  frame(): void {
    this.applyView(this.currentView, !prefersReducedMotion(), 100);
  }

  get zoom(): number {
    return Math.round((this.baseDistance / this.camera.position.distanceTo(this.controls.target)) * 100);
  }

  getPose(): CameraPose {
    const p = this.camera.position;
    const t = this.controls.target;
    return { position: [p.x, p.y, p.z], target: [t.x, t.y, t.z] };
  }

  setPose(pose: CameraPose): void {
    this.animation = null;
    this.camera.position.set(...pose.position);
    this.controls.target.set(...pose.target);
    this.camera.lookAt(this.controls.target);
    this.controls.update();
    this.requestRender();
  }

  onUserCameraChange(listener: UserCameraListener): () => void {
    this.userListeners.add(listener);
    return () => this.userListeners.delete(listener);
  }

  /** Her kamera değişiminde (kullanıcı veya program) — eşzamanlı görünümler için. */
  onCameraChange(listener: CameraListener): () => void {
    this.cameraListeners.add(listener);
    return () => this.cameraListeners.delete(listener);
  }

  // ------------------------------------------------------------ Çizim

  requestRender(): void {
    if (this.frameHandle || this.disposed) return;
    this.frameHandle = requestAnimationFrame(this.tick);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.frameHandle);
    this.resizeObserver.disconnect();
    this.controls.removeEventListener('change', this.handleControlsChange);
    this.controls.removeEventListener('start', this.handleInteractionStart);
    this.controls.removeEventListener('end', this.handleInteractionEnd);
    this.controls.dispose();
    // Geometri ve malzemeler model oturumuna aittir; burada yalnızca GPU bağlamı bırakılır.
    this.scene.clear();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.canvas.remove();
    this.userListeners.clear();
    this.cameraListeners.clear();
    this.animators.clear();
  }

  private readonly tick = (time: number): void => {
    this.frameHandle = 0;
    let again = false;
    if (this.animation) again = this.stepAnimation(time);
    if (this.controls.update()) again = true;
    for (const animator of this.animators) if (animator(time)) again = true;
    this.draw();
    if (again) this.requestRender();
  };

  private draw(): void {
    const { width, height } = this.size();
    if (width === 0 || height === 0) return;

    if (this.wipeSplit === null || !this.before || !this.main) {
      if (this.before) this.before.visible = false;
      if (this.main) this.main.visible = true;
      this.renderer.setScissorTest(false);
      this.renderer.render(this.scene, this.camera);
      return;
    }

    const splitPx = Math.round((width * this.wipeSplit) / 100);
    this.renderer.setScissorTest(true);
    // Sol: öncesi
    this.main.visible = false;
    this.before.visible = true;
    this.renderer.setScissor(0, 0, splitPx, height);
    this.renderer.render(this.scene, this.camera);
    // Sağ: sonrası
    this.before.visible = false;
    this.main.visible = true;
    this.renderer.setScissor(splitPx, 0, width - splitPx, height);
    this.renderer.render(this.scene, this.camera);
    this.renderer.setScissorTest(false);
  }

  // ------------------------------------------------------------ İç işler

  private applyView(view: StandardView, animate: boolean, zoom = this.zoomOrDefault()): void {
    this.currentView = view;
    const toDirection = VIEW_DIRECTIONS[view].clone();
    const toDistance = this.distanceForZoom(zoom);
    const offset = this.camera.position.clone().sub(this.controls.target);
    const fromDistance = offset.length() || toDistance;
    const fromDirection = offset.lengthSq() > 0 ? offset.normalize() : toDirection.clone();

    const alreadyThere = fromDirection.angleTo(toDirection) < 1e-4 && Math.abs(fromDistance - toDistance) < 1e-6;
    if (!animate || alreadyThere) {
      this.animation = null;
      this.camera.position.copy(this.controls.target).addScaledVector(toDirection, toDistance);
      this.camera.lookAt(this.controls.target);
      this.controls.update();
      this.emitCameraChange();
      this.requestRender();
      return;
    }

    this.animation = {
      start: performance.now(),
      fromDirection,
      rotation: new Quaternion().setFromUnitVectors(fromDirection, toDirection),
      fromDistance,
      toDistance,
    };
    this.requestRender();
  }

  private stepAnimation(time: number): boolean {
    const a = this.animation!;
    const t = MathUtils.clamp((time - a.start) / ANIMATION_MS, 0, 1);
    const eased = 1 - Math.pow(1 - t, 3); // surface-enter ≈ cubic-bezier(0.2, 0, 0, 1)
    const rotation = new Quaternion().slerp(a.rotation, eased);
    const direction = a.fromDirection.clone().applyQuaternion(rotation);
    const distance = MathUtils.lerp(a.fromDistance, a.toDistance, eased);
    this.camera.position.copy(this.controls.target).addScaledVector(direction, distance);
    this.camera.lookAt(this.controls.target);
    this.emitCameraChange();
    if (t >= 1) {
      this.animation = null;
      return false;
    }
    return true;
  }

  private zoomOrDefault(): number {
    const distance = this.camera.position.distanceTo(this.controls.target);
    return distance > 0 ? (this.baseDistance / distance) * 100 : 100;
  }

  private distanceForZoom(zoom: number): number {
    const clamped = MathUtils.clamp(zoom, ZOOM_LIMITS.min, ZOOM_LIMITS.max);
    return (this.baseDistance * 100) / clamped;
  }

  /** Başın kadraja sığdığı uzaklık; dikey ve yatay görüş açısının küçüğüne göre. */
  private updateFraming(): void {
    const verticalHalf = MathUtils.degToRad(this.camera.fov / 2);
    const horizontalHalf = Math.atan(Math.tan(verticalHalf) * this.camera.aspect);
    const half = Math.min(verticalHalf, horizontalHalf);
    this.baseDistance = (this.bounds.radius * FRAME_MARGIN) / Math.sin(half);
    this.controls.minDistance = (this.baseDistance * 100) / ZOOM_LIMITS.max;
    this.controls.maxDistance = (this.baseDistance * 100) / ZOOM_LIMITS.min;
    this.camera.near = Math.max(0.001, this.baseDistance / 50);
    this.camera.far = this.baseDistance * 10;
    this.camera.updateProjectionMatrix();
  }

  private size(): { width: number; height: number } {
    return { width: this.container.clientWidth, height: this.container.clientHeight };
  }

  private resize(): void {
    const { width, height } = this.size();
    if (width === 0 || height === 0) return;
    const zoom = this.zoomOrDefault();
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.updateFraming();
    // Kullanıcının yakınlık yüzdesi korunur
    const direction = this.camera.position.clone().sub(this.controls.target).normalize();
    if (direction.lengthSq() > 0) {
      this.camera.position.copy(this.controls.target).addScaledVector(direction, this.distanceForZoom(zoom));
    }
    this.requestRender();
  }

  private emitCameraChange(): void {
    for (const listener of [...this.cameraListeners]) listener();
  }

  private readonly handleControlsChange = (): void => {
    this.emitCameraChange();
    this.requestRender();
    if (!this.interaction) return;
    const direction = this.camera.position.clone().sub(this.controls.target).normalize();
    const rotated = direction.angleTo(this.interaction.direction) > MathUtils.degToRad(1);
    for (const listener of [...this.userListeners]) listener(this.zoom, rotated);
  };

  private readonly handleInteractionStart = (): void => {
    this.animation = null;
    this.interaction = { direction: this.camera.position.clone().sub(this.controls.target).normalize() };
  };

  private readonly handleInteractionEnd = (): void => {
    // Sönümleme sürerken gelen değişimler de kullanıcıya aittir; bir sonraki karede bırakılır.
    const finished = this.interaction;
    window.setTimeout(() => {
      if (this.interaction === finished) this.interaction = null;
    }, 400);
  };
}


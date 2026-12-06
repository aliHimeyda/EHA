import { BufferAttribute, BufferGeometry, Color, Mesh, ShaderMaterial } from 'three';
import type { NoseToolId } from '@/contracts';
import { prefersReducedMotion } from '@/core/breakpoint';
import type { EditedSurface } from '@/model/headModelSession';

/** Bu ağırlığın altındaki köşeler bölgeye sayılmaz (kenarda yumuşak geçiş shader'da yapılır). */
const MIN_WEIGHT = 0.12;
/** Bir yanıp sönme süresi; iki kez yanıp söner. */
const BLINK_MS = 560;
/** Kaydırıcı bu süre içinde yeniden değişirse ağ tam parlaklıkta tutulur (sürükleme). */
const HOLD_MS = 160;
/** Hareket azaltıldığında: sabit gösterim, ardından sönme. */
const STILL_MS = 900;
const STILL_FADE_MS = 300;
const COLOR = new Color(1.0, 0.2, 0.18); // sRGB ≈ #FF332E, ten rengi üzerinde ayırt edilir
/** Çizginin bir üçgen tarafındaki genişliği (CSS pikseli); ortak kenarda iki katı görünür. */
const LINE_WIDTH_PX = 0.8;

const vertexShader = /* glsl */ `
  attribute vec3 bary;
  attribute float weight;
  uniform float uOffset;
  varying vec3 vBary;
  varying float vWeight;
  void main() {
    vBary = bary;
    vWeight = weight;
    // Yüzeyin hemen üstüne kaydırılır: deriyle z-çatışması olmaz, arkadaki üçgenler yine gizlenir.
    vec3 p = position + normal * uOffset;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
  }
`;

const fragmentShader = /* glsl */ `
  uniform vec3 uColor;
  uniform float uFlash;
  uniform float uLineWidth;
  varying vec3 vBary;
  varying float vWeight;
  void main() {
    vec3 d = fwidth(vBary);
    vec3 a = smoothstep(d * (uLineWidth - 0.5), d * (uLineWidth + 0.5), vBary);
    float line = 1.0 - min(min(a.x, a.y), a.z);
    float region = smoothstep(${MIN_WEIGHT.toFixed(2)}, 0.55, vWeight);
    float alpha = region * uFlash * max(line * 0.95, 0.14);
    if (alpha < 0.004) discard;
    gl_FragColor = vec4(uColor, alpha);
  }
`;

/**
 * Değiştirilen aracın etki bölgesini modelin üstünde kırmızı bir ağ olarak iki kez yakıp söndürür.
 * Bölgenin üçgenleri ayrı (indekssiz) bir geometriye kopyalanır; her üçgen köşesi barisentrik
 * koordinat taşıdığı için çizgiler piksel genişliğinde ve kenar yumuşatmalı çizilir.
 * Konumlar düzenlenen yüzeyden okunur; burun değiştikçe ağ da onunla birlikte deforme olur.
 */
export class RegionHighlight {
  readonly object: Mesh<BufferGeometry, ShaderMaterial>;
  private readonly material: ShaderMaterial;
  private readonly cache = new Map<string, { geometry: BufferGeometry; source: Uint32Array }>();
  private active: { geometry: BufferGeometry; source: Uint32Array } | null = null;
  private activeKey = '';
  private phase = 0;
  private lastChange = -Infinity;
  private lastTime = 0;
  private running = false;

  constructor(
    private readonly surface: EditedSurface,
    private readonly weights: Readonly<Record<NoseToolId, Float32Array>>,
    radius: number,
    pixelRatio: number,
  ) {
    this.material = new ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: {
        uColor: { value: COLOR },
        uFlash: { value: 0 },
        uOffset: { value: radius * 0.0025 },
        uLineWidth: { value: LINE_WIDTH_PX * pixelRatio },
      },
      transparent: true,
      depthWrite: false,
    });
    this.object = new Mesh(new BufferGeometry(), this.material);
    this.object.visible = false;
    this.object.frustumCulled = false;
    this.object.renderOrder = 10;
  }

  /** Değişen araçların bölgesini gösterir; sürükleme sürerken ağ sabit kalır, bırakınca iki kez yanıp söner. */
  trigger(tools: readonly NoseToolId[], now = performance.now()): void {
    const known = tools.filter((tool) => this.weights[tool]);
    if (known.length === 0) return;
    const key = [...known].sort().join('+');
    if (key !== this.activeKey) {
      this.active = this.regionFor(key, known);
      this.activeKey = key;
      this.object.geometry = this.active.geometry;
      this.phase = 0;
    } else {
      // Aynı bölge yeniden değişti: parlaklık sıçramadan yükselme evresine dönülür.
      const q = this.phase % BLINK_MS;
      this.phase = q <= BLINK_MS / 2 ? q : BLINK_MS - q;
    }
    this.sync();
    if (!this.running) this.lastTime = now;
    this.lastChange = now;
    this.running = true;
    this.object.visible = true;
  }

  /** Burun yüzeyi yeniden hesaplandığında ağın konumlarını günceller. */
  sync(): void {
    if (!this.active || !this.running) return;
    const { geometry, source } = this.active;
    const position = geometry.getAttribute('position') as BufferAttribute;
    const normal = geometry.getAttribute('normal') as BufferAttribute;
    const fromP = this.surface.position.array as Float32Array;
    const fromN = this.surface.normal.array as Float32Array;
    const toP = position.array as Float32Array;
    const toN = normal.array as Float32Array;
    for (let i = 0; i < source.length; i++) {
      const s = source[i]! * 3;
      const t = i * 3;
      toP[t] = fromP[s]!;
      toP[t + 1] = fromP[s + 1]!;
      toP[t + 2] = fromP[s + 2]!;
      toN[t] = fromN[s]!;
      toN[t + 1] = fromN[s + 1]!;
      toN[t + 2] = fromN[s + 2]!;
    }
    position.needsUpdate = true;
    normal.needsUpdate = true;
  }

  /** Görünümün her karesinde çağrılır; animasyon sürüyorsa true döner. */
  step(time: number): boolean {
    if (!this.running) return false;
    const dt = Math.max(0, Math.min(time - this.lastTime, 64));
    this.lastTime = time;
    const holding = time - this.lastChange < HOLD_MS;
    let flash: number;

    if (prefersReducedMotion()) {
      const since = time - this.lastChange;
      flash = since < STILL_MS ? 0.85 : 0.85 * (1 - (since - STILL_MS) / STILL_FADE_MS);
      if (flash <= 0) return this.stop();
    } else {
      // sin² eğrisi: 0 → 1 → 0 → 1 → 0 = iki yanıp sönme. Sürüklerken ilk tepe noktasında beklenir.
      this.phase = holding ? Math.min(this.phase + dt, BLINK_MS / 2) : this.phase + dt;
      if (this.phase >= BLINK_MS * 2) return this.stop();
      flash = Math.sin((Math.PI * this.phase) / BLINK_MS) ** 2;
    }

    this.material.uniforms.uFlash!.value = flash;
    return true;
  }

  dispose(): void {
    this.cache.forEach(({ geometry }) => geometry.dispose());
    this.cache.clear();
    this.object.geometry.dispose();
    this.material.dispose();
  }

  private stop(): false {
    this.running = false;
    this.phase = 0;
    this.material.uniforms.uFlash!.value = 0;
    this.object.visible = false;
    return false;
  }

  /** Bölgenin üçgenlerini (en az bir köşesi etkilenen) indekssiz geometriye açar; sonuç önbelleğe alınır. */
  private regionFor(key: string, tools: readonly NoseToolId[]): { geometry: BufferGeometry; source: Uint32Array } {
    const cached = this.cache.get(key);
    if (cached) return cached;

    const index = this.surface.index.array as ArrayLike<number>;
    const vertexCount = this.surface.position.count;
    const combined = new Float32Array(vertexCount);
    for (const tool of tools) {
      const w = this.weights[tool];
      for (let i = 0; i < vertexCount; i++) if (w[i]! > combined[i]!) combined[i] = w[i]!;
    }

    const corners: number[] = [];
    for (let t = 0; t + 2 < index.length; t += 3) {
      const a = index[t]!;
      const b = index[t + 1]!;
      const c = index[t + 2]!;
      if (Math.max(combined[a]!, combined[b]!, combined[c]!) >= MIN_WEIGHT) corners.push(a, b, c);
    }

    const source = Uint32Array.from(corners);
    const count = source.length;
    const bary = new Float32Array(count * 3);
    const weight = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      bary[i * 3 + (i % 3)] = 1;
      weight[i] = combined[source[i]!]!;
    }
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new BufferAttribute(new Float32Array(count * 3), 3).setUsage(35048));
    geometry.setAttribute('normal', new BufferAttribute(new Float32Array(count * 3), 3).setUsage(35048));
    geometry.setAttribute('bary', new BufferAttribute(bary, 3));
    geometry.setAttribute('weight', new BufferAttribute(weight, 1));
    const entry = { geometry, source };
    this.cache.set(key, entry);
    return entry;
  }
}

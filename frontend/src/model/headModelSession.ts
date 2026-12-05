import {
  Box3,
  BufferAttribute,
  BufferGeometry,
  Material,
  Matrix4,
  Mesh,
  MeshStandardMaterial,
  Object3D,
  Sphere,
  Texture,
  type InterleavedBufferAttribute,
} from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { HeadGeometryInput, NoseEditor, NoseEditorMetadata, NoseParameters } from '@/contracts';
import { config } from '@/config';
import { AppError } from '@/core/errors';
import { errorManager } from '@/core/errorManager';
import {
  applyNoseParameters,
  createNoseEditor,
  createPlaceholderRig,
  fetchNoseRig,
  ZERO_PARAMETERS,
} from '@/nose';
import type { ReconstructionResponse } from '@/services/api/reconstructionApi';

export type InstanceKind = 'original' | 'edited';
type GeometryListener = () => void;

/**
 * Bir kişiye ait yüklenmiş dokulu kafa.
 *  - `glbBytes`: HTTP'den gelen ham baytlar (dışa aktarmada aynen verilir)
 *  - `originalGeometry`: hiç değişmeyen başlangıç yüzeyi (öncesi görünümü, sıfırlama)
 *  - `editedGeometry`: kaydırıcı değerlerinden Alperen'in modülüyle hesaplanan yüzey
 */
export class HeadModelSession {
  private readonly listeners = new Set<GeometryListener>();
  private pendingParameters: NoseParameters | null = null;
  private frameHandle = 0;
  private disposed = false;
  readonly bounds: Sphere;

  private constructor(
    readonly reconstructionId: string,
    readonly metadata: NoseEditorMetadata,
    readonly glbBytes: ArrayBuffer,
    readonly source: ReconstructionResponse['source'],
    readonly placeholderRig: boolean,
    private readonly scene: Object3D,
    private readonly originalGeometry: BufferGeometry,
    private readonly editedGeometry: BufferGeometry,
    private readonly renderToTemplate: Uint32Array,
    private readonly editor: NoseEditor,
  ) {
    this.bounds = new Box3().setFromBufferAttribute(originalGeometry.getAttribute('position') as BufferAttribute)
      .getBoundingSphere(new Sphere());
  }

  /** GLB'yi açar, sözleşmeyi doğrular ve burun editörünü kurar. */
  static async create(result: ReconstructionResponse): Promise<HeadModelSession> {
    const gltfScene = await parseGlb(result.originalGlb);
    const head = gltfScene.getObjectByName('Head');
    if (!(head instanceof Mesh) || !(head.geometry instanceof BufferGeometry)) {
      throw new AppError({ code: 'MODEL_LOAD_FAILED', message: 'GLB içinde tek primitive’li "Head" düğümü bulunamadı.' });
    }

    const metadata = readMetadata(head);
    if (result.source === 'api' && metadata.reconstruction_id.toLowerCase() !== result.reconstructionId) {
      throw new AppError({
        code: 'MODEL_LOAD_FAILED',
        message: 'GLB kimliği ile X-Reconstruction-Id başlığı eşleşmiyor.',
        reconstructionId: result.reconstructionId,
      });
    }
    warnIfTransformed(head);

    const input = extractGeometryInput(head.geometry, metadata);
    const { rig, placeholder } = await loadRig(metadata);

    let editor: NoseEditor;
    try {
      editor = createNoseEditor(input, rig);
      const probe = applyNoseParameters(editor, ZERO_PARAMETERS);
      if (probe.length !== input.basePositions.length) throw new Error('Editör çıktısının uzunluğu 3·N değil.');
    } catch (cause) {
      throw new AppError({
        code: 'EDITOR_INIT_FAILED',
        message: `Burun düzenleme modülü başlatılamadı: ${(cause as Error).message}`,
        cause,
      });
    }

    const uv = head.geometry.getAttribute('uv') as BufferAttribute | InterleavedBufferAttribute | undefined;
    const uvArray = uv ? flattenAttribute(uv) : null;
    const originalGeometry = buildGeometry(input.basePositions, uvArray, input.triangleIndices);
    const editedGeometry = buildGeometry(new Float32Array(input.basePositions), uvArray, input.triangleIndices);
    const templateCount = metadata.template_vertex_count;
    computeSeamAwareNormals(originalGeometry, input.renderToTemplate, templateCount);
    computeSeamAwareNormals(editedGeometry, input.renderToTemplate, templateCount);

    tuneMaterials(gltfScene);
    const previousGeometry = head.geometry;
    head.geometry = originalGeometry;
    previousGeometry.dispose();

    const reconstructionId = result.source === 'api' ? result.reconstructionId : metadata.reconstruction_id.toLowerCase();
    return new HeadModelSession(
      reconstructionId,
      metadata,
      result.originalGlb,
      result.source,
      placeholder,
      gltfScene,
      originalGeometry,
      editedGeometry,
      input.renderToTemplate,
      editor,
    );
  }

  /** Sahneye eklenecek bağımsız kopya. Geometri ve malzemeler paylaşılır (bellek bir kez). */
  createInstance(kind: InstanceKind): Object3D {
    const instance = this.scene.clone(true);
    const head = instance.getObjectByName('Head') as Mesh;
    head.geometry = kind === 'original' ? this.originalGeometry : this.editedGeometry;
    head.frustumCulled = false;
    return instance;
  }

  /** Aynı karede gelen kaydırıcı değerlerini birleştirir; hesap kare başına bir kez yapılır. */
  scheduleApply(parameters: NoseParameters): void {
    this.pendingParameters = parameters;
    if (this.frameHandle || this.disposed) return;
    this.frameHandle = requestAnimationFrame(() => {
      this.frameHandle = 0;
      const next = this.pendingParameters;
      this.pendingParameters = null;
      if (next) this.apply(next);
    });
  }

  /** Altı değerin tamamından yüzeyi baştan hesaplar (önceki kareye fark eklenmez). */
  apply(parameters: NoseParameters): void {
    if (this.disposed) return;
    try {
      const output = applyNoseParameters(this.editor, parameters);
      const position = this.editedGeometry.getAttribute('position') as BufferAttribute;
      (position.array as Float32Array).set(output);
      position.needsUpdate = true;
      computeSeamAwareNormals(this.editedGeometry, this.renderToTemplate, this.metadata.template_vertex_count);
      this.editedGeometry.computeBoundingSphere();
      this.editedGeometry.computeBoundingBox();
      for (const listener of [...this.listeners]) listener();
    } catch (error) {
      errorManager.report(error, { context: 'noseEditor.apply' });
    }
  }

  onGeometryChange(listener: GeometryListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  get glbFileName(): string {
    return `${this.reconstructionId}_original.glb`;
  }

  get changesFileName(): string {
    return `${this.reconstructionId}_changes.json`;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.frameHandle);
    this.listeners.clear();
    const materials = new Set<Material>();
    const textures = new Set<Texture>();
    this.scene.traverse((object) => {
      if (!(object instanceof Mesh)) return;
      object.geometry.dispose();
      for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
        materials.add(material);
        for (const value of Object.values(material)) if (value instanceof Texture) textures.add(value);
      }
    });
    this.editedGeometry.dispose();
    this.originalGeometry.dispose();
    materials.forEach((m) => m.dispose());
    textures.forEach((t) => t.dispose());
  }
}

// ---------------------------------------------------------------- Yardımcılar

function parseGlb(bytes: ArrayBuffer): Promise<Object3D> {
  return new Promise((resolve, reject) => {
    // Orijinal baytlar dışa aktarma için saklandığından ayrıştırıcıya kopyası verilir.
    new GLTFLoader().parse(
      bytes.slice(0),
      '',
      (gltf) => resolve(gltf.scene),
      (cause) => reject(new AppError({ code: 'MODEL_LOAD_FAILED', message: 'GLB dosyası okunamadı.', cause })),
    );
  });
}

function readMetadata(head: Mesh): NoseEditorMetadata {
  const raw = head.userData?.nose_editor as Partial<NoseEditorMetadata> | undefined;
  const fail = (detail: string): never => {
    throw new AppError({ code: 'MODEL_LOAD_FAILED', message: `GLB düzenleme bilgisi geçersiz: ${detail}` });
  };
  if (!raw || typeof raw !== 'object') fail('nodes[Head].extras.nose_editor yok.');
  const m = raw as Partial<NoseEditorMetadata>;
  if (m.contract_version !== '1.0') fail(`contract_version=${String(m.contract_version)}`);
  if (m.topology_id !== 'flame2023_open_v1') fail(`topology_id=${String(m.topology_id)}`);
  if (m.rig_id !== 'nose_v1') fail(`rig_id=${String(m.rig_id)}`);
  if (typeof m.reconstruction_id !== 'string' || !m.reconstruction_id) fail('reconstruction_id yok.');
  if (!Number.isInteger(m.template_vertex_count) || m.template_vertex_count! <= 0) fail('template_vertex_count geçersiz.');
  if (!Array.isArray(m.render_to_template)) fail('render_to_template dizi değil.');
  if (m.scale_source !== 'template_estimate' && m.scale_source !== 'measured_reference') fail('scale_source geçersiz.');
  return m as NoseEditorMetadata;
}

function extractGeometryInput(geometry: BufferGeometry, metadata: NoseEditorMetadata): HeadGeometryInput {
  const position = geometry.getAttribute('position') as BufferAttribute | InterleavedBufferAttribute | undefined;
  if (!position || position.itemSize !== 3) {
    throw new AppError({ code: 'MODEL_LOAD_FAILED', message: 'Head düğümünde POSITION verisi yok.' });
  }
  const basePositions = flattenAttribute(position);
  const vertexCount = position.count;

  let triangleIndices: Uint32Array;
  if (geometry.index) {
    triangleIndices = Uint32Array.from(geometry.index.array as ArrayLike<number>); // 16 bit → 32 bit
  } else {
    triangleIndices = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) triangleIndices[i] = i;
  }

  if (metadata.render_to_template.length !== vertexCount) {
    throw new AppError({
      code: 'MODEL_LOAD_FAILED',
      message: `render_to_template uzunluğu (${metadata.render_to_template.length}) köşe sayısına (${vertexCount}) eşit değil.`,
    });
  }
  const renderToTemplate = Uint32Array.from(metadata.render_to_template);
  return { basePositions, triangleIndices, renderToTemplate, metadata };
}

/** İç içe geçirilmiş (interleaved) veya normalize öznitelikleri düz Float32Array'e açar. */
function flattenAttribute(attribute: BufferAttribute | InterleavedBufferAttribute): Float32Array {
  const { count, itemSize } = attribute;
  const out = new Float32Array(count * itemSize);
  for (let i = 0; i < count; i++) {
    out[i * itemSize] = attribute.getX(i);
    if (itemSize > 1) out[i * itemSize + 1] = attribute.getY(i);
    if (itemSize > 2) out[i * itemSize + 2] = attribute.getZ(i);
    if (itemSize > 3) out[i * itemSize + 3] = attribute.getW(i);
  }
  return out;
}

function buildGeometry(positions: Float32Array, uv: Float32Array | null, index: Uint32Array): BufferGeometry {
  const geometry = new BufferGeometry();
  const position = new BufferAttribute(positions, 3);
  position.setUsage(35048 /* DynamicDrawUsage */);
  geometry.setAttribute('position', position);
  geometry.setAttribute('normal', new BufferAttribute(new Float32Array(positions.length), 3));
  if (uv) geometry.setAttribute('uv', new BufferAttribute(uv, 2));
  geometry.setIndex(new BufferAttribute(index, 1));
  geometry.computeBoundingSphere();
  geometry.computeBoundingBox();
  return geometry;
}

const normalScratch = new Map<number, Float32Array>();

/**
 * Normalleri hesaplar ve aynı şablon köşesine ait render köşelerinde (UV dikişi) ortalar.
 * Böylece dikişte ışık kırığı oluşmaz ve öncesi/sonrası aynı yöntemle gölgelenir.
 */
function computeSeamAwareNormals(geometry: BufferGeometry, renderToTemplate: Uint32Array, templateCount: number): void {
  geometry.computeVertexNormals();
  const normal = geometry.getAttribute('normal') as BufferAttribute;
  const n = normal.array as Float32Array;
  let accumulator = normalScratch.get(templateCount);
  if (!accumulator) {
    accumulator = new Float32Array(templateCount * 3);
    normalScratch.set(templateCount, accumulator);
  }
  accumulator.fill(0);
  for (let i = 0; i < renderToTemplate.length; i++) {
    const t = renderToTemplate[i]! * 3;
    accumulator[t] += n[i * 3]!;
    accumulator[t + 1] += n[i * 3 + 1]!;
    accumulator[t + 2] += n[i * 3 + 2]!;
  }
  for (let i = 0; i < renderToTemplate.length; i++) {
    const t = renderToTemplate[i]! * 3;
    const x = accumulator[t]!;
    const y = accumulator[t + 1]!;
    const z = accumulator[t + 2]!;
    const length = Math.hypot(x, y, z) || 1;
    n[i * 3] = x / length;
    n[i * 3 + 1] = y / length;
    n[i * 3 + 2] = z / length;
  }
  normal.needsUpdate = true;
}

/** Fotoğraf dokusu zaten ışık içerdiğinden yüzey mat ve metalsiz çizilir. */
function tuneMaterials(root: Object3D): void {
  root.traverse((object) => {
    if (!(object instanceof Mesh)) return;
    for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
      if (material instanceof MeshStandardMaterial) {
        material.metalness = 0;
        material.roughness = Math.max(material.roughness, 0.85);
        material.envMapIntensity = 0;
        material.needsUpdate = true;
      }
    }
  });
}

function warnIfTransformed(head: Object3D): void {
  head.updateWorldMatrix(true, false);
  const identity = new Matrix4();
  const isIdentity = head.matrixWorld.elements.every((value, i) => Math.abs(value - identity.elements[i]!) < 1e-6);
  if (!isIdentity) console.warn('Sözleşme: Head ve atalarının dönüşümü birim olmalı. GLB bu kurala uymuyor.');
}

async function loadRig(metadata: NoseEditorMetadata) {
  const rig = await fetchNoseRig(config.noseRigUrl);
  if (rig) return { rig, placeholder: false };
  if (!config.isDev) {
    throw new AppError({
      code: 'EDITOR_INIT_FAILED',
      message: `Burun rig dosyası bulunamadı (${config.noseRigUrl}).`,
    });
  }
  errorManager.warn('Burun rig dosyası henüz yok; araçlar geometriyi değiştirmeyecek (geliştirme modu).');
  return { rig: createPlaceholderRig(metadata), placeholder: true };
}

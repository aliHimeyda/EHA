import {
  Box3,
  BufferAttribute,
  BufferGeometry,
  Color,
  Material,
  Matrix4,
  Mesh,
  MeshStandardMaterial,
  Object3D,
  Sphere,
  SRGBColorSpace,
  Texture,
  type InterleavedBufferAttribute,
} from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { HeadGeometryInput, NoseEditorMetadata, NoseParameters, NoseToolId } from '@/contracts';
import { config } from '@/config';
import { AppError } from '@/core/errors';
import { errorManager } from '@/core/errorManager';
import {
  applyNoseParameters,
  BUNDLED_NOSE_RIG,
  createNoseEditor,
  fetchNoseRig,
  ZERO_PARAMETERS,
  type NoseEditor,
  type NoseRig,
} from '@/nose';
import type { ReconstructionResponse } from '@/services/api/reconstructionApi';
import { collectDetailBindings, applyDetailDelta, type DetailBinding, type DetailShaping } from './detailBindings';

export type InstanceKind = 'original' | 'edited';
type GeometryListener = () => void;

/** Düzenlenen yüzeyin GPU tamponları (vurgulama katmanı canlı konumları buradan okur). */
export interface EditedSurface {
  position: BufferAttribute;
  normal: BufferAttribute;
  index: BufferAttribute;
}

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
    readonly placeholderRig: boolean,
    private readonly scene: Object3D,
    private readonly originalGeometry: BufferGeometry,
    private readonly editedGeometry: BufferGeometry,
    private readonly editor: NoseEditor,
    /** Her aracın render köşesi başına etki ağırlığı (0–1), rig bölgelerinden. */
    readonly toolWeights: Readonly<Record<NoseToolId, Float32Array>>,
    private readonly detailBindings: DetailBinding[],
  ) {
    this.bounds = (detailBindings.length ? new Box3().setFromObject(scene)
      : new Box3().setFromBufferAttribute(originalGeometry.getAttribute('position') as BufferAttribute)).getBoundingSphere(new Sphere());
  }

  /** GLB'yi açar, sözleşmeyi doğrular ve burun editörünü kurar. */
  static async create(result: ReconstructionResponse): Promise<HeadModelSession> {
    const gltfScene = await parseGlb(result.originalGlb);
    const head = gltfScene.getObjectByName('Head');
    if (!(head instanceof Mesh) || !(head.geometry instanceof BufferGeometry)) {
      throw new AppError({ code: 'MODEL_LOAD_FAILED', message: 'GLB içinde tek primitive’li "Head" düğümü bulunamadı.' });
    }

    const metadata = readMetadata(head);
    if (metadata.reconstruction_id.toLowerCase() !== result.reconstructionId) {
      throw new AppError({
        code: 'MODEL_LOAD_FAILED',
        message: 'GLB kimliği ile X-Reconstruction-Id başlığı eşleşmiyor.',
        reconstructionId: result.reconstructionId,
      });
    }
    warnIfTransformed(head);

    const input = extractGeometryInput(head.geometry, metadata);
    const rig = await loadRig();
    const toolWeights = renderWeights(rig, input.renderToTemplate);
    linearizeVertexColors(gltfScene);
    const detailBindings = collectDetailBindings(gltfScene, input.basePositions.length / 3);
    if (head.userData.eha_edit_proxy && !detailBindings.length) {
      throw new AppError({ code: 'MODEL_LOAD_FAILED', message: 'V20 ayrıntılı yüzey bağlantıları bulunamadı.' });
    }
    if (detailBindings.length) head.visible = false;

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
    // Öncesi ve sonrası aynı (dikişte kesintisiz) normal hesabıyla gölgelenir; sıfırda fark görünmez.
    writeNormals(editor, originalGeometry, input.basePositions);
    writeNormals(editor, editedGeometry, input.basePositions);

    tuneMaterials(gltfScene);
    const previousGeometry = head.geometry;
    head.geometry = originalGeometry;
    previousGeometry.dispose();

    return new HeadModelSession(
      result.reconstructionId,
      metadata,
      result.originalGlb,
      false,
      gltfScene,
      originalGeometry,
      editedGeometry,
      editor,
      toolWeights,
      detailBindings,
    );
  }

  get editedSurface(): EditedSurface {
    const geometry = this.editedGeometry;
    return {
      position: geometry.getAttribute('position') as BufferAttribute,
      normal: geometry.getAttribute('normal') as BufferAttribute,
      index: geometry.index!,
    };
  }

  /** Sahneye eklenecek bağımsız kopya. Geometri ve malzemeler paylaşılır (bellek bir kez). */
  createInstance(kind: InstanceKind): Object3D {
    const instance = this.scene.clone(true);
    const head = instance.getObjectByName('Head') as Mesh;
    head.geometry = kind === 'original' ? this.originalGeometry : this.editedGeometry;
    head.frustumCulled = false;
    for (const binding of this.detailBindings) {
      const mesh = instance.getObjectByName(binding.name);
      if (mesh instanceof Mesh) mesh.geometry = kind === 'original' ? binding.original : binding.edited;
    }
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
      // Kemersiz vekil önce hesaplanır (editör çıktı tamponunu yeniden kullanır, kopya alınır).
      const withoutHump = parameters.dorsal_hump < 0 && this.detailBindings.length
        ? applyNoseParameters(this.editor, { ...parameters, dorsal_hump: 0 }).slice() : null;
      const output = applyNoseParameters(this.editor, parameters);
      const position = this.editedGeometry.getAttribute('position') as BufferAttribute;
      (position.array as Float32Array).set(output);
      position.needsUpdate = true;
      writeNormals(this.editor, this.editedGeometry, output);
      const proxyBase = this.originalGeometry.getAttribute('position').array as Float32Array;
      const anchors = this.editor.anchorPositions(proxyBase);
      const shaping: DetailShaping = {
        withoutHump: withoutHump ?? output, hump: parameters.dorsal_hump,
        humpDirection: this.editor.frame.humpDirection, nasion: anchors.nasion, noseTip: anchors.nose_tip,
      };
      for (const binding of this.detailBindings) applyDetailDelta(binding, proxyBase, output, shaping);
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
    this.detailBindings.forEach((binding) => binding.edited.dispose());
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

/** Burun modülünün dikiş duyarlı normallerini geometrinin normal tamponuna yazar. */
function writeNormals(editor: NoseEditor, geometry: BufferGeometry, positions: Float32Array): void {
  const normal = geometry.getAttribute('normal') as BufferAttribute;
  editor.computeNormals(positions, normal.array as Float32Array);
  normal.needsUpdate = true;
}

/**
 * GLB köşe renkleri (COLOR_0) fotoğraftan gelen sRGB baytlarıdır; three.js bunları doğrusal (linear) okur
 * ve çıktıda bir kez daha sRGB'ye çevirir, yüz soluk görünür. Bir kez doğrusala çevrilir.
 */
function linearizeVertexColors(root: Object3D): void {
  const color = new Color();
  root.traverse((object) => {
    if (!(object instanceof Mesh) || object.userData.ehaColorsLinear) return;
    const attribute = object.geometry.getAttribute('color');
    if (!attribute) return;
    const linear = new Float32Array(attribute.count * attribute.itemSize);
    for (let i = 0; i < attribute.count; i++) {
      color.setRGB(attribute.getX(i), attribute.getY(i), attribute.getZ(i), SRGBColorSpace);
      linear[i * attribute.itemSize] = color.r;
      linear[i * attribute.itemSize + 1] = color.g;
      linear[i * attribute.itemSize + 2] = color.b;
      if (attribute.itemSize === 4) linear[i * 4 + 3] = attribute.getW(i);
    }
    object.geometry.setAttribute('color', new BufferAttribute(linear, attribute.itemSize));
    object.userData.ehaColorsLinear = true;
  });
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
        if (material.map) material.map.anisotropy = 8;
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

/** Rig bölgelerindeki (şablon köşesi) ağırlıkları render köşelerine taşır; dikiş kopyaları aynı değeri alır. */
function renderWeights(rig: NoseRig, renderToTemplate: Uint32Array): Record<NoseToolId, Float32Array> {
  const out = {} as Record<NoseToolId, Float32Array>;
  for (const tool of Object.keys(rig.regions) as NoseToolId[]) {
    const region = rig.regions[tool];
    const template = new Float32Array(rig.template_vertex_count);
    region.vertex_ids.forEach((id, k) => {
      if (id < template.length) template[id] = region.weights[k] ?? 0;
    });
    const weights = new Float32Array(renderToTemplate.length);
    for (let i = 0; i < weights.length; i++) weights[i] = template[renderToTemplate[i]!] ?? 0;
    out[tool] = weights;
  }
  return out;
}

/**
 * Rig nose-editor paketiyle birlikte gelir. VITE_NOSE_RIG_URL verilmişse önce o dosya denenir;
 * okunamazsa uyarı verilip paketteki rig ile devam edilir.
 */
async function loadRig(): Promise<NoseRig> {
  if (!config.noseRigUrl) return BUNDLED_NOSE_RIG;
  const rig = await fetchNoseRig(config.noseRigUrl);
  if (rig) return rig;
  errorManager.warn(`Rig dosyası okunamadı (${config.noseRigUrl}); paketteki rig kullanılıyor.`);
  return BUNDLED_NOSE_RIG;
}

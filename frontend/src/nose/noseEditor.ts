import type {
  HeadGeometryInput,
  NoseEditor,
  NoseParameters,
  NoseRig,
} from '@/contracts';
import { TOOL_SPECS } from './toolSpecs';

/**
 * ⚠️ YER TUTUCU — Alperen'in deformasyon modülü gelene kadar kullanılır.
 *
 * Sözleşme §6'daki doğrulamaları yapar (sürüm, topoloji, rig, köşe sayısı, eşleme, sayısal geçerlilik)
 * ve parametreleri denetler; ancak geometriyi DEĞİŞTİRMEZ, başlangıç konumlarını döndürür.
 * Alperen kendi `createNoseEditor` / `applyNoseParameters` uygulamasını bu dosyanın yerine koyar;
 * imzalar değişmediği için Ali'nin kodunda başka değişiklik gerekmez.
 */

export class NoseEditorInitError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'NoseEditorInitError';
  }
}

export function createNoseEditor(input: HeadGeometryInput, rig: NoseRig): NoseEditor {
  const { metadata, basePositions, renderToTemplate, triangleIndices } = input;

  if (metadata.contract_version !== '1.0' || rig.contract_version !== '1.0') {
    throw new NoseEditorInitError('Sözleşme sürümü desteklenmiyor.');
  }
  if (metadata.topology_id !== rig.topology_id) {
    throw new NoseEditorInitError(`Topoloji uyuşmuyor: ${metadata.topology_id} ≠ ${rig.topology_id}`);
  }
  if (metadata.rig_id !== rig.rig_id) {
    throw new NoseEditorInitError(`Rig uyuşmuyor: ${metadata.rig_id} ≠ ${rig.rig_id}`);
  }
  if (metadata.template_vertex_count !== rig.template_vertex_count) {
    throw new NoseEditorInitError('Şablon köşe sayısı rig dosyasıyla uyuşmuyor.');
  }
  if (basePositions.length % 3 !== 0) {
    throw new NoseEditorInitError('Köşe konumları XYZ üçlülerinden oluşmuyor.');
  }
  const renderVertexCount = basePositions.length / 3;
  if (renderToTemplate.length !== renderVertexCount) {
    throw new NoseEditorInitError('render_to_template uzunluğu köşe sayısına eşit değil.');
  }
  for (let i = 0; i < renderToTemplate.length; i++) {
    if (renderToTemplate[i]! >= metadata.template_vertex_count) {
      throw new NoseEditorInitError(`render_to_template[${i}] şablon aralığının dışında.`);
    }
  }
  for (let i = 0; i < basePositions.length; i++) {
    if (!Number.isFinite(basePositions[i]!)) {
      throw new NoseEditorInitError('Köşe konumlarında sonlu olmayan değer var.');
    }
  }
  for (let i = 0; i < triangleIndices.length; i++) {
    if (triangleIndices[i]! >= renderVertexCount) {
      throw new NoseEditorInitError('Üçgen indeksi köşe sayısını aşıyor.');
    }
  }

  const base = new Float32Array(basePositions);
  const output = new Float32Array(base.length);

  return {
    apply(parameters: Readonly<NoseParameters>): Float32Array {
      validateParameters(parameters);
      // TODO(Alperen): bölge ağırlıklarıyla deformasyon. Sıra: dört yerel şekil → tip_rotation → tip_projection.
      output.set(base);
      return output;
    },
  };
}

export function applyNoseParameters(
  editor: NoseEditor,
  parameters: Readonly<NoseParameters>,
): Float32Array {
  return editor.apply(parameters);
}

function validateParameters(parameters: Readonly<NoseParameters>): void {
  for (const spec of TOOL_SPECS) {
    const value = parameters[spec.id];
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new RangeError(`${spec.id} parametresi eksik veya sonlu değil.`);
    }
  }
}

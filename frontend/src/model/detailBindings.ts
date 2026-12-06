import { BufferAttribute, BufferGeometry, Mesh, Object3D } from 'three';

export interface DetailBinding {
  name: string;
  original: BufferGeometry;
  edited: BufferGeometry;
  base: Float32Array;
  ids: Float32Array;
  weights: Float32Array;
}

/** Dense appearance keeps its own base shape; FLAME contributes only editing deltas. */
export function collectDetailBindings(root: Object3D, proxyVertexCount: number): DetailBinding[] {
  const bindings: DetailBinding[] = [];
  root.traverse((object) => {
    if (!(object instanceof Mesh)) return;
    const ids = object.geometry.getAttribute('_eha_bind_ids');
    const weights = object.geometry.getAttribute('_eha_bind_weights');
    if (!ids && !weights) return;
    const position = object.geometry.getAttribute('position');
    if (!ids || !weights || ids.itemSize !== 3 || weights.itemSize !== 3
      || ids.count !== position.count || weights.count !== position.count) throw new Error('V20 yüzey bağlantısı eksik.');
    const indexArray = new Float32Array(ids.count * 3);
    const weightArray = new Float32Array(weights.count * 3);
    const base = new Float32Array(position.count * 3);
    for (let i = 0; i < ids.count; i++) {
      let total = 0;
      for (let j = 0; j < 3; j++) {
        const id = ids.getComponent(i, j), w = weights.getComponent(i, j);
        if (!Number.isInteger(id) || id < 0 || id >= proxyVertexCount || !Number.isFinite(w) || w < -.0001 || w > 1.0001) {
          throw new Error('V20 yüzey bağlantısında geçersiz köşe/ağırlık.');
        }
        indexArray[i * 3 + j] = id;
        weightArray[i * 3 + j] = w;
        base[i * 3 + j] = position.getComponent(i, j);
        total += w;
      }
      if (Math.abs(total - 1) > .001) throw new Error('V20 yüzey ağırlıkları toplamı geçersiz.');
    }
    bindings.push({ name: object.name, original: object.geometry, edited: object.geometry.clone(), base,
      ids: indexArray, weights: weightArray });
  });
  return bindings;
}

export function applyDetailDelta(binding: DetailBinding, proxyBase: Float32Array, proxyEdited: Float32Array): void {
  const position = binding.edited.getAttribute('position') as BufferAttribute;
  const output = position.array as Float32Array;
  let changed = false;
  for (let v = 0; v < binding.base.length / 3; v++) {
    for (let axis = 0; axis < 3; axis++) {
      let delta = 0;
      for (let k = 0; k < 3; k++) {
        const id = binding.ids[v * 3 + k]! * 3 + axis;
        delta += binding.weights[v * 3 + k]! * (proxyEdited[id]! - proxyBase[id]!);
      }
      output[v * 3 + axis] = binding.base[v * 3 + axis]! + delta;
      changed ||= delta !== 0;
    }
  }
  position.needsUpdate = true;
  if (changed) binding.edited.computeVertexNormals();
  else if (binding.original.getAttribute('normal')) {
    const normal = binding.edited.getAttribute('normal') as BufferAttribute;
    normal.copy(binding.original.getAttribute('normal') as BufferAttribute);
    normal.needsUpdate = true;
  }
  binding.edited.computeBoundingSphere();
}

import { BufferAttribute, BufferGeometry, Mesh, Object3D } from 'three';

export interface DetailBinding {
  name: string;
  original: BufferGeometry;
  edited: BufferGeometry;
  base: Float32Array;
  ids: Float32Array;
  weights: Float32Array;
  /** Burun çevresi komşuluk tablosu (ilk şekillendirmede bir kez kurulur). */
  neighbourhood?: Neighbourhood;
}

interface Neighbourhood {
  verts: Int32Array; start: Int32Array; list: Int32Array; inside: Uint8Array;
  /** Burun çevresine dokunan üçgenler, köşe → yerel sıra, özgün alan ağırlıklı normal toplamı. */
  faces: Int32Array; local: Int32Array; baseSum: Float64Array;
}

/**
 * Görünen yüzeyde anatomik şekillendirme (FLAME yalnız yön verir):
 *  - Kemer azaltma sırtı en fazla burun kökü (nasion) ile burun ucu arasındaki düz çizgiye indirir;
 *    sırt asla içe göçmez (eyer burun oluşmaz).
 *  - Yer değiştirme alanı burun çevresinde yüzey üzerinde yumuşatılır; FLAME üçgen ve bölge
 *    kenarlarından gelen kırık/çizgi izleri kalmaz.
 */
export interface DetailShaping {
  /** dorsal_hump = 0 ile hesaplanmış vekil (proxy) konumları. */
  withoutHump: Float32Array;
  hump: number;
  humpDirection: readonly [number, number, number];
  nasion: readonly [number, number, number];
  noseTip: readonly [number, number, number];
}

const SHAPE_RADIUS_M = 0.04;
const SMOOTH_ITERATIONS = 40;
const HUMP_ALLOWANCE_M = 0.0003;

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

function proxyDelta(binding: DetailBinding, v: number, axis: number, proxyBase: Float32Array, proxyEdited: Float32Array): number {
  let delta = 0;
  for (let k = 0; k < 3; k++) {
    const id = binding.ids[v * 3 + k]! * 3 + axis;
    delta += binding.weights[v * 3 + k]! * (proxyEdited[id]! - proxyBase[id]!);
  }
  return delta;
}

function buildNeighbourhood(binding: DetailBinding, tip: readonly [number, number, number]): Neighbourhood {
  const n = binding.base.length / 3, inside = new Uint8Array(n), b = binding.base;
  const verts: number[] = [];
  for (let v = 0; v < n; v++) {
    const dx = b[3 * v]! - tip[0], dy = b[3 * v + 1]! - tip[1], dz = b[3 * v + 2]! - tip[2];
    if (dx * dx + dy * dy + dz * dz < SHAPE_RADIUS_M * SHAPE_RADIUS_M) { inside[v] = 1; verts.push(v); }
  }
  const index = binding.original.index;
  const count = new Int32Array(n + 1);
  const tri = index ? (index.array as ArrayLike<number>) : Array.from({ length: n }, (_, i) => i);
  for (let f = 0; f + 2 < tri.length; f += 3) {
    for (let e = 0; e < 3; e++) {
      const a = tri[f + e]!, c = tri[f + (e + 1) % 3]!;
      if (inside[a]) count[a + 1]!++;
      if (inside[c]) count[c + 1]!++;
    }
  }
  for (let v = 0; v < n; v++) count[v + 1]! += count[v]!;
  const list = new Int32Array(count[n]!), fill = count.slice(0, n);
  for (let f = 0; f + 2 < tri.length; f += 3) {
    for (let e = 0; e < 3; e++) {
      const a = tri[f + e]!, c = tri[f + (e + 1) % 3]!;
      if (inside[a]) list[fill[a]!++] = c;
      if (inside[c]) list[fill[c]!++] = a;
    }
  }
  const faces: number[] = [];
  for (let f = 0; f + 2 < tri.length; f += 3) {
    if (inside[tri[f]!] || inside[tri[f + 1]!] || inside[tri[f + 2]!]) faces.push(tri[f]!, tri[f + 1]!, tri[f + 2]!);
  }
  const local = new Int32Array(n).fill(-1);
  verts.forEach((v, j) => { local[v] = j; });
  const hood = { verts: Int32Array.from(verts), start: count, list, inside, faces: Int32Array.from(faces), local,
    baseSum: new Float64Array(3 * verts.length) };
  faceNormalSum(hood, b, hood.baseSum);
  return hood;
}

/** Alan ağırlıklı üçgen normali toplamı (yalnız burun çevresi köşeleri). */
function faceNormalSum(hood: Neighbourhood, p: ArrayLike<number>, out: Float64Array): void {
  out.fill(0);
  const f = hood.faces;
  for (let i = 0; i < f.length; i += 3) {
    const a = 3 * f[i]!, b = 3 * f[i + 1]!, c = 3 * f[i + 2]!;
    const e1x = p[b]! - p[a]!, e1y = p[b + 1]! - p[a + 1]!, e1z = p[b + 2]! - p[a + 2]!;
    const e2x = p[c]! - p[a]!, e2y = p[c + 1]! - p[a + 1]!, e2z = p[c + 2]! - p[a + 2]!;
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    for (const v of [f[i]!, f[i + 1]!, f[i + 2]!]) {
      const j = hood.local[v]!;
      if (j < 0) continue;
      out[3 * j]! += nx; out[3 * j + 1]! += ny; out[3 * j + 2]! += nz;
    }
  }
}

/**
 * Normaller baştan hesaplanmaz: GLB'deki özgün normal korunur, yalnız burun çevresinde şekil
 * değişiminin getirdiği fark eklenir. Taranmış yüzeyde ters/çakışık üçgenler olduğundan tüm
 * kafayı yeniden hesaplamak alında ve saçta nokta nokta parlak lekeler yapıyordu.
 */
function updateNormals(binding: DetailBinding, hood: Neighbourhood, positions: Float32Array): void {
  const original = binding.original.getAttribute('normal') as BufferAttribute | undefined;
  if (!original) { binding.edited.computeVertexNormals(); return; }
  const normal = binding.edited.getAttribute('normal') as BufferAttribute;
  normal.copy(original);
  const out = normal.array as Float32Array, src = original.array as ArrayLike<number>;
  const now = new Float64Array(3 * hood.verts.length);
  faceNormalSum(hood, positions, now);
  for (let j = 0; j < hood.verts.length; j++) {
    const v = 3 * hood.verts[j]!;
    const bx = hood.baseSum[3 * j]!, by = hood.baseSum[3 * j + 1]!, bz = hood.baseSum[3 * j + 2]!;
    const scale = Math.hypot(bx, by, bz);
    if (scale < 1e-20) continue;
    const x = src[v]! + (now[3 * j]! - bx) / scale, y = src[v + 1]! + (now[3 * j + 1]! - by) / scale, z = src[v + 2]! + (now[3 * j + 2]! - bz) / scale;
    const l = Math.hypot(x, y, z);
    if (l < 1e-12) continue;
    out[v] = x / l; out[v + 1] = y / l; out[v + 2] = z / l;
  }
  normal.needsUpdate = true;
}

export function applyDetailDelta(binding: DetailBinding, proxyBase: Float32Array, proxyEdited: Float32Array,
  shaping?: DetailShaping): void {
  if (shaping) { applyShaped(binding, proxyBase, proxyEdited, shaping); return; }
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

function applyShaped(binding: DetailBinding, proxyBase: Float32Array, proxyEdited: Float32Array, shaping: DetailShaping): void {
  const hood = binding.neighbourhood ??= buildNeighbourhood(binding, shaping.noseTip);
  const b = binding.base, n = b.length / 3;
  const position = binding.edited.getAttribute('position') as BufferAttribute;
  const output = position.array as Float32Array;
  output.set(b);
  const d = new Float64Array(3 * n);
  const [hx, hy, hz] = shaping.humpDirection, [nx, ny, nz] = shaping.nasion;
  let changed = false;
  for (let v = 0; v < n; v++) {
    let any = false;
    for (let axis = 0; axis < 3; axis++) {
      const all = proxyDelta(binding, v, axis, proxyBase, proxyEdited);
      d[3 * v + axis] = all;
      any ||= all !== 0;
    }
    if (!any) continue;
    changed = true;
    if (shaping.hump < 0 && hood.inside[v]) {
      // Kemer payı: tüm araçlar - kemersiz araçlar. Sırt, nasion–uç çizgisinin altına inemez.
      const rx = proxyDelta(binding, v, 0, proxyBase, shaping.withoutHump);
      const ry = proxyDelta(binding, v, 1, proxyBase, shaping.withoutHump);
      const rz = proxyDelta(binding, v, 2, proxyBase, shaping.withoutHump);
      const ux = d[3 * v]! - rx, uy = d[3 * v + 1]! - ry, uz = d[3 * v + 2]! - rz;
      const along = ux * hx + uy * hy + uz * hz;
      const height = (b[3 * v]! - nx) * hx + (b[3 * v + 1]! - ny) * hy + (b[3 * v + 2]! - nz) * hz;
      const cap = -Math.max(height, 0) - HUMP_ALLOWANCE_M;
      if (along < cap) {
        const fix = cap - along;
        d[3 * v]! += fix * hx; d[3 * v + 1]! += fix * hy; d[3 * v + 2]! += fix * hz;
      }
    }
  }
  if (changed) {
    const tmp = new Float64Array(3 * hood.verts.length);
    for (let it = 0; it < SMOOTH_ITERATIONS; it++) {
      for (let j = 0; j < hood.verts.length; j++) {
        const v = hood.verts[j]!, s = hood.start[v]!, e = hood.start[v + 1]!;
        if (e === s) { tmp[3 * j] = d[3 * v]!; tmp[3 * j + 1] = d[3 * v + 1]!; tmp[3 * j + 2] = d[3 * v + 2]!; continue; }
        let x = 0, y = 0, z = 0;
        for (let q = s; q < e; q++) { const u = 3 * hood.list[q]!; x += d[u]!; y += d[u + 1]!; z += d[u + 2]!; }
        const k = 1 / (e - s);
        tmp[3 * j] = x * k; tmp[3 * j + 1] = y * k; tmp[3 * j + 2] = z * k;
      }
      for (let j = 0; j < hood.verts.length; j++) {
        const v = 3 * hood.verts[j]!;
        d[v] = tmp[3 * j]!; d[v + 1] = tmp[3 * j + 1]!; d[v + 2] = tmp[3 * j + 2]!;
      }
    }
    for (let i = 0; i < 3 * n; i++) output[i] = b[i]! + d[i]!;
  }
  position.needsUpdate = true;
  if (changed) updateNormals(binding, hood, output);
  else if (binding.original.getAttribute('normal')) {
    const normal = binding.edited.getAttribute('normal') as BufferAttribute;
    normal.copy(binding.original.getAttribute('normal') as BufferAttribute);
    normal.needsUpdate = true;
  }
  binding.edited.computeBoundingSphere();
}

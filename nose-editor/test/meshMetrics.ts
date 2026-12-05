// Mesh butunlugu metrikleri (tasarim notu §9: M9-M12). Sadece test/dogrulamada kullanilir.

export interface MeshContext {
  tris: Uint32Array;          // render indeksleri
  r2t: Uint32Array;
  moving: Int32Array;         // rig bolgelerine dokunan ucgenler
  edges: Int32Array;          // hareketli ucgenlerin benzersiz kenarlari (render indeks ciftleri)
}

export function makeMeshContext(tris: Uint32Array, r2t: Uint32Array, regionTemplateIds: Set<number>): MeshContext {
  const moving: number[] = [];
  const edgeSet = new Set<string>();
  const edges: number[] = [];
  for (let f = 0; f < tris.length / 3; f++) {
    const a = tris[3 * f]!, b = tris[3 * f + 1]!, c = tris[3 * f + 2]!;
    if (!(regionTemplateIds.has(r2t[a]!) || regionTemplateIds.has(r2t[b]!) || regionTemplateIds.has(r2t[c]!))) continue;
    moving.push(f);
    for (const [p, q] of [[a, b], [b, c], [c, a]] as const) {
      const key = p < q ? `${p},${q}` : `${q},${p}`;
      if (!edgeSet.has(key)) { edgeSet.add(key); edges.push(p, q); }
    }
  }
  return { tris, r2t, moving: Int32Array.from(moving), edges: Int32Array.from(edges) };
}

const V = (P: Float32Array, i: number): [number, number, number] => [P[3 * i]!, P[3 * i + 1]!, P[3 * i + 2]!];
const subv = (a: number[], b: number[]) => [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
const cross = (a: number[], b: number[]) => [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];
const dot = (a: number[], b: number[]) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
const len = (a: number[]) => Math.hypot(a[0]!, a[1]!, a[2]!);

function minAngleDeg(p: number[], q: number[], r: number[]): number {
  const ang = (a: number[], b: number[], c: number[]) => {
    const u = subv(b, a), v = subv(c, a);
    return (Math.acos(Math.max(-1, Math.min(1, dot(u, v) / (len(u) * len(v) || 1)))) * 180) / Math.PI;
  };
  return Math.min(ang(p, q, r), ang(q, r, p), ang(r, p, q));
}

/**
 * Bu acidan dar baslangic ucgenleri "dejenere" sayilir (alanlari ~0, normalleri tanimsiz); ayri raporlanir.
 * Ilk surumde 5 derecti; sadece gercekten dejenere olanlari ayirmak icin 1'e indirildi.
 */
export const SLIVER_DEG = 1;

export interface IntegrityMetrics {
  /** Iyi bicimli (min aci >= SLIVER_DEG) ucgenlerde normal ters donmesi. */
  flippedTriangles: number;
  /** Ince ucgenlerde (min aci < SLIVER_DEG) normal ters donmesi; bilgi amacli. */
  flippedSlivers: number;
  minNormalCos: number;
  minEdgeRatio: number;
  maxEdgeRatio: number;
  minAreaRatio: number;
  maxAreaRatio: number;
  minAngleBeforeDeg: number;
  minAngleAfterDeg: number;
  /** max |D(u)-D(v)| / |P0(u)-P0(v)| hareketli kenarlarda (yer degistirme gradyani; "basamak" olcusu). */
  maxDisplacementGradient: number;
}

export function integrity(ctx: MeshContext, before: Float32Array, after: Float32Array): IntegrityMetrics {
  const m: IntegrityMetrics = {
    flippedTriangles: 0, flippedSlivers: 0, minNormalCos: 1, minEdgeRatio: Infinity, maxEdgeRatio: 0,
    minAreaRatio: Infinity, maxAreaRatio: 0, minAngleBeforeDeg: 180, minAngleAfterDeg: 180, maxDisplacementGradient: 0,
  };
  for (const f of ctx.moving) {
    const a = ctx.tris[3 * f]!, b = ctx.tris[3 * f + 1]!, c = ctx.tris[3 * f + 2]!;
    const p0 = V(before, a), q0 = V(before, b), r0 = V(before, c);
    const p1 = V(after, a), q1 = V(after, b), r1 = V(after, c);
    const n0 = cross(subv(q0, p0), subv(r0, p0)), n1 = cross(subv(q1, p1), subv(r1, p1));
    const l0 = len(n0), l1 = len(n1);
    if (l0 === 0) continue;
    const cosv = dot(n0, n1) / (l0 * (l1 || 1));
    const angBefore = minAngleDeg(p0, q0, r0);
    const sliver = angBefore < SLIVER_DEG;
    if (cosv < 0) { if (sliver) m.flippedSlivers++; else m.flippedTriangles++; }
    m.minAngleBeforeDeg = Math.min(m.minAngleBeforeDeg, angBefore);
    if (sliver) continue;
    m.minNormalCos = Math.min(m.minNormalCos, cosv);
    const ar = l1 / l0;
    m.minAreaRatio = Math.min(m.minAreaRatio, ar);
    m.maxAreaRatio = Math.max(m.maxAreaRatio, ar);
    m.minAngleAfterDeg = Math.min(m.minAngleAfterDeg, minAngleDeg(p1, q1, r1));
  }
  for (let k = 0; k < ctx.edges.length; k += 2) {
    const u = ctx.edges[k]!, v = ctx.edges[k + 1]!;
    const e0 = subv(V(before, u), V(before, v)), e1 = subv(V(after, u), V(after, v));
    const L0 = len(e0);
    if (L0 === 0) continue;
    const ratio = len(e1) / L0;
    m.minEdgeRatio = Math.min(m.minEdgeRatio, ratio);
    m.maxEdgeRatio = Math.max(m.maxEdgeRatio, ratio);
    m.maxDisplacementGradient = Math.max(m.maxDisplacementGradient, len(subv(e1, e0)) / L0);
  }
  return m;
}

// --- kendi icine gecme: ucgen-ucgen kesisimi (kenar-ucgen testleri, Moller-Trumbore) ---

function segTri(o: number[], d: number[], a: number[], b: number[], c: number[]): boolean {
  const e1 = subv(b, a), e2 = subv(c, a);
  const p = cross(d, e2);
  const det = dot(e1, p);
  if (Math.abs(det) < 1e-20) return false;
  const inv = 1 / det;
  const s = subv(o, a);
  const u = dot(s, p) * inv;
  if (u < 1e-9 || u > 1 - 1e-9) return false;
  const q = cross(s, e1);
  const v = dot(d, q) * inv;
  if (v < 1e-9 || u + v > 1 - 1e-9) return false;
  const t = dot(e2, q) * inv;
  return t > 1e-9 && t < 1 - 1e-9;
}

function triTri(P: Float32Array, t1: number[], t2: number[]): boolean {
  const A = t1.map((i) => V(P, i)), B = t2.map((i) => V(P, i));
  for (let k = 0; k < 3; k++) {
    const o = A[k]!, d = subv(A[(k + 1) % 3]!, o);
    if (segTri(o, d, B[0]!, B[1]!, B[2]!)) return true;
    const o2 = B[k]!, d2 = subv(B[(k + 1) % 3]!, o2);
    if (segTri(o2, d2, A[0]!, A[1]!, A[2]!)) return true;
  }
  return false;
}

/** Hareketli ucgenlerin tum ucgenlerle kesisen ciftleri ("f1,f2" anahtarlari). Komsu (ortak sablon kosesi olan) ciftler atlanir. */
export function intersectingPairs(ctx: MeshContext, P: Float32Array, cell = 0.004): Set<string> {
  const nT = ctx.tris.length / 3;
  const grid = new Map<string, number[]>();
  const bb = (f: number) => {
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    for (let k = 0; k < 3; k++) {
      const i = ctx.tris[3 * f + k]!;
      x0 = Math.min(x0, P[3 * i]!); x1 = Math.max(x1, P[3 * i]!);
      y0 = Math.min(y0, P[3 * i + 1]!); y1 = Math.max(y1, P[3 * i + 1]!);
      z0 = Math.min(z0, P[3 * i + 2]!); z1 = Math.max(z1, P[3 * i + 2]!);
    }
    return [Math.floor(x0 / cell), Math.floor(y0 / cell), Math.floor(z0 / cell), Math.floor(x1 / cell), Math.floor(y1 / cell), Math.floor(z1 / cell)] as const;
  };
  // Hizlandirma: sadece hareketli ucgenlerin kapsadigi kutuya (bir hucre payla) dokunan ucgenler izgaraya girer.
  let X0 = Infinity, Y0 = Infinity, Z0 = Infinity, X1 = -Infinity, Y1 = -Infinity, Z1 = -Infinity;
  for (const f of ctx.moving) {
    const [a, b, c, d, e, g] = bb(f);
    X0 = Math.min(X0, a - 1); Y0 = Math.min(Y0, b - 1); Z0 = Math.min(Z0, c - 1);
    X1 = Math.max(X1, d + 1); Y1 = Math.max(Y1, e + 1); Z1 = Math.max(Z1, g + 1);
  }
  for (let f = 0; f < nT; f++) {
    const [a, b, c, d, e, g] = bb(f);
    if (d < X0 || a > X1 || e < Y0 || b > Y1 || g < Z0 || c > Z1) continue;
    for (let i = a; i <= d; i++) for (let j = b; j <= e; j++) for (let k = c; k <= g; k++) {
      const key = `${i},${j},${k}`;
      const arr = grid.get(key);
      if (arr) arr.push(f); else grid.set(key, [f]);
    }
  }
  const res = new Set<string>();
  for (const f of ctx.moving) {
    const t1 = [ctx.tris[3 * f]!, ctx.tris[3 * f + 1]!, ctx.tris[3 * f + 2]!];
    const s1 = new Set(t1.map((i) => ctx.r2t[i]!));
    const [a, b, c, d, e, g] = bb(f);
    const cand = new Set<number>();
    for (let i = a; i <= d; i++) for (let j = b; j <= e; j++) for (let k = c; k <= g; k++) {
      for (const h of grid.get(`${i},${j},${k}`) ?? []) if (h !== f) cand.add(h);
    }
    for (const h of cand) {
      const t2 = [ctx.tris[3 * h]!, ctx.tris[3 * h + 1]!, ctx.tris[3 * h + 2]!];
      if (t2.some((i) => s1.has(ctx.r2t[i]!))) continue;
      if (triTri(P, t1, t2)) res.add(f < h ? `${f},${h}` : `${h},${f}`);
    }
  }
  return res;
}

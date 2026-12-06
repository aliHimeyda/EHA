// Burun deformasyon modulu. Matematik: docs/nose/tasarim_notu.md (§1-§7).
//
// Ozet:
//  * Butun hesap sablon kosesi (template id) basina Float64 ile yapilir, sonra o kimligin
//    tum render kopyalarina ayni yer degistirme eklenir -> UV dikisi kopyalari birlikte hareket eder.
//  * Her apply baslangic geometrisinden hesaplanir; sifir olan arac atlanir -> tum sifirda
//    cikti baslangica bit duzeyinde esit.
//  * Sira (sozlesme §5): dort yerel sekil (baslangic yuzeyinde, toplanir) -> tip_rotation -> tip_projection.
//    Ek arac nose_length (istege bagli) tip_projection ile ayni adimda, ayni bolgede oteleme olarak eklenir.

import { EXTRA_TOOL_IDS, RIG_ANCHORS, TOOL_IDS, WIDTH_ANCHOR_PAIRS, WIDTH_TOOLS } from "./toolSpecs";
import type { WidthToolId } from "./toolSpecs";
import { readParameters, validateInput, validateRig } from "./validation";
import { NoseEditorError } from "./types";
import type {
  EditParameters, ExtraToolId, HeadGeometryInput, NoseEditor, NoseEditorDiagnostics, NoseFrame,
  NoseRig, NoseToolId, RigAnchor, Vec3,
} from "./types";

/** Tek, C2 doygun fonksiyon: S(t) = (15t - 10t^3 + 3t^5)/8, |t|>=1 icin sign(t). S(+-1)=+-1, S'(+-1)=S''(+-1)=0. */
export function saturate(t: number): number {
  if (t >= 1) return 1;
  if (t <= -1) return -1;
  const t2 = t * t;
  return (t * (15 - t2 * (10 - 3 * t2))) / 8;
}

const IDX = Object.fromEntries([...TOOL_IDS, ...EXTRA_TOOL_IDS].map((id, i) => [id, i])) as Record<NoseToolId | ExtraToolId, number>;

interface Region { ids: Int32Array; w: Float64Array }

export function createNoseEditor(input: HeadGeometryInput, rig: NoseRig): NoseEditor {
  validateRig(rig);
  const N = validateInput(input, rig);
  const V = rig.template_vertex_count;
  const base = new Float32Array(input.basePositions);        // kopya: Ali'nin tamponu degisse de etkilenmez
  const r2t = new Uint32Array(input.renderToTemplate);
  const tris = new Uint32Array(input.triangleIndices);

  // --- sablon -> render CSR eslemesi (bir kez) ---
  const start = new Int32Array(V + 1);
  for (let i = 0; i < N; i++) start[(r2t[i] as number) + 1]! += 1;
  for (let t = 0; t < V; t++) start[t + 1]! += start[t]!;
  const list = new Int32Array(N);
  const fill = start.slice(0, V);
  for (let i = 0; i < N; i++) list[fill[r2t[i] as number]!++] = i;
  const present = (t: number) => start[t + 1]! > start[t]!;

  // --- sablon kimligi basina baslangic konumu (ilk render kopyasi), dikis sapmasi ---
  const P0 = new Float64Array(3 * V);
  let seamDev = 0;
  let notRendered = 0;
  for (let t = 0; t < V; t++) {
    const s = start[t]!, e = start[t + 1]!;
    if (s === e) { notRendered++; continue; }
    const r0 = list[s]!;
    for (let k = 0; k < 3; k++) P0[3 * t + k] = base[3 * r0 + k]!;
    for (let j = s + 1; j < e; j++) {
      const r = list[j]!;
      const dx = base[3 * r]! - P0[3 * t]!, dy = base[3 * r + 1]! - P0[3 * t + 1]!, dz = base[3 * r + 2]! - P0[3 * t + 2]!;
      seamDev = Math.max(seamDev, Math.hypot(dx, dy, dz));
    }
  }

  // --- anchor'lar GLB'de olmali ---
  for (const a of RIG_ANCHORS) {
    if (!present(rig.anchors[a])) {
      throw new NoseEditorError("MISSING_ANCHOR", `Anchor "${a}" (sablon kosesi ${rig.anchors[a]}) GLB'de yok.`);
    }
  }
  const A = (a: RigAnchor): Vec3 => {
    const t = rig.anchors[a];
    return [P0[3 * t]!, P0[3 * t + 1]!, P0[3 * t + 2]!];
  };

  // --- yonelim kontrolleri (+X kisinin solu, +Y yukari, +Z ileri) ---
  const nasion = A("nasion"), tip = A("nose_tip"), sn = A("subnasale");
  const orient = (ok: boolean, msg: string) => {
    if (!ok) throw new NoseEditorError("ORIENTATION_MISMATCH", msg);
  };
  for (const tool of WIDTH_TOOLS) {
    const [l, r] = WIDTH_ANCHOR_PAIRS[tool];
    orient(A(l)[0] > A(r)[0], `${l}.x > ${r}.x olmali (+X kisinin solu). GLB aynalanmis olabilir.`);
  }
  orient(nasion[1] > tip[1] && tip[1] > sn[1], "y(nasion) > y(nose_tip) > y(subnasale) olmali (+Y yukari).");
  orient(tip[2] > sn[2] && tip[2] > nasion[2], "z(nose_tip) en onde olmali (+Z ileri).");

  // --- kisiye ozel cerceve ---
  const widthCenters = {} as Record<WidthToolId, { xc: number; h: number }>;
  const widthHalfSpanMm = {} as Record<WidthToolId, number>;
  for (const tool of WIDTH_TOOLS) {
    const [l, r] = WIDTH_ANCHOR_PAIRS[tool];
    const xl = A(l)[0], xr = A(r)[0];
    const h = (xl - xr) / 2;
    if (h < 0.0005) throw new NoseEditorError("INVALID_GEOMETRY", `${tool}: anchor'lar arasi yari aciklik ${(h * 1000).toFixed(3)} mm, cok kucuk.`);
    widthCenters[tool] = { xc: (xl + xr) / 2, h };
    widthHalfSpanMm[tool] = h * 1000;
  }
  let uy = tip[1] - nasion[1], uz = tip[2] - nasion[2];
  const ul = Math.hypot(uy, uz);
  uy /= ul; uz /= ul;
  const humpDir: Vec3 = [0, uz, -uy];
  const lengthDir: Vec3 = [0, uy, uz];
  const pivot: Vec3 = sn;
  const frame: NoseFrame = Object.freeze({
    rotationPivot: pivot,
    humpDirection: humpDir,
    widthCenters: Object.freeze(widthCenters),
    lengthDirection: lengthDir,
  });

  // --- bolgeler (GLB'de bulunan koseler) ve etkilenen kume ---
  const regions = {} as Record<NoseToolId, Region>;
  const missing = {} as Record<NoseToolId, number>;
  const mark = new Uint8Array(V);
  for (const tool of TOOL_IDS) {
    const src = rig.regions[tool];
    const ids: number[] = [], ws: number[] = [];
    for (let k = 0; k < src.vertex_ids.length; k++) {
      const t = src.vertex_ids[k]!;
      if (!present(t)) continue;
      ids.push(t); ws.push(src.weights[k]!);
      mark[t] = 1;
    }
    regions[tool] = { ids: Int32Array.from(ids), w: Float64Array.from(ws) };
    missing[tool] = src.vertex_ids.length - ids.length;
  }
  const affected: number[] = [];
  for (let t = 0; t < V; t++) if (mark[t]) affected.push(t);
  const affectedT = Int32Array.from(affected);

  const nasalLengthMm = Math.hypot(tip[0] - nasion[0], tip[1] - nasion[1], tip[2] - nasion[2]) * 1000;
  const diagnostics: NoseEditorDiagnostics = Object.freeze({
    nasalLengthMm,
    scaleSuspect: !(nasalLengthMm >= 30 && nasalLengthMm <= 70),
    seamMaxDeviationM: seamDev,
    missingRegionVertices: Object.freeze(missing),
    widthHalfSpanMm: Object.freeze(widthHalfSpanMm),
    templateVerticesNotRendered: notRendered,
  });

  // --- calisma tamponlari ---
  const out = new Float32Array(3 * N);
  const D = new Float64Array(3 * V);
  const vals = new Float64Array(TOOL_IDS.length + EXTRA_TOOL_IDS.length);

  function apply(parameters: EditParameters): Float32Array {
    readParameters(parameters, vals);
    out.set(base);
    let any = false;
    for (let k = 0; k < vals.length; k++) if (vals[k] !== 0) any = true;
    if (!any) return out;

    for (let j = 0; j < affectedT.length; j++) {
      const t = affectedT[j]!;
      D[3 * t] = 0; D[3 * t + 1] = 0; D[3 * t + 2] = 0;
    }

    // (1a) dorsal_hump: D = (v/1000) * w * n_hat (baslangic yuzeyi)
    const hump = vals[IDX.dorsal_hump]!;
    if (hump !== 0) {
      const a = hump / 1000, { ids, w } = regions.dorsal_hump;
      for (let k = 0; k < ids.length; k++) {
        const t = ids[k]!, s = a * w[k]!;
        D[3 * t + 1]! += s * humpDir[1];
        D[3 * t + 2]! += s * humpDir[2];
      }
    }
    // (1b) genislikler: Dx = (Delta/2) * S((x - xc)/h) * w  (sadece X)
    for (const tool of WIDTH_TOOLS) {
      const v = vals[IDX[tool]]!;
      if (v === 0) continue;
      const half = v / 2000, { xc, h } = widthCenters[tool], { ids, w } = regions[tool];
      for (let k = 0; k < ids.length; k++) {
        const t = ids[k]!;
        D[3 * t]! += half * saturate((P0[3 * t]! - xc) / h) * w[k]!;
      }
    }
    // (2) tip_rotation: P1 = P0 + D1, +X ekseni etrafinda -w*theta (pozitif = uc yukari), pivot baslangic subnasale
    const rot = vals[IDX.tip_rotation]!;
    if (rot !== 0) {
      const theta = (rot * Math.PI) / 180, { ids, w } = regions.tip_rotation;
      for (let k = 0; k < ids.length; k++) {
        const t = ids[k]!, alpha = -w[k]! * theta;
        const c = Math.cos(alpha), s = Math.sin(alpha);
        const ry = P0[3 * t + 1]! + D[3 * t + 1]! - pivot[1];
        const rz = P0[3 * t + 2]! + D[3 * t + 2]! - pivot[2];
        D[3 * t + 1]! += c * ry - s * rz - ry;
        D[3 * t + 2]! += s * ry + c * rz - rz;
      }
    }
    // (3) tip_projection: Dz += (v/1000) * w
    const proj = vals[IDX.tip_projection]!;
    if (proj !== 0) {
      const a = proj / 1000, { ids, w } = regions.tip_projection;
      for (let k = 0; k < ids.length; k++) D[3 * ids[k]! + 2]! += a * w[k]!;
    }
    // (3b) nose_length (ek arac): uc bolgesi nasion->nose_tip yonunde, D += (v/1000) * w * u
    const len = vals[IDX.nose_length]!;
    if (len !== 0) {
      const a = len / 1000, { ids, w } = regions.tip_projection;
      for (let k = 0; k < ids.length; k++) {
        const t = ids[k]!, s = a * w[k]!;
        D[3 * t + 1]! += s * lengthDir[1];
        D[3 * t + 2]! += s * lengthDir[2];
      }
    }
    // dagitim: ayni sablon kimligi -> ayni yer degistirme
    for (let j = 0; j < affectedT.length; j++) {
      const t = affectedT[j]!;
      const dx = D[3 * t]!, dy = D[3 * t + 1]!, dz = D[3 * t + 2]!;
      for (let q = start[t]!; q < start[t + 1]!; q++) {
        const r = 3 * list[q]!;
        out[r] = base[r]! + dx;
        out[r + 1] = base[r + 1]! + dy;
        out[r + 2] = base[r + 2]! + dz;
      }
    }
    return out;
  }

  const acc = new Float64Array(3 * V);
  function computeNormals(positions: Float32Array, dst?: Float32Array): Float32Array {
    if (positions.length !== 3 * N) throw new NoseEditorError("INVALID_GEOMETRY", "positions uzunlugu 3*N olmali.");
    const res = dst ?? new Float32Array(3 * N);
    if (res.length !== 3 * N) throw new NoseEditorError("INVALID_GEOMETRY", "out uzunlugu 3*N olmali.");
    acc.fill(0);
    for (let f = 0; f < tris.length; f += 3) {
      const a = 3 * tris[f]!, b = 3 * tris[f + 1]!, c = 3 * tris[f + 2]!;
      const e1x = positions[b]! - positions[a]!, e1y = positions[b + 1]! - positions[a + 1]!, e1z = positions[b + 2]! - positions[a + 2]!;
      const e2x = positions[c]! - positions[a]!, e2y = positions[c + 1]! - positions[a + 1]!, e2z = positions[c + 2]! - positions[a + 2]!;
      const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
      const ta = 3 * r2t[tris[f]!]!, tb = 3 * r2t[tris[f + 1]!]!, tc = 3 * r2t[tris[f + 2]!]!;
      acc[ta]! += nx; acc[ta + 1]! += ny; acc[ta + 2]! += nz;
      acc[tb]! += nx; acc[tb + 1]! += ny; acc[tb + 2]! += nz;
      acc[tc]! += nx; acc[tc + 1]! += ny; acc[tc + 2]! += nz;
    }
    for (let i = 0; i < N; i++) {
      const t = 3 * r2t[i]!;
      const x = acc[t]!, y = acc[t + 1]!, z = acc[t + 2]!;
      const l = Math.hypot(x, y, z);
      if (l > 0) { res[3 * i] = x / l; res[3 * i + 1] = y / l; res[3 * i + 2] = z / l; }
      else { res[3 * i] = 0; res[3 * i + 1] = 0; res[3 * i + 2] = 1; }
    }
    return res;
  }

  function anchorPositions(positions: Float32Array): Record<RigAnchor, Vec3> {
    if (positions.length !== 3 * N) throw new NoseEditorError("INVALID_GEOMETRY", "positions uzunlugu 3*N olmali.");
    const res = {} as Record<RigAnchor, Vec3>;
    for (const a of RIG_ANCHORS) {
      const r = 3 * list[start[rig.anchors[a]]!]!;
      res[a] = [positions[r]!, positions[r + 1]!, positions[r + 2]!];
    }
    return res;
  }

  return Object.freeze({ apply, computeNormals, anchorPositions, frame, diagnostics, renderVertexCount: N });
}

/** Sozlesme §6 genel girisi: editor.apply(parameters). */
export function applyNoseParameters(editor: NoseEditor, parameters: EditParameters): Float32Array {
  return editor.apply(parameters);
}

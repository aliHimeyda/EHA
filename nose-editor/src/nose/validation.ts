import { EXTRA_TOOL_SPECS, RIG_ANCHORS, TOOL_IDS, TOOL_REFERENCE_ANCHORS, TOOL_SPECS } from "./toolSpecs";
import { NoseEditorError } from "./types";
import type { EditParameters, HeadGeometryInput, NoseRig } from "./types";

const fail = (code: ConstructorParameters<typeof NoseEditorError>[0], msg: string): never => {
  throw new NoseEditorError(code, msg);
};

const isIndex = (v: unknown, limit: number): v is number =>
  typeof v === "number" && Number.isInteger(v) && v >= 0 && v < limit;

/** Rig dosyasinin sozlesme ve butunluk kontrolu (sozlesme §5). */
export function validateRig(rig: NoseRig): void {
  if (rig === null || typeof rig !== "object") fail("INVALID_RIG", "Rig nesnesi yok.");
  if (rig.contract_version !== "1.0") fail("CONTRACT_MISMATCH", `Rig contract_version "${String(rig.contract_version)}" desteklenmiyor (beklenen "1.0").`);
  if (rig.topology_id !== "flame2023_open_v1") fail("TOPOLOGY_MISMATCH", `Rig topology_id "${String(rig.topology_id)}" beklenen "flame2023_open_v1" degil.`);
  if (rig.rig_id !== "nose_v1") fail("RIG_MISMATCH", `rig_id "${String(rig.rig_id)}" beklenen "nose_v1" degil.`);
  const V = rig.template_vertex_count;
  if (!Number.isInteger(V) || V <= 0) fail("INVALID_RIG", "template_vertex_count gecersiz.");

  for (const a of RIG_ANCHORS) {
    if (!isIndex(rig.anchors?.[a], V)) fail("INVALID_RIG", `Anchor "${a}" eksik ya da aralik disi.`);
  }
  for (const tool of TOOL_IDS) {
    const r = rig.regions?.[tool];
    if (!r || !Array.isArray(r.vertex_ids) || !Array.isArray(r.weights)) fail("INVALID_RIG", `Bolge "${tool}" eksik.`);
    const reg = r as NoseRig["regions"][typeof tool];
    if (reg.vertex_ids.length !== reg.weights.length) fail("INVALID_RIG", `Bolge "${tool}": vertex_ids ve weights uzunluklari farkli.`);
    const seen = new Set<number>();
    let maxW = 0;
    for (let k = 0; k < reg.vertex_ids.length; k++) {
      const id = reg.vertex_ids[k];
      const w = reg.weights[k];
      if (!isIndex(id, V)) fail("INVALID_RIG", `Bolge "${tool}": kose kimligi aralik disi (${String(id)}).`);
      if (seen.has(id as number)) fail("INVALID_RIG", `Bolge "${tool}": tekrar eden kose ${String(id)}.`);
      seen.add(id as number);
      if (typeof w !== "number" || !Number.isFinite(w) || w < 0 || w > 1) fail("INVALID_RIG", `Bolge "${tool}": agirlik 0..1 disinda (${String(w)}).`);
      if ((w as number) > maxW) maxW = w as number;
    }
    for (const a of TOOL_REFERENCE_ANCHORS[tool]) {
      const k = reg.vertex_ids.indexOf(rig.anchors[a]);
      if (k < 0 || reg.weights[k] !== 1) fail("INVALID_RIG", `Bolge "${tool}": referans anchor "${a}" agirligi tam 1 olmali.`);
    }
    if (maxW > 1) fail("INVALID_RIG", `Bolge "${tool}": agirlik 1'i asiyor.`);
  }
}

/** GLB'den gelen geometri ve metadata kontrolu (sozlesme §4, §6). Rig zaten dogrulanmis olmali. */
export function validateInput(input: HeadGeometryInput, rig: NoseRig): number {
  const md = input?.metadata;
  if (!md) fail("CONTRACT_MISMATCH", "nose_editor metadata yok.");
  if (md.contract_version !== "1.0") fail("CONTRACT_MISMATCH", `GLB contract_version "${String(md.contract_version)}" desteklenmiyor.`);
  if (md.topology_id !== rig.topology_id) fail("TOPOLOGY_MISMATCH", `GLB topology_id "${String(md.topology_id)}" rig ile uyusmuyor.`);
  if (md.rig_id !== rig.rig_id) fail("RIG_MISMATCH", `GLB rig_id "${String(md.rig_id)}" rig ile uyusmuyor.`);
  if (md.template_vertex_count !== rig.template_vertex_count) fail("VERTEX_COUNT_MISMATCH", `template_vertex_count ${String(md.template_vertex_count)} != rig ${rig.template_vertex_count}.`);

  const pos = input.basePositions;
  if (!(pos instanceof Float32Array) || pos.length === 0 || pos.length % 3 !== 0) fail("INVALID_GEOMETRY", "basePositions 3*N uzunlukta Float32Array olmali.");
  const N = pos.length / 3;
  for (let i = 0; i < pos.length; i++) {
    if (!Number.isFinite(pos[i] as number)) fail("INVALID_GEOMETRY", `basePositions[${i}] sonlu degil.`);
  }
  const r2t = input.renderToTemplate;
  if (!(r2t instanceof Uint32Array) || r2t.length !== N) fail("VERTEX_COUNT_MISMATCH", `renderToTemplate uzunlugu ${String(r2t?.length)} != N=${N}.`);
  const meta = md.render_to_template;
  if (!Array.isArray(meta) || meta.length !== N) fail("VERTEX_COUNT_MISMATCH", `metadata.render_to_template uzunlugu N=${N} olmali.`);
  const V = rig.template_vertex_count;
  for (let i = 0; i < N; i++) {
    const t = r2t[i] as number;
    if (t >= V) fail("MAPPING_OUT_OF_RANGE", `renderToTemplate[${i}]=${t} >= ${V}.`);
    if (meta[i] !== t) fail("MAPPING_OUT_OF_RANGE", `renderToTemplate ile metadata.render_to_template ${i}. elemanda uyusmuyor.`);
  }
  const tri = input.triangleIndices;
  if (!(tri instanceof Uint32Array) || tri.length % 3 !== 0) fail("INVALID_GEOMETRY", "triangleIndices 3'un kati uzunlukta Uint32Array olmali.");
  for (let i = 0; i < tri.length; i++) {
    if ((tri[i] as number) >= N) fail("INVALID_GEOMETRY", `triangleIndices[${i}] >= N.`);
  }
  return N;
}

const SPEC_BY_ID = new Map<string, unknown>([...TOOL_SPECS, ...EXTRA_TOOL_SPECS].map((s) => [s.id, s]));

/**
 * Parametre kontrolu (sozlesme §6): alti anahtarin tamami, bilinmeyen anahtar yok, sonlu sayilar.
 * Ek araclar (EXTRA_TOOL_SPECS) istege baglidir: yoksa 0. Varsa sonlu olmali.
 * Sonlu ama aralik disi degerler sinirlanir. TOOL_SPECS ardindan EXTRA_TOOL_SPECS sirasinda Float64Array doner.
 */
export function readParameters(parameters: EditParameters, out: Float64Array): Float64Array {
  if (parameters === null || typeof parameters !== "object") fail("MISSING_PARAMETER", "Parametre nesnesi yok.");
  for (const key of Object.keys(parameters)) {
    if (!SPEC_BY_ID.has(key)) fail("UNKNOWN_PARAMETER", `Bilinmeyen parametre "${key}".`);
  }
  for (let k = 0; k < TOOL_SPECS.length; k++) {
    const spec = TOOL_SPECS[k]!;
    if (!Object.prototype.hasOwnProperty.call(parameters, spec.id)) fail("MISSING_PARAMETER", `Parametre "${spec.id}" eksik.`);
    const v = parameters[spec.id];
    if (typeof v !== "number" || !Number.isFinite(v)) fail("NON_FINITE_INPUT", `Parametre "${spec.id}" sonlu bir sayi degil.`);
    out[k] = Math.min(spec.max, Math.max(spec.min, v));
  }
  for (let j = 0; j < EXTRA_TOOL_SPECS.length; j++) {
    const spec = EXTRA_TOOL_SPECS[j]!;
    const k = TOOL_SPECS.length + j;
    if (!Object.prototype.hasOwnProperty.call(parameters, spec.id) || parameters[spec.id] === undefined) { out[k] = 0; continue; }
    const v = parameters[spec.id];
    if (typeof v !== "number" || !Number.isFinite(v)) fail("NON_FINITE_INPUT", `Parametre "${spec.id}" sonlu bir sayi degil.`);
    out[k] = Math.min(spec.max, Math.max(spec.min, v as number));
  }
  return out;
}

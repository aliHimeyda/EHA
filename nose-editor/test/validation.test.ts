// Tam dogrulama matrisi (tasarim notu bolum 5). Rapor: <REPORT_DIR>/report.json ve report.md
// Kafalar: tam fixture varsa (out/fixtures) sablon, simetrize sablon, x'te kaydirilmis sablon, 30 rastgele FLAME kimligi;
// yoksa repodaki kucuk fixture (sablon + simetrize sablon).
// Durumlar: her arac (6 sozlesme + ek arac nose_length) tek basina {min, min/2, max/2, max};
// 64 kose (alti arac uc degerlerde, nose_length 0) + ayni 64 kose nose_length = max ile (min = 0; toplam 128 kose); 40 rastgele ic nokta (7 arac).
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  TOOL_SPECS, ZERO_PARAMETERS, createNoseEditor, measureProfile, measureToolChange, isNearKnownLimit, KNOWN_LIMIT_SCORE,
  EXTRA_TOOL_SPECS,
} from "../src/nose/index";
import type { ExtraParameters, ExtraToolId, NoseEditor, NoseParameters, NoseToolId } from "../src/nose/index";
import { FIXTURE_DIR, FIXTURE_KIND, RIG_PATH, loadFixtures, makeInput, REPORT_DIR } from "./fixtures";
import { integrity, intersectingPairs, makeMeshContext } from "./meshMetrics";

const fx = loadFixtures();
const OUT = REPORT_DIR;
mkdirSync(resolve(OUT, "deformed"), { recursive: true });

const TOL = 1e-3; // mm veya derece (sozlesme hedefi 0.05 mm / 0.1 deg)
const N = fx.manifest.render_vertex_count;

// rig bolgelerinin birlesimi (sablon kimlikleri)
const regionIds = new Set<number>();
for (const s of TOOL_SPECS) for (const id of fx.rig.regions[s.id].vertex_ids) regionIds.add(id);
const ctx = makeMeshContext(fx.triangles, fx.renderToTemplate, regionIds);

// tekrarlanabilir rastgele sayi (mulberry32)
function rng(seed: number) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type AllParameters = NoseParameters & ExtraParameters;
type AnyToolId = NoseToolId | ExtraToolId;
const ALL_SPECS = [...TOOL_SPECS, ...EXTRA_TOOL_SPECS] as const;
const specOf = (id: AnyToolId) => ALL_SPECS.find((s) => s.id === id)!;
const ZERO_ALL: AllParameters = { ...ZERO_PARAMETERS, nose_length: 0 };
const LEN = specOf("nose_length");

interface Case { name: string; params: AllParameters; single?: AnyToolId }
const cases: Case[] = [];
const singleValues = (s: { min: number; max: number }) =>
  s.min === 0 ? [s.max / 4, s.max / 2, (3 * s.max) / 4, s.max] : [s.min, s.min / 2, s.max / 2, s.max];
for (const s of ALL_SPECS) {
  for (const v of singleValues(s)) {
    cases.push({ name: `${s.id}=${v}`, params: { ...ZERO_ALL, [s.id]: v }, single: s.id });
  }
}
for (const len of [...new Set([0, LEN.min, LEN.max])]) {
  for (let mask = 0; mask < 64; mask++) {
    const p = { ...ZERO_ALL, nose_length: len };
    TOOL_SPECS.forEach((s, k) => { p[s.id] = mask & (1 << k) ? s.max : s.min; });
    const tag = len === 0 ? "" : len < 0 ? "L-_" : "L+_";
    cases.push({ name: `corner_${tag}${mask.toString(2).padStart(6, "0")}`, params: p });
  }
}
const rnd = rng(42);
for (let k = 0; k < 40; k++) {
  const p = { ...ZERO_ALL };
  for (const s of ALL_SPECS) p[s.id] = s.min + (s.max - s.min) * rnd();
  cases.push({ name: `random_${k}`, params: p });
}

const bitsEqual = (a: Float32Array, b: Float32Array, i: number) =>
  new Uint32Array(a.buffer, a.byteOffset)[i] === new Uint32Array(b.buffer, b.byteOffset)[i];

interface HeadReport {
  head: string;
  createMs: number;
  diagnostics: NoseEditor["diagnostics"];
  profileBefore: ReturnType<typeof measureProfile>;
  singles: Record<string, { requested: number; measured: number; error: number; extra: Record<string, number> }>;
  combinedMaxError: Record<string, number>;
  maxOutsideRegionMove: number;
  maxSeamDisplacementDiff: number;
  maxSymmetryErrorMm: number | null;
  integrityWorst: ReturnType<typeof integrity> & { worstEdgeCase: string; worstAreaCase: string };
  newSelfIntersections: number;
  newSelfIntersectionCases: string[];
  /** Tek arac durumlarinda kenar orani araligi (tasarim hedefi [0.4, 2.5]). */
  singleEdgeRatio: { min: number; max: number; minCase: string };
  /**
   * Bilinen sinir (isNearKnownLimit): uc ustu yan duvarinda iyi bicimli ucgen normali 90 dereceyi
   * asabiliyor (kendi icine gecme yok). Ayri sayilir, gizlenmez.
   */
  knownLimitFlips: number;
  knownLimitCases: string[];
  /** Simetri kontrolunde atlanan bolge kosesi (karsiliksiz ayna ya da GLB'de yok). 0 olmali. */
  symmetrySkipped: number;
  /** Bilinen sinir disindaki TUM durumlarda (tek arac, 64 kose, rastgele) kenar orani. Hedef [0.4, 2.5]. */
  nonLimitEdgeRatio: { min: number; max: number; minCase: string };
}

// Bilinen sinirin tek tanimi modulde (src/nose/knownLimit.ts); test ayni fonksiyonu kullanir.
const LIMIT_SCORE = KNOWN_LIMIT_SCORE;
const isKnownLimit = (p: NoseParameters) => isNearKnownLimit(p);
const yieldToRunner = () => new Promise<void>((r) => setImmediate(r));

async function runHead(h: number): Promise<HeadReport> {
  const headName = fx.manifest.heads[h]!;
  const base = fx.heads[h]!;
  const t0 = performance.now();
  const ed = createNoseEditor(makeInput(fx, h), fx.rig);
  const createMs = performance.now() - t0;
  const baseIntersections = intersectingPairs(ctx, base);

  const rep: HeadReport = {
    head: headName, createMs, diagnostics: ed.diagnostics,
    profileBefore: measureProfile(ed.anchorPositions(base)),
    singles: {}, combinedMaxError: {}, maxOutsideRegionMove: 0, maxSeamDisplacementDiff: 0,
    maxSymmetryErrorMm: null,
    integrityWorst: {
      flippedTriangles: 0, flippedSlivers: 0, minNormalCos: 1, minEdgeRatio: Infinity, maxEdgeRatio: 0, minAreaRatio: Infinity,
      maxAreaRatio: 0, minAngleBeforeDeg: 180, minAngleAfterDeg: 180, maxDisplacementGradient: 0, worstEdgeCase: "", worstAreaCase: "",
    },
    newSelfIntersections: 0, newSelfIntersectionCases: [],
    singleEdgeRatio: { min: Infinity, max: 0, minCase: "" },
    knownLimitFlips: 0, knownLimitCases: [],
    symmetrySkipped: 0,
    nonLimitEdgeRatio: { min: Infinity, max: 0, minCase: "" },
  };

  const firstOf = new Int32Array(fx.manifest.template_vertex_count).fill(-1);
  for (let i = 0; i < N; i++) { const t = fx.renderToTemplate[i]!; if (firstOf[t] === -1) firstOf[t] = i; }
  const symHead = headName === "template_symmetrized";
  let symErr = 0;

  for (let ci = 0; ci < cases.length; ci++) {
    const c = cases[ci]!;
    if (ci % 8 === 0) await yieldToRunner(); // Vitest isci RPC zaman asimini onler
    const out = ed.apply(c.params).slice();

    // M1/M2: tek arac olcumu
    if (c.single) {
      const v = c.params[c.single];
      const m = measureToolChange(ed, base, out, c.single);
      rep.singles[c.name] = { requested: v, measured: m.measured, error: Math.abs(m.measured - v), extra: m.extra };
    } else {
      // M13: birlesik kullanimda genislikler ve kemer tam kalmali
      for (const tool of ["dorsal_hump", "tip_width", "alar_base_width", "bridge_width"] as const) {
        const m = measureToolChange(ed, base, out, tool);
        rep.combinedMaxError[tool] = Math.max(rep.combinedMaxError[tool] ?? 0, Math.abs(m.measured - c.params[tool]));
      }
    }

    // M4: bolge disi koseler bit duzeyinde ayni; M6: dikis kopyalari ayni yer degistirme
    for (let i = 0; i < N; i++) {
      const t = fx.renderToTemplate[i]!;
      if (!regionIds.has(t)) {
        for (let k = 0; k < 3; k++) if (!bitsEqual(out, base, 3 * i + k)) rep.maxOutsideRegionMove = Math.max(rep.maxOutsideRegionMove, Math.abs(out[3 * i + k]! - base[3 * i + k]!));
      } else {
        const j = firstOf[t]!;
        if (j !== i) for (let k = 0; k < 3; k++) {
          const di = out[3 * i + k]! - base[3 * i + k]!, dj = out[3 * j + k]! - base[3 * j + k]!;
          rep.maxSeamDisplacementDiff = Math.max(rep.maxSeamDisplacementDiff, Math.abs(di - dj));
        }
      }
    }

    // M3: simetri (simetrize sablonda). Bolgedeki HER kose kontrol edilir; atlanan kose sayilir ve 0 olmak zorunda.
    if (symHead) {
      for (const t of regionIds) {
        const mt = fx.mirror[t]!;
        const i = firstOf[t]!, j = firstOf[mt]!;
        if (fx.mirror[mt] !== t || i < 0 || j < 0) { rep.symmetrySkipped++; continue; }
        const d = [out[3 * i]! - base[3 * i]!, out[3 * i + 1]! - base[3 * i + 1]!, out[3 * i + 2]! - base[3 * i + 2]!];
        const e = [-(out[3 * j]! - base[3 * j]!), out[3 * j + 1]! - base[3 * j + 1]!, out[3 * j + 2]! - base[3 * j + 2]!];
        symErr = Math.max(symErr, Math.hypot(d[0]! - e[0]!, d[1]! - e[1]!, d[2]! - e[2]!) * 1000);
      }
    }

    // M9-M12: butunluk
    const g = integrity(ctx, base, out);
    const w = rep.integrityWorst;
    if (isKnownLimit(c.params) && g.flippedTriangles > 0) {
      rep.knownLimitFlips = Math.max(rep.knownLimitFlips, g.flippedTriangles);
      rep.knownLimitCases.push(c.name);
    } else {
      w.flippedTriangles = Math.max(w.flippedTriangles, g.flippedTriangles);
    }
    w.flippedSlivers = Math.max(w.flippedSlivers, g.flippedSlivers);
    if (c.single) {
      const se = rep.singleEdgeRatio;
      if (g.minEdgeRatio < se.min) { se.min = g.minEdgeRatio; se.minCase = c.name; }
      se.max = Math.max(se.max, g.maxEdgeRatio);
    }
    if (!isKnownLimit(c.params)) {
      const ne = rep.nonLimitEdgeRatio;
      if (g.minEdgeRatio < ne.min) { ne.min = g.minEdgeRatio; ne.minCase = c.name; }
      ne.max = Math.max(ne.max, g.maxEdgeRatio);
    }
    w.minNormalCos = Math.min(w.minNormalCos, g.minNormalCos);
    if (g.minEdgeRatio < w.minEdgeRatio) w.worstEdgeCase = c.name;
    w.minEdgeRatio = Math.min(w.minEdgeRatio, g.minEdgeRatio);
    w.maxEdgeRatio = Math.max(w.maxEdgeRatio, g.maxEdgeRatio);
    if (g.minAreaRatio < w.minAreaRatio) w.worstAreaCase = c.name;
    w.minAreaRatio = Math.min(w.minAreaRatio, g.minAreaRatio);
    w.maxAreaRatio = Math.max(w.maxAreaRatio, g.maxAreaRatio);
    w.minAngleBeforeDeg = Math.min(w.minAngleBeforeDeg, g.minAngleBeforeDeg);
    w.minAngleAfterDeg = Math.min(w.minAngleAfterDeg, g.minAngleAfterDeg);
    w.maxDisplacementGradient = Math.max(w.maxDisplacementGradient, g.maxDisplacementGradient);

    // M11: yeni kendi icine gecme (uc degerli durumlarda: tek arac uclari + 64 kose)
    if (c.name.startsWith("corner_") || (c.single && (c.params[c.single] === specOf(c.single).min || c.params[c.single] === specOf(c.single).max))) {
      const now = intersectingPairs(ctx, out);
      let added = 0;
      for (const p of now) if (!baseIntersections.has(p)) added++;
      if (added > 0) { rep.newSelfIntersections += added; rep.newSelfIntersectionCases.push(c.name); }
    }

    if (headName === "template_symmetrized" && (c.name === "corner_000000" || c.name === "corner_111111" || (c.single && (c.params[c.single] === specOf(c.single).min || c.params[c.single] === specOf(c.single).max)))) {
      writeFileSync(resolve(OUT, "deformed", `${c.name}.f32`), Buffer.from(out.buffer));
    }
  }
  if (symHead) rep.maxSymmetryErrorMm = symErr;
  return rep;
}

describe("dogrulama matrisi", () => {
  const reports: HeadReport[] = [];

  for (let h = 0; h < fx.heads.length; h++) {
    it(`kafa ${fx.manifest.heads[h]}`, async () => { reports.push(await runHead(h)); }, 120_000);
  }
  it("gorsel kontrol icin taban geometri", () => {
    writeFileSync(resolve(OUT, "base_template_symmetrized.f32"), Buffer.from(fx.heads[1]!.buffer.slice(0)));
    writeFileSync(resolve(OUT, "triangles.u32"), Buffer.from(fx.triangles.buffer.slice(0)));
  });

  // Bilinen sinirin haritasi: tip_projection x tip_rotation, diger 4 arac 16 uc kombinasyonunda.
  // Sinir disinda (isKnownLimit = false) hicbir kafada ters ucgen olmamali; harita rapora yazilir.
  const limitMap: Record<string, number> = {};
  it("bilinen sinir haritasi", async () => {
    const others = TOOL_SPECS.filter((s) => s.id !== "tip_projection" && s.id !== "tip_rotation");
    const eds = fx.heads.map((_, h) => createNoseEditor(makeInput(fx, h), fx.rig));
    const outside: string[] = [];
    for (const proj of [-4, -3.5, -3, -2.5, -2]) for (const rot of [15, 14, 13, 12, 10]) {
      let bad = 0;
      await yieldToRunner();
      eds.forEach((ed, h) => {
        let flips = 0;
        for (let m = 0; m < 16; m++) {
          const p = { ...ZERO_PARAMETERS, tip_projection: proj, tip_rotation: rot };
          others.forEach((s, k) => { p[s.id] = m & (1 << k) ? s.max : s.min; });
          flips += integrity(ctx, fx.heads[h]!, ed.apply(p)).flippedTriangles;
        }
        if (flips > 0) bad++;
      });
      limitMap[`${proj},${rot}`] = bad;
      if (bad > 0 && !isKnownLimit({ ...ZERO_PARAMETERS, tip_projection: proj, tip_rotation: rot })) outside.push(`${proj},${rot}`);
    }
    writeFileSync(resolve(OUT, "known_limit_map.json"), JSON.stringify(limitMap, null, 1));
    expect(outside, "bilinen sinirin disinda ters ucgen").toEqual([]);
  }, 300_000);

  it("performans", () => {
    const ed = createNoseEditor(makeInput(fx, 0), fx.rig);
    const r = rng(7);
    const ps: NoseParameters[] = [];
    for (let k = 0; k < 2000; k++) {
      const p = { ...ZERO_PARAMETERS };
      for (const s of TOOL_SPECS) p[s.id] = s.min + (s.max - s.min) * r();
      ps.push(p);
    }
    for (let k = 0; k < 200; k++) ed.apply(ps[k]!); // isinma
    const times: number[] = [];
    for (const p of ps) { const t = performance.now(); ed.apply(p); times.push(performance.now() - t); }
    times.sort((a, b) => a - b);
    const nt: number[] = [];
    const pos = ed.apply(ps[0]!);
    for (let k = 0; k < 300; k++) { const t = performance.now(); ed.computeNormals(pos); nt.push(performance.now() - t); }
    nt.sort((a, b) => a - b);
    const perf = {
      apply_median_ms: times[1000]!, apply_p95_ms: times[1900]!, apply_max_ms: times[1999]!,
      computeNormals_median_ms: nt[150]!,
      create_ms_median: reports.map((x) => x.createMs).sort((a, b) => a - b)[Math.floor(reports.length / 2)]!,
    };
    writeFileSync(resolve(OUT, "perf.json"), JSON.stringify(perf, null, 1));
    expect(perf.apply_p95_ms).toBeLessThan(2);
    expect(perf.create_ms_median).toBeLessThan(50);
  });

  it("raporu yaz ve esikleri dogrula", () => {
    writeFileSync(resolve(OUT, "report.json"), JSON.stringify(reports, null, 1));
    const md: string[] = [];
    const t = reports.find((r) => r.head === "template")!;
    md.push("# Dogrulama tablosu (otomatik)\n");
    md.push(`Kafa sayisi: ${reports.length}, kafa basina durum: ${cases.length}`);
    md.push(`Fixture: ${FIXTURE_KIND} (${FIXTURE_DIR}); rig: ${RIG_PATH}\n`);
    md.push("## Tek arac: istenen vs olculen (orijinal sablon) ve tum kafalarda en buyuk hata\n");
    md.push("| Durum | Istenen | Olculen (sablon) | Hata (sablon) | En buyuk hata (33 kafa) | Ek |");
    md.push("|---|---:|---:|---:|---:|---|");
    for (const name of Object.keys(t.singles)) {
      const s = t.singles[name]!;
      const worst = Math.max(...reports.map((r) => r.singles[name]!.error));
      const ex = Object.entries(s.extra).map(([k, v]) => `${k}=${v.toFixed(4)}`).join(", ");
      md.push(`| ${name} | ${s.requested} | ${s.measured.toFixed(6)} | ${s.error.toExponential(1)} | ${worst.toExponential(1)} | ${ex} |`);
    }
    md.push("\n## Kafa basina ozet\n");
    md.push("| Kafa | Bolge disi hareket | Dikis farki | Ters ucgen (sinir disi / dejenere) | Kenar orani tek arac min/max | Kenar orani sinir disi tum durumlar min/max | Alan orani min/max | Min aci once/sonra | Gradyan max | Yeni kesisim | Birlesik max hata (kemer/uc/kanat/sirt) |");
    md.push("|---|---:|---:|---|---|---|---|---|---:|---:|---|");
    for (const r of reports) {
      const w = r.integrityWorst, c = r.combinedMaxError;
      md.push(`| ${r.head} | ${r.maxOutsideRegionMove} | ${r.maxSeamDisplacementDiff} | ${w.flippedTriangles} / ${w.flippedSlivers} | ${r.singleEdgeRatio.min.toFixed(3)} / ${r.singleEdgeRatio.max.toFixed(3)} | ${r.nonLimitEdgeRatio.min.toFixed(3)} / ${r.nonLimitEdgeRatio.max.toFixed(3)} | ${w.minAreaRatio.toFixed(3)} / ${w.maxAreaRatio.toFixed(3)} | ${w.minAngleBeforeDeg.toFixed(1)} / ${w.minAngleAfterDeg.toFixed(1)} | ${w.maxDisplacementGradient.toFixed(3)} | ${r.newSelfIntersections} | ${[c.dorsal_hump, c.tip_width, c.alar_base_width, c.bridge_width].map((x) => (x ?? 0).toExponential(1)).join(" / ")} |`);
    }
    const sym = reports.find((r) => r.head === "template_symmetrized")!;
    const kl = reports.filter((r) => r.knownLimitFlips > 0);
    md.push(`\nBilinen sinir (-tip_projection + tip_rotation/2 > ${LIMIT_SCORE}): ${kl.length}/${reports.length} kafada ters ucgen; ` +
      kl.map((r) => `${r.head}: en fazla ${r.knownLimitFlips} ucgen (${r.knownLimitCases.length} durum)`).join("; "));
    md.push(`\nSimetri hatasi (simetrize sablon, en buyuk): ${sym.maxSymmetryErrorMm?.toExponential(2)} mm`);
    md.push("\n## Profil olcumleri (duzenlemeden once, orijinal sablon)\n");
    md.push("```json\n" + JSON.stringify(t.profileBefore, null, 1) + "\n```");
    writeFileSync(resolve(OUT, "report.md"), md.join("\n"));

    for (const r of reports) {
      for (const [name, s] of Object.entries(r.singles)) {
        expect(s.error, `${r.head} ${name}`).toBeLessThan(TOL);
        if (name.startsWith("tip_projection")) {
          expect(Math.abs(s.extra.dx_mm!)).toBeLessThan(TOL);
          expect(Math.abs(s.extra.dy_mm!)).toBeLessThan(TOL);
        }
        if (name.startsWith("dorsal_hump")) expect(s.extra.perpendicular_mm!).toBeLessThan(TOL);
        if (name.startsWith("nose_length")) {
          expect(s.extra.perpendicular_mm!).toBeLessThan(TOL);
          expect(s.extra.nasion_move_mm!).toBe(0);
        }
        if (name.startsWith("tip_rotation")) {
          expect(Math.abs(s.extra.radius_change_mm!)).toBeLessThan(TOL);
          expect(Math.abs(s.extra.nasolabial_change_deg! - s.requested)).toBeLessThan(TOL);
        }
        if (/^(tip_width|alar_base_width|bridge_width)/.test(name)) {
          expect(Math.abs(s.extra.left_dx_mm! - s.requested / 2)).toBeLessThan(TOL);
          expect(Math.abs(s.extra.right_dx_mm! + s.requested / 2)).toBeLessThan(TOL);
        }
      }
      for (const v of Object.values(r.combinedMaxError)) expect(v).toBeLessThan(TOL);
      expect(r.maxOutsideRegionMove, r.head).toBe(0);
      expect(r.maxSeamDisplacementDiff, r.head).toBe(0);
      expect(r.integrityWorst.flippedTriangles, r.head).toBe(0);
      expect(r.newSelfIntersections, `${r.head}: ${r.newSelfIntersectionCases.join(",")}`).toBe(0);
      expect(r.singleEdgeRatio.min, `${r.head} ${r.singleEdgeRatio.minCase}`).toBeGreaterThan(0.4);
      expect(r.singleEdgeRatio.max, r.head).toBeLessThan(2.5);
      expect(r.nonLimitEdgeRatio.min, `${r.head} ${r.nonLimitEdgeRatio.minCase}`).toBeGreaterThan(0.4);
      expect(r.nonLimitEdgeRatio.max, r.head).toBeLessThan(2.5);
      expect(r.integrityWorst.flippedSlivers, `${r.head}: dejenere (<1 derece) ucgen ters donmesi`).toBeLessThanOrEqual(1);
    }
    expect(sym.maxSymmetryErrorMm!).toBeLessThan(1e-3);
    expect(sym.symmetrySkipped, "simetri kontrolunde atlanan kose").toBe(0);
  });
});

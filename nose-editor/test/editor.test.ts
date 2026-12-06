// Sozlesme davranisi birim testleri (sozlesme §5-§6, tasarim notu §1, §7).
import { describe, expect, it } from "vitest";
import {
  TOOL_SPECS, ZERO_PARAMETERS, createNoseEditor, applyNoseParameters, NoseEditorError,
  isNearKnownLimit, knownLimitScore, KNOWN_LIMIT_SCORE, EXTRA_TOOL_SPECS, EXTRA_ZERO_PARAMETERS, measureToolChange,
} from "../src/nose/index";
import type { NoseParameters, NoseRig } from "../src/nose/index";
import { loadFixtures, makeInput } from "./fixtures";

const fx = loadFixtures();
const HEAD = 0; // orijinal sablon
const P = (over: Partial<NoseParameters>): NoseParameters => ({ ...ZERO_PARAMETERS, ...over });
const bits = (a: Float32Array) => new Uint32Array(a.buffer, a.byteOffset, a.length);
const sameBits = (a: Float32Array, b: Float32Array) => {
  const x = bits(a), y = bits(b);
  if (x.length !== y.length) return false;
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  return true;
};
const codeOf = (fn: () => unknown): string | undefined => {
  try { fn(); } catch (e) { return e instanceof NoseEditorError ? e.code : `other:${String(e)}`; }
  return undefined;
};
const cloneRig = (): NoseRig => JSON.parse(JSON.stringify(fx.rig)) as NoseRig;

describe("TOOL_SPECS ve ZERO_PARAMETERS", () => {
  it("sozlesme tablosu, sabit sira (aralik genisletmeleri olcumle dogrulandi)", () => {
    expect(TOOL_SPECS.map((s) => [s.id, s.unit, s.min, s.max, s.defaultView])).toEqual([
      ["dorsal_hump", "mm", -4, 2, "right_90"],
      ["tip_projection", "mm", -4, 5, "right_90"],
      ["tip_rotation", "deg", -15, 15, "right_90"],
      ["tip_width", "mm", -4, 2, "front"],
      ["alar_base_width", "mm", -5, 3, "base"],
      ["bridge_width", "mm", -2, 3, "front"],
    ]);
    expect(Object.values(ZERO_PARAMETERS)).toEqual([0, 0, 0, 0, 0, 0]);
    expect(Object.isFrozen(TOOL_SPECS) && Object.isFrozen(ZERO_PARAMETERS)).toBe(true);
  });
});

describe("isNearKnownLimit", () => {
  it("olculmus haritadaki noktalar", () => {
    const at = (p: number, r: number) => isNearKnownLimit({ tip_projection: p, tip_rotation: r });
    // sinir icinde (harita: ters ucgen goruldu)
    expect([at(-4, 15), at(-4, 14), at(-4, 13), at(-3.5, 15), at(-3.5, 14), at(-3, 15)]).toEqual([true, true, true, true, true, true]);
    // sinir disinda (harita: ters ucgen yok)
    expect([at(-4, 12), at(-3.5, 13), at(-3, 14), at(-2.5, 15), at(0, 15), at(4, 15), at(-4, -15), at(0, 0)]).toEqual([false, false, false, false, false, false, false, false]);
  });
  it("skor ve sinirlama", () => {
    expect(knownLimitScore({ tip_projection: -4, tip_rotation: 12 })).toBe(KNOWN_LIMIT_SCORE);
    expect(isNearKnownLimit({ tip_projection: -99, tip_rotation: 99 })).toBe(true); // once aralik sinirlanir: -4, 15
    expect(isNearKnownLimit({ tip_projection: Number.NaN, tip_rotation: 15 })).toBe(false);
  });
  it("geometriyi degistirmez (saf fonksiyon)", () => {
    const ed = createNoseEditor(makeInput(fx, HEAD), fx.rig);
    const p = P({ tip_projection: -4, tip_rotation: 15 });
    const a = ed.apply(p).slice();
    isNearKnownLimit(p);
    expect(sameBits(ed.apply(p), a)).toBe(true);
  });
});

describe("createNoseEditor", () => {
  it("gecerli girdiyle kurulur, tanilar makul", () => {
    const ed = createNoseEditor(makeInput(fx, HEAD), fx.rig);
    expect(ed.renderVertexCount).toBe(fx.manifest.render_vertex_count);
    expect(ed.diagnostics.scaleSuspect).toBe(false);
    expect(ed.diagnostics.seamMaxDeviationM).toBe(0);
    expect(ed.diagnostics.templateVerticesNotRendered).toBe(1092); // goz kureleri
  });

  it("baslangic geometrisini kopyalar (girdi tamponu sonradan degisse de etkilenmez)", () => {
    const input = makeInput(fx, HEAD);
    const ed = createNoseEditor(input, fx.rig);
    const ref = ed.apply(ZERO_PARAMETERS).slice();
    input.basePositions.fill(0);
    expect(sameBits(ed.apply(ZERO_PARAMETERS), ref)).toBe(true);
  });

  it.each([
    ["contract_version", { contract_version: "2.0" }, "CONTRACT_MISMATCH"],
    ["topology_id", { topology_id: "other" }, "TOPOLOGY_MISMATCH"],
    ["rig_id", { rig_id: "nose_v2" }, "RIG_MISMATCH"],
    ["template_vertex_count", { template_vertex_count: 5000 }, "VERTEX_COUNT_MISMATCH"],
  ])("metadata %s uyusmazligi -> hata", (_n, over, code) => {
    expect(codeOf(() => createNoseEditor(makeInput(fx, HEAD, over as never), fx.rig))).toBe(code);
  });

  it("eslemeler: uzunluk, aralik, iki kaynak uyumu", () => {
    const a = makeInput(fx, HEAD); a.renderToTemplate = a.renderToTemplate.slice(1);
    expect(codeOf(() => createNoseEditor(a, fx.rig))).toBe("VERTEX_COUNT_MISMATCH");
    const b = makeInput(fx, HEAD); b.renderToTemplate[5] = 999999; b.metadata.render_to_template[5] = 999999;
    expect(codeOf(() => createNoseEditor(b, fx.rig))).toBe("MAPPING_OUT_OF_RANGE");
    const c = makeInput(fx, HEAD); c.metadata.render_to_template[7] = (c.renderToTemplate[7]! + 1) % 5023;
    expect(codeOf(() => createNoseEditor(c, fx.rig))).toBe("MAPPING_OUT_OF_RANGE");
  });

  it("sonlu olmayan konum ve bozuk ucgen -> INVALID_GEOMETRY", () => {
    const a = makeInput(fx, HEAD); a.basePositions[10] = Number.NaN;
    expect(codeOf(() => createNoseEditor(a, fx.rig))).toBe("INVALID_GEOMETRY");
    const b = makeInput(fx, HEAD); b.triangleIndices[0] = 1e7;
    expect(codeOf(() => createNoseEditor(b, fx.rig))).toBe("INVALID_GEOMETRY");
  });

  it("rig butunlugu", () => {
    const r1 = cloneRig(); r1.regions.tip_width.weights.pop();
    expect(codeOf(() => createNoseEditor(makeInput(fx, HEAD), r1))).toBe("INVALID_RIG");
    const r2 = cloneRig(); r2.regions.bridge_width.vertex_ids[1] = r2.regions.bridge_width.vertex_ids[0]!;
    expect(codeOf(() => createNoseEditor(makeInput(fx, HEAD), r2))).toBe("INVALID_RIG");
    const r3 = cloneRig(); r3.regions.dorsal_hump.weights[0] = 1.5;
    expect(codeOf(() => createNoseEditor(makeInput(fx, HEAD), r3))).toBe("INVALID_RIG");
    const r4 = cloneRig();
    const k = r4.regions.tip_projection.vertex_ids.indexOf(r4.anchors.nose_tip);
    r4.regions.tip_projection.weights[k] = 0.9;
    expect(codeOf(() => createNoseEditor(makeInput(fx, HEAD), r4))).toBe("INVALID_RIG");
    const r5 = cloneRig(); delete (r5.anchors as Partial<NoseRig["anchors"]>).subnasale;
    expect(codeOf(() => createNoseEditor(makeInput(fx, HEAD), r5))).toBe("INVALID_RIG");
  });

  it("anchor GLB'de yoksa MISSING_ANCHOR", () => {
    const r = cloneRig();
    r.anchors.glabella = 3931; // goz kuresi kosesi: fixture GLB'de yok
    expect(codeOf(() => createNoseEditor(makeInput(fx, HEAD), r))).toBe("MISSING_ANCHOR");
  });

  it("aynalanmis GLB -> ORIENTATION_MISMATCH", () => {
    const a = makeInput(fx, HEAD);
    for (let i = 0; i < a.basePositions.length; i += 3) a.basePositions[i] = -a.basePositions[i]!;
    expect(codeOf(() => createNoseEditor(a, fx.rig))).toBe("ORIENTATION_MISMATCH");
    const b = makeInput(fx, HEAD);
    for (let i = 2; i < b.basePositions.length; i += 3) b.basePositions[i] = -b.basePositions[i]!;
    expect(codeOf(() => createNoseEditor(b, fx.rig))).toBe("ORIENTATION_MISMATCH");
  });

  it("olcek supheli (mm ile gelmis model) -> diagnostics.scaleSuspect", () => {
    const a = makeInput(fx, HEAD);
    for (let i = 0; i < a.basePositions.length; i++) a.basePositions[i] = a.basePositions[i]! * 1000;
    expect(createNoseEditor(a, fx.rig).diagnostics.scaleSuspect).toBe(true);
  });
});

describe("apply", () => {
  const ed = createNoseEditor(makeInput(fx, HEAD), fx.rig);
  const base = fx.heads[HEAD]!;

  it("tum sifir -> baslangicla bit duzeyinde ayni", () => {
    expect(sameBits(ed.apply(ZERO_PARAMETERS), base)).toBe(true);
    expect(sameBits(ed.apply(P({ tip_rotation: -0 })), base)).toBe(true);
  });

  it("applyNoseParameters = editor.apply, ayni tampon", () => {
    const a = applyNoseParameters(ed, P({ tip_projection: 2 }));
    const b = ed.apply(P({ tip_projection: 2 }));
    expect(a).toBe(b);
  });

  it("eksik / fazla / sonlu olmayan parametre reddedilir", () => {
    const { bridge_width: _omit, ...five } = ZERO_PARAMETERS;
    expect(codeOf(() => ed.apply(five as NoseParameters))).toBe("MISSING_PARAMETER");
    expect(codeOf(() => ed.apply({ ...ZERO_PARAMETERS, tipProjection: 1 } as NoseParameters))).toBe("UNKNOWN_PARAMETER");
    expect(codeOf(() => ed.apply(P({ tip_width: Number.NaN })))).toBe("NON_FINITE_INPUT");
    expect(codeOf(() => ed.apply(P({ tip_width: Number.POSITIVE_INFINITY })))).toBe("NON_FINITE_INPUT");
    expect(codeOf(() => ed.apply(P({ tip_width: "1" as unknown as number })))).toBe("NON_FINITE_INPUT");
  });

  it("aralik disi deger sinirlanir", () => {
    const a = ed.apply(P({ tip_projection: 99 })).slice();
    const b = ed.apply(P({ tip_projection: 5 }));
    expect(sameBits(a, b)).toBe(true);
    const c = ed.apply(P({ dorsal_hump: -50 })).slice();
    expect(sameBits(c, ed.apply(P({ dorsal_hump: -4 })))).toBe(true);
  });

  it("gecmisten ve anahtar sirasindan bagimsiz", () => {
    const target = P({ dorsal_hump: -2.5, tip_projection: 1.7, tip_rotation: 9, tip_width: -1.2, alar_base_width: -3, bridge_width: 1.1 });
    const fresh = createNoseEditor(makeInput(fx, HEAD), fx.rig).apply(target).slice();
    ed.apply(P({ tip_rotation: -15, alar_base_width: 2 }));
    ed.apply(P({ bridge_width: -2 }));
    const reversed = Object.fromEntries(Object.entries(target).reverse()) as NoseParameters;
    expect(sameBits(ed.apply(reversed), fresh)).toBe(true);
    // +2 -> +1 -> 0 hareketi sonunda kayma birikmez
    ed.apply(P({ tip_projection: 2 })); ed.apply(P({ tip_projection: 1 }));
    expect(sameBits(ed.apply(ZERO_PARAMETERS), base)).toBe(true);
  });

  it("normaller UV dikisinde kesintisiz (ayni sablon kimligi -> ayni normal)", () => {
    const pos = ed.apply(P({ tip_width: -3, tip_rotation: 15 }));
    const n = ed.computeNormals(pos);
    const firstOf = new Map<number, number>();
    let maxDiff = 0;
    for (let i = 0; i < fx.renderToTemplate.length; i++) {
      const t = fx.renderToTemplate[i]!;
      const j = firstOf.get(t);
      if (j === undefined) { firstOf.set(t, i); continue; }
      for (let k = 0; k < 3; k++) maxDiff = Math.max(maxDiff, Math.abs(n[3 * i + k]! - n[3 * j + k]!));
    }
    expect(maxDiff).toBe(0);
  });
});

describe("ek arac: nose_length (istege bagli)", () => {
  const ed = createNoseEditor(makeInput(fx, HEAD), fx.rig);
  const base = fx.heads[HEAD]!;
  const spec = EXTRA_TOOL_SPECS.find((s) => s.id === "nose_length")!;

  it("liste ve sifir degerleri", () => {
    expect(EXTRA_TOOL_SPECS.map((s) => [s.id, s.unit, s.defaultView])).toEqual([["nose_length", "mm", "right_90"]]);
    expect(EXTRA_ZERO_PARAMETERS).toEqual({ nose_length: 0 });
    expect(TOOL_SPECS.length).toBe(6); // sozlesme listesi degismedi
  });

  it("gonderilmezse 0 sayilir; 0 ve undefined baslangicla bit duzeyinde ayni", () => {
    expect(sameBits(ed.apply(ZERO_PARAMETERS), base)).toBe(true);
    expect(sameBits(ed.apply({ ...ZERO_PARAMETERS, nose_length: 0 }), base)).toBe(true);
    expect(sameBits(ed.apply({ ...ZERO_PARAMETERS, nose_length: undefined } as never), base)).toBe(true);
    const a = ed.apply(P({ tip_projection: 2 })).slice();
    expect(sameBits(ed.apply({ ...P({ tip_projection: 2 }), nose_length: 0 }), a)).toBe(true);
  });

  it("sonlu olmayan reddedilir, aralik disi sinirlanir, bilinmeyen anahtar hala reddedilir", () => {
    expect(codeOf(() => ed.apply({ ...ZERO_PARAMETERS, nose_length: Number.NaN }))).toBe("NON_FINITE_INPUT");
    const a = ed.apply({ ...ZERO_PARAMETERS, nose_length: 99 }).slice();
    expect(sameBits(a, ed.apply({ ...ZERO_PARAMETERS, nose_length: spec.max }))).toBe(true);
    expect(codeOf(() => ed.apply({ ...ZERO_PARAMETERS, noseLength: 1 } as never))).toBe("UNKNOWN_PARAMETER");
  });

  it("aralik yalniz uzatma: 0..+3", () => {
    expect([spec.min, spec.max]).toEqual([0, 3]);
    const a = ed.apply({ ...ZERO_PARAMETERS, nose_length: -3 }).slice();
    expect(sameBits(a, base)).toBe(true); // negatif deger 0'a sinirlanir
  });

  it.each([0.75, 1.5, 2.25, 3])("nasion-uc mesafesi tam %s mm degisir, nasion sabit", (v) => {
    const after = ed.apply({ ...ZERO_PARAMETERS, nose_length: v }).slice();
    const m = measureToolChange(ed, base, after, "nose_length");
    expect(Math.abs(m.measured - v)).toBeLessThan(1e-3);
    expect(m.extra.perpendicular_mm!).toBeLessThan(1e-3);
    expect(m.extra.nasion_move_mm!).toBe(0);
  });

  it("anahtar sirasindan ve gecmisten bagimsiz", () => {
    const target = { ...P({ tip_projection: -1.5, tip_rotation: 6, alar_base_width: -2 }), nose_length: 2.5 };
    const fresh = createNoseEditor(makeInput(fx, HEAD), fx.rig).apply(target).slice();
    ed.apply({ ...ZERO_PARAMETERS, nose_length: 3 });
    const reversed = Object.fromEntries(Object.entries(target).reverse()) as typeof target;
    expect(sameBits(ed.apply(reversed), fresh)).toBe(true);
  });
});

// Ince ayar araci (sadece TUNE=1 ile calisir): rig degisikliginin butunluk etkisini hizli olcer.
// Kullanim (PowerShell): $env:TUNE=1; npx vitest run test/tune.test.ts; Remove-Item Env:TUNE
// Cikti: <REPORT_DIR>/tune.json (bkz. fixtures.ts)
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "vitest";
import { TOOL_SPECS, ZERO_PARAMETERS, createNoseEditor } from "../src/nose/index";
import type { NoseParameters } from "../src/nose/index";
import { loadFixtures, makeInput, REPORT_DIR } from "./fixtures";
import { integrity, intersectingPairs, makeMeshContext } from "./meshMetrics";

describe.runIf(process.env.TUNE === "1")("ince ayar", () => {
  it("butunluk ozeti", async () => {
    const fx = loadFixtures();
    const ids = new Set<number>();
    for (const s of TOOL_SPECS) for (const id of fx.rig.regions[s.id].vertex_ids) ids.add(id);
    const ctx = makeMeshContext(fx.triangles, fx.renderToTemplate, ids);
    type Agg = { flipHeads: number; flipsMax: number; minEdge: number; maxEdge: number; maxGrad: number; interHeads: number; worst: string };
    const agg = (): Agg => ({ flipHeads: 0, flipsMax: 0, minEdge: Infinity, maxEdge: 0, maxGrad: 0, interHeads: 0, worst: "" });
    const singles: Record<string, Agg> = {};
    const corners = agg();
    const pairs: Record<string, Agg> = {};
    for (let h = 0; h < fx.heads.length; h++) {
      await new Promise<void>((r) => setImmediate(r)); // Vitest isci RPC zaman asimini onler
      const ed = createNoseEditor(makeInput(fx, h), fx.rig);
      const B = fx.heads[h]!;
      const b0 = intersectingPairs(ctx, B);
      const run = (p: NoseParameters, a: Agg, name: string, inter: boolean) => {
        const out = ed.apply(p).slice();
        const g = integrity(ctx, B, out);
        if (g.flippedTriangles > 0) a.flipHeads++;
        a.flipsMax = Math.max(a.flipsMax, g.flippedTriangles);
        if (g.minEdgeRatio < a.minEdge) { a.minEdge = g.minEdgeRatio; a.worst = `${fx.manifest.heads[h]} ${name}`; }
        a.maxEdge = Math.max(a.maxEdge, g.maxEdgeRatio);
        a.maxGrad = Math.max(a.maxGrad, g.maxDisplacementGradient);
        if (inter) { let n = 0; for (const q of intersectingPairs(ctx, out)) if (!b0.has(q)) n++; if (n) a.interHeads++; }
      };
      for (const s of TOOL_SPECS) for (const v of [s.min, s.max]) {
        const key = `${s.id}=${v}`;
        run({ ...ZERO_PARAMETERS, [s.id]: v }, (singles[key] ??= agg()), key, true);
      }
      for (let mask = 0; mask < 64; mask++) {
        const p = { ...ZERO_PARAMETERS };
        TOOL_SPECS.forEach((s, k) => { p[s.id] = mask & (1 << k) ? s.max : s.min; });
        run(p, corners, `corner_${mask}`, true);
      }
      // iki aracli uc kombinasyonlar (hangi ciftin sorun yarattigini ayirmak icin)
      for (let i = 0; i < TOOL_SPECS.length; i++) for (let j = i + 1; j < TOOL_SPECS.length; j++) {
        const si = TOOL_SPECS[i]!, sj = TOOL_SPECS[j]!;
        for (const vi of [si.min, si.max]) for (const vj of [sj.min, sj.max]) {
          const key = `${si.id}=${vi} + ${sj.id}=${vj}`;
          run({ ...ZERO_PARAMETERS, [si.id]: vi, [sj.id]: vj }, (pairs[key] ??= agg()), key, false);
        }
      }
    }
    const badPairs = Object.fromEntries(Object.entries(pairs).filter(([, a]) => a.flipHeads > 0 || a.minEdge < 0.4));
    mkdirSync(REPORT_DIR, { recursive: true });
    writeFileSync(resolve(REPORT_DIR, "tune.json"), JSON.stringify({ singles, corners, badPairs }, null, 1));
  }, 600_000);
});

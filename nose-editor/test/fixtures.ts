// Test verisi yukleyici.
//
// Rig: her zaman modulun yanindaki dosya (src/nose/nose_rig_v1.json); NOSE_RIG_PATH ile degistirilebilir (ince ayar taramasi).
// Fixture (oncelik sirasiyla):
//   1) NOSE_FIXTURE_DIR ortam degiskeni
//   2) <OUT_DIR>/fixtures/manifest.json varsa tam matris (33 kafa; FLAME dosyasiyla yerelde uretilir, repoya girmez)
//   3) repodaki kucuk fixture: test/fixtures/flame2023_open_template (sablon + simetrize sablon, CC BY 4.0, ATTRIBUTION.md)
// Rapor klasoru: NOSE_REPORT_DIR; yoksa <OUT_DIR>/validation (OUT_DIR varsa); yoksa isletim sisteminin gecici klasoru.
// Boylece ekip arkadasinin makinesinde testler calisir ve repoya rapor dosyasi yazilmaz.
import { existsSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { HeadGeometryInput, NoseEditorMetadata, NoseRig } from "../src/nose/types";

const here = dirname(fileURLToPath(import.meta.url));
export const OUT_DIR = process.env.NOSE_OUT_DIR ?? resolve(here, "../../out");
const BUNDLED_FIX = resolve(here, "fixtures/flame2023_open_template");
const FULL_FIX = resolve(OUT_DIR, "fixtures");

export const FIXTURE_DIR: string =
  process.env.NOSE_FIXTURE_DIR ?? (existsSync(resolve(FULL_FIX, "manifest.json")) ? FULL_FIX : BUNDLED_FIX);
export const FIXTURE_KIND: "full" | "bundled" | "custom" =
  process.env.NOSE_FIXTURE_DIR ? "custom" : FIXTURE_DIR === FULL_FIX ? "full" : "bundled";
export const RIG_PATH: string = process.env.NOSE_RIG_PATH ?? resolve(here, "../src/nose/nose_rig_v1.json");
export const REPORT_DIR: string =
  process.env.NOSE_REPORT_DIR ?? (existsSync(OUT_DIR) ? resolve(OUT_DIR, "validation") : resolve(tmpdir(), "nose-validation"));

function need(path: string): string {
  if (!existsSync(path)) {
    throw new Error(`Test verisi yok: ${path}\nRepodaki kucuk fixture eksikse: python tools/nose_rig/make_fixtures.py ... minimal`);
  }
  return path;
}

function u32(name: string): Uint32Array {
  const b = readFileSync(need(resolve(FIXTURE_DIR, name)));
  return new Uint32Array(b.buffer, b.byteOffset, b.byteLength / 4).slice();
}

export interface Fixtures {
  rig: NoseRig;
  manifest: { template_vertex_count: number; render_vertex_count: number; triangle_count: number; heads: string[] };
  renderToTemplate: Uint32Array;
  triangles: Uint32Array;
  mirror: Uint32Array;
  heads: Float32Array[];
}

let cache: Fixtures | undefined;

export function loadFixtures(): Fixtures {
  if (cache) return cache;
  const rig = JSON.parse(readFileSync(need(RIG_PATH), "utf8")) as NoseRig;
  const manifest = JSON.parse(readFileSync(need(resolve(FIXTURE_DIR, "manifest.json")), "utf8")) as Fixtures["manifest"];
  const hb = readFileSync(need(resolve(FIXTURE_DIR, "heads.f32")));
  const all = new Float32Array(hb.buffer, hb.byteOffset, hb.byteLength / 4);
  const n3 = manifest.render_vertex_count * 3;
  if (all.length !== n3 * manifest.heads.length) throw new Error("heads.f32 boyutu manifest ile uyusmuyor.");
  const heads = manifest.heads.map((_, k) => all.slice(k * n3, (k + 1) * n3));
  cache = { rig, manifest, renderToTemplate: u32("render_to_template.u32"), triangles: u32("triangles.u32"), mirror: u32("mirror_map.u32"), heads };
  return cache;
}

export function makeInput(fx: Fixtures, head: number, overrides: Partial<NoseEditorMetadata> = {}): HeadGeometryInput {
  const metadata: NoseEditorMetadata = {
    contract_version: "1.0",
    reconstruction_id: "00000000-0000-4000-8000-000000000000",
    topology_id: "flame2023_open_v1",
    rig_id: "nose_v1",
    template_vertex_count: fx.manifest.template_vertex_count,
    render_to_template: Array.from(fx.renderToTemplate),
    scale_source: "template_estimate",
    ...overrides,
  };
  return {
    basePositions: fx.heads[head]!.slice(),
    triangleIndices: fx.triangles.slice(),
    renderToTemplate: fx.renderToTemplate.slice(),
    metadata,
  };
}

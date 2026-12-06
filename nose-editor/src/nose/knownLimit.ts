// Bilinen sinir (tasarim notu §5): uc geri itme ile uc kalkikligi birlikte cok yuksekken
// uc ustu yan duvarinda birkac ucgenin normali 90 dereceyi asabilir (kendi icine gecme yok).
// Olculmus harita (33 kafa): sorun yalnizca  -tip_projection(mm) + tip_rotation(deg)/2 > 10  iken goruldu.
// Bu yardimci geometriyi DEGISTIRMEZ; arayuz isterse hafif bir uyari gostermek icin kullanir.

import type { NoseParameters } from "./types";
import { TOOL_SPECS } from "./toolSpecs";

const PROJ = TOOL_SPECS.find((s) => s.id === "tip_projection")!;
const ROT = TOOL_SPECS.find((s) => s.id === "tip_rotation")!;

/** Sinir skoru esigi: -tip_projection(mm) + tip_rotation(deg)/2 bu degeri asarsa sinirdayiz. */
export const KNOWN_LIMIT_SCORE = 10;

/** -tip_projection(mm) + tip_rotation(deg)/2. Aralik disi degerler once TOOL_SPECS araligina sinirlanir. */
export function knownLimitScore(parameters: Readonly<Pick<NoseParameters, "tip_projection" | "tip_rotation">>): number {
  const proj = Math.min(PROJ.max, Math.max(PROJ.min, parameters.tip_projection));
  const rot = Math.min(ROT.max, Math.max(ROT.min, parameters.tip_rotation));
  return -proj + rot / 2;
}

/**
 * true: parametreler olculmus bilinen sinirin icinde (or. -4 mm ile >= 13 deg, -3.5 ile >= 14, -3 ile 15).
 * Sonlu olmayan girdide false doner; dogrulama zaten editor.apply'da yapilir.
 */
export function isNearKnownLimit(parameters: Readonly<Pick<NoseParameters, "tip_projection" | "tip_rotation">>): boolean {
  const { tip_projection: p, tip_rotation: r } = parameters;
  if (!Number.isFinite(p) || !Number.isFinite(r)) return false;
  return knownLimitScore(parameters) > KNOWN_LIMIT_SCORE;
}

import type { ExtraParameters, ExtraToolId, NoseParameters, NoseToolId, RigAnchor, ToolSpec } from "./types";

/** Sozlesme §5 tablosu, sabit disa aktarma sirasi. */
export const TOOL_SPECS: readonly ToolSpec[] = Object.freeze([
  { id: "dorsal_hump", label: "Burun sırtı kemeri", unit: "mm", min: -4, max: 2, defaultView: "right_90" },
  { id: "tip_projection", label: "Burun ucu çıkıklığı", unit: "mm", min: -4, max: 5, defaultView: "right_90" },
  { id: "tip_rotation", label: "Burun ucu kalkıklığı", unit: "deg", min: -15, max: 15, defaultView: "right_90" },
  { id: "tip_width", label: "Burun ucu genişliği", unit: "mm", min: -4, max: 2, defaultView: "front" },
  { id: "alar_base_width", label: "Kanat tabanı genişliği", unit: "mm", min: -5, max: 3, defaultView: "base" },
  { id: "bridge_width", label: "Burun sırtı genişliği", unit: "mm", min: -2, max: 3, defaultView: "front" },
].map((s) => Object.freeze(s as ToolSpec)));

export const TOOL_IDS: readonly NoseToolId[] = Object.freeze(TOOL_SPECS.map((s) => s.id));

/**
 * Ek araclar (F14). Sozlesmedeki alti aracin ardindan, bu sirayla. Parametreleri istege baglidir.
 * nose_length: uc bolgesi (tip_projection bolgesi ve agirliklari) nasion->nose_tip yonunde oteleme;
 * nasion bolge disinda oldugu icin |nasion - nose_tip| tam deger kadar degisir.
 * Aralik 0..+3 (yalniz uzatma), 33 kafa taramasina gore:
 *  - kisaltma (negatif) uc geri itme ve kalkiklikla birlikte -1 mm'de bile bilinen sinirin disinda ters ucgen uretti;
 *  - uzatma ters ucgen uretmedi, ama uc cikikligi +5 ve kalkiklik -15 ile birlikte kenar gerilmesi
 *    +3'te 2,49, +4'te 2,59, +5'te 2,69 oldu (esik 2,5). Bu yuzden ust sinir +3.
 */
export const EXTRA_TOOL_SPECS: readonly ToolSpec<ExtraToolId>[] = Object.freeze([
  { id: "nose_length", label: "Burun uzunluğu", unit: "mm", min: 0, max: 3, defaultView: "right_90" },
].map((s) => Object.freeze(s as ToolSpec<ExtraToolId>)));

export const EXTRA_TOOL_IDS: readonly ExtraToolId[] = Object.freeze(EXTRA_TOOL_SPECS.map((s) => s.id));

export const EXTRA_ZERO_PARAMETERS: Readonly<ExtraParameters> = Object.freeze({ nose_length: 0 });

/** Ek araclarin kullandigi rig bolgesi (yeni bolge gerekmez) ve referans anchor'u. */
export const EXTRA_TOOL_REGION: Readonly<Record<ExtraToolId, NoseToolId>> = Object.freeze({ nose_length: "tip_projection" });
export const EXTRA_TOOL_REFERENCE_ANCHORS: Readonly<Record<ExtraToolId, readonly RigAnchor[]>> = Object.freeze({
  nose_length: ["nose_tip"],
});

export const ZERO_PARAMETERS: Readonly<NoseParameters> = Object.freeze({
  dorsal_hump: 0,
  tip_projection: 0,
  tip_rotation: 0,
  tip_width: 0,
  alar_base_width: 0,
  bridge_width: 0,
});

export const RIG_ANCHORS: readonly RigAnchor[] = Object.freeze([
  "nose_tip", "dorsal_peak", "tip_left", "tip_right",
  "alar_base_left", "alar_base_right", "bridge_left", "bridge_right",
  "nasion", "subnasale", "glabella", "labrale_superius",
  "alar_crease_left", "alar_crease_right",
]);

/** Her aracin referans anchor'lari: agirliklari tam 1 olmak zorunda. */
export const TOOL_REFERENCE_ANCHORS: Readonly<Record<NoseToolId, readonly RigAnchor[]>> = Object.freeze({
  dorsal_hump: ["dorsal_peak"],
  tip_projection: ["nose_tip"],
  tip_rotation: ["nose_tip"],
  tip_width: ["tip_left", "tip_right"],
  alar_base_width: ["alar_base_left", "alar_base_right"],
  bridge_width: ["bridge_left", "bridge_right"],
});

export const WIDTH_TOOLS = ["tip_width", "alar_base_width", "bridge_width"] as const;
export type WidthToolId = (typeof WIDTH_TOOLS)[number];

export const WIDTH_ANCHOR_PAIRS: Readonly<Record<WidthToolId, readonly [RigAnchor, RigAnchor]>> = Object.freeze({
  tip_width: ["tip_left", "tip_right"],
  alar_base_width: ["alar_base_left", "alar_base_right"],
  bridge_width: ["bridge_left", "bridge_right"],
});

// Entegrasyon Sozlesmesi v1 tipleri (birebir kopya) + onaylanan ek oneriler.
// contracts.ts olusunca sozlesme tipleri oradan alinacak, bu kopya silinecek.

export type NoseToolId =
  | "dorsal_hump" | "tip_projection" | "tip_rotation"
  | "tip_width" | "alar_base_width" | "bridge_width";
export type NoseParameters = Record<NoseToolId, number>;

/**
 * Ek araclar (F14, sozlesme v1 disi, geriye uyumlu): parametreleri ISTEGE BAGLIDIR, gonderilmezse 0 sayilir.
 * Sozlesmedeki alti arac, TOOL_SPECS ve rig bolgeleri degismez; ek araclar ayri listede (EXTRA_TOOL_SPECS).
 */
export type ExtraToolId = "nose_length";
export type ExtraParameters = Record<ExtraToolId, number>;
/** apply girdisi: alti sozlesme degeri (zorunlu) + ek araclar (istege bagli). */
export type EditParameters = Readonly<NoseParameters> & Readonly<Partial<ExtraParameters>>;
export type Unit = "mm" | "deg";
export type StandardView = "front" | "right_45" | "left_45" | "right_90" | "left_90" | "base";

export interface ToolSpec<Id extends string = NoseToolId> {
  id: Id;
  label: string;
  unit: Unit;
  min: number;
  max: number;
  defaultView: StandardView;
}

export type ScaleSource = "template_estimate" | "measured_reference";

export interface NoseEditorMetadata {
  contract_version: "1.0";
  reconstruction_id: string;
  topology_id: "flame2023_open_v1";
  rig_id: "nose_v1";
  template_vertex_count: number;
  render_to_template: number[];
  scale_source: ScaleSource;
}

/** Sozlesme v1 anchor'lari + ekip onayli ekler (nasion, subnasale, glabella, labrale_superius, alar_crease_*). */
export type RigAnchor =
  | "nose_tip" | "dorsal_peak" | "tip_left" | "tip_right"
  | "alar_base_left" | "alar_base_right" | "bridge_left" | "bridge_right"
  | "nasion" | "subnasale" | "glabella" | "labrale_superius"
  | "alar_crease_left" | "alar_crease_right";

export interface RigRegion {
  vertex_ids: number[];
  weights: number[];
}

export interface NoseRig {
  contract_version: "1.0";
  topology_id: NoseEditorMetadata["topology_id"];
  rig_id: NoseEditorMetadata["rig_id"];
  template_vertex_count: number;
  anchors: Record<RigAnchor, number>;
  regions: Record<NoseToolId, RigRegion>;
}

export interface HeadGeometryInput {
  basePositions: Float32Array;
  triangleIndices: Uint32Array;
  renderToTemplate: Uint32Array;
  metadata: NoseEditorMetadata;
}

export type Vec3 = readonly [number, number, number];

/** Editorun kisiye ozel olarak bir kez hesapladigi referans cercevesi (metre). */
export interface NoseFrame {
  /** tip_rotation pivotu = baslangic geometrisindeki subnasale. */
  readonly rotationPivot: Vec3;
  /** dorsal_hump hareket yonu: YZ duzleminde nasion->nose_tip dogrusuna dik, one-yukari birim vektor. */
  readonly humpDirection: Vec3;
  /** Genislik araclari: anchor ciftinin orta noktasi x_c ve yari acikligi h (metre). */
  readonly widthCenters: Readonly<Record<"tip_width" | "alar_base_width" | "bridge_width", { xc: number; h: number }>>;
  /** nose_length hareket yonu: YZ duzleminde nasion->nose_tip birim vektoru. */
  readonly lengthDirection: Vec3;
}

export interface NoseEditorDiagnostics {
  /** nasion - nose_tip mesafesi (mm). 30-70 disinda scaleSuspect=true. */
  readonly nasalLengthMm: number;
  readonly scaleSuspect: boolean;
  /** Ayni sablon kimligine sahip render koselerinin baslangic konumlari arasindaki en buyuk fark (m). */
  readonly seamMaxDeviationM: number;
  /** Rig bolgelerinde olup GLB'de bulunmayan kose sayisi (arac basina). */
  readonly missingRegionVertices: Readonly<Record<NoseToolId, number>>;
  /** Bu kisideki yari genislikler h (mm). */
  readonly widthHalfSpanMm: Readonly<Record<"tip_width" | "alar_base_width" | "bridge_width", number>>;
  /** Sablon koselerinin GLB'de bulunmayan sayisi (or. goz kureleri ayri dugumde). */
  readonly templateVerticesNotRendered: number;
}

export interface NoseEditor {
  /**
   * Sozlesme: alti mutlak degerden guncel konumlar. Ek araclar (nose_length) istege baglidir, yoksa 0.
   * Donen dizi editore aittir; bir sonraki apply'a kadar gecerlidir.
   */
  apply(parameters: EditParameters): Float32Array;
  /** Onayli ek: UV dikisinde kesintisiz, alan agirlikli kose normalleri. */
  computeNormals(positions: Float32Array, out?: Float32Array): Float32Array;
  /** Onayli ek: verilen konum dizisinde tum anchor'larin konumu (metre). F15 olcumleri icin. */
  anchorPositions(positions: Float32Array): Record<RigAnchor, Vec3>;
  readonly frame: NoseFrame;
  readonly diagnostics: NoseEditorDiagnostics;
  readonly renderVertexCount: number;
}

export type NoseEditorErrorCode =
  | "CONTRACT_MISMATCH" | "TOPOLOGY_MISMATCH" | "RIG_MISMATCH"
  | "VERTEX_COUNT_MISMATCH" | "MAPPING_OUT_OF_RANGE" | "INVALID_GEOMETRY"
  | "INVALID_RIG" | "MISSING_ANCHOR" | "ORIENTATION_MISMATCH"
  | "MISSING_PARAMETER" | "UNKNOWN_PARAMETER" | "NON_FINITE_INPUT";

export class NoseEditorError extends Error {
  readonly code: NoseEditorErrorCode;
  constructor(code: NoseEditorErrorCode, message: string) {
    super(message);
    this.name = "NoseEditorError";
    this.code = code;
  }
}

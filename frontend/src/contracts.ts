/**
 * Ekip entegrasyon sözleşmesi v1 — TypeScript tarafı.
 * Alan adları, birimler ve imzalar sözleşmeyle birebir aynıdır; değiştirmeden önce ekiple konuşun.
 * Dış veride (HTTP, GLB extras, JSON) anahtarlar snake_case olarak aynen korunur.
 */

// ---------------------------------------------------------------- Görünümler ve yükleme alanları

export type StandardView = 'front' | 'right_45' | 'left_45' | 'right_90' | 'left_90' | 'base';
/** `base`: basal açı (baş geride, burun ucu kaş hizasında; burun tabanı ve delikler). Sözleşme v1'e eklenen isteğe bağlı fotoğraf alanıdır. */
export type PhotoSlot = StandardView;
export type SourceSlot = PhotoSlot | 'video';
export type CompareMode = 'side_by_side' | 'wipe';

export const REQUIRED_PHOTO_SLOTS = ['front', 'right_45', 'left_45'] as const satisfies readonly PhotoSlot[];
export const OPTIONAL_PHOTO_SLOTS = ['right_90', 'left_90', 'base'] as const satisfies readonly PhotoSlot[];

export type CaptureFiles = {
  front: File;
  right_45: File;
  left_45: File;
  right_90?: File;
  left_90?: File;
  base?: File;
  video?: File;
};

// ---------------------------------------------------------------- API hataları

export type ErrorCode =
  | 'MISSING_INPUT'
  | 'INVALID_IMAGE'
  | 'UNSUPPORTED_INPUT'
  | 'FACE_NOT_FOUND'
  | 'WRONG_VIEW'
  | 'IMAGE_BLURRED'
  | 'INSUFFICIENT_GEOMETRY'
  | 'GPU_UNAVAILABLE'
  | 'BUILD_FAILED';

export interface ApiErrorEnvelope {
  error: {
    code: ErrorCode;
    message: string;
    field: SourceSlot | null;
    reconstruction_id: string;
  };
}

export interface ReconstructionResult {
  reconstructionId: string;
  originalGlb: ArrayBuffer;
}

// ---------------------------------------------------------------- GLB düzenleme bilgileri

export type ScaleSource = 'template_estimate' | 'measured_reference';

export interface NoseEditorMetadata {
  contract_version: '1.0';
  reconstruction_id: string;
  topology_id: 'flame2023_open_v1';
  rig_id: 'nose_v1';
  template_vertex_count: number;
  render_to_template: number[];
  scale_source: ScaleSource;
}

// ---------------------------------------------------------------- Burun araçları

export type NoseToolId =
  | 'dorsal_hump'
  | 'tip_projection'
  | 'tip_rotation'
  | 'tip_width'
  | 'alar_base_width'
  | 'bridge_width';
export type NoseParameters = Record<NoseToolId, number>;
export type Unit = 'mm' | 'deg';

export interface ToolSpec {
  id: NoseToolId;
  label: string;
  unit: Unit;
  min: number;
  max: number;
  defaultView: StandardView;
}

export type RigAnchor =
  | 'nose_tip'
  | 'dorsal_peak'
  | 'tip_left'
  | 'tip_right'
  | 'alar_base_left'
  | 'alar_base_right'
  | 'bridge_left'
  | 'bridge_right';

export interface RigRegion {
  vertex_ids: number[];
  weights: number[];
}

export interface NoseRig {
  contract_version: '1.0';
  topology_id: NoseEditorMetadata['topology_id'];
  rig_id: NoseEditorMetadata['rig_id'];
  template_vertex_count: number;
  anchors: Record<RigAnchor, number>;
  regions: Record<NoseToolId, RigRegion>;
}

// ---------------------------------------------------------------- Ali ↔ Alperen

export interface HeadGeometryInput {
  basePositions: Float32Array;
  triangleIndices: Uint32Array;
  renderToTemplate: Uint32Array;
  metadata: NoseEditorMetadata;
}

export interface NoseEditor {
  apply(parameters: Readonly<NoseParameters>): Float32Array;
}

// ---------------------------------------------------------------- Dışa aktarma

export type ChangeEntry =
  | { tool: 'tip_rotation'; value: number; unit: 'deg' }
  | { tool: Exclude<NoseToolId, 'tip_rotation'>; value: number; unit: 'mm' };

export interface ChangesExport {
  contract_version: '1.0';
  reconstruction_id: string;
  topology_id: NoseEditorMetadata['topology_id'];
  rig_id: NoseEditorMetadata['rig_id'];
  model: string;
  changes: ChangeEntry[];
}

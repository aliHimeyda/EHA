import type { ChangeEntry, ChangesExport, NoseEditorMetadata, NoseParameters } from '@/contracts';
import { TOOL_SPECS } from '@/nose';

/**
 * Sözleşme §7: yalnızca sıfırdan farklı son değerler, araç tablosu sırasıyla.
 * Sıfırlamadan sonra `changes` boş dizidir.
 */
export function buildChangesExport(
  metadata: NoseEditorMetadata,
  parameters: Readonly<NoseParameters>,
): ChangesExport {
  const reconstructionId = metadata.reconstruction_id.toLowerCase();
  const changes: ChangeEntry[] = TOOL_SPECS.filter((spec) => parameters[spec.id] !== 0).map((spec) =>
    spec.id === 'tip_rotation'
      ? { tool: 'tip_rotation', value: parameters.tip_rotation, unit: 'deg' }
      : { tool: spec.id as Exclude<typeof spec.id, 'tip_rotation'>, value: parameters[spec.id], unit: 'mm' },
  );
  return {
    contract_version: '1.0',
    reconstruction_id: reconstructionId,
    topology_id: metadata.topology_id,
    rig_id: metadata.rig_id,
    model: `${reconstructionId}_original.glb`,
    changes,
  };
}

export function changesExportBlob(data: ChangesExport): Blob {
  return new Blob([JSON.stringify(data, null, 2) + '\n'], { type: 'application/json' });
}

export function glbBlob(bytes: ArrayBuffer): Blob {
  return new Blob([bytes], { type: 'model/gltf-binary' });
}

/** Tarayıcıda dosya indirmesini başlatır. */
export function downloadBlob(blob: Blob, fileName: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = fileName;
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 30_000);
}

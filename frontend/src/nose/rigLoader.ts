import type { NoseEditorMetadata, NoseRig, NoseToolId, RigAnchor, RigRegion } from '@/contracts';
import { NOSE_TOOL_IDS } from './toolSpecs';

export interface LoadedRig {
  rig: NoseRig;
  /** true ise gerçek rig bulunamadı; araçlar geometriyi değiştirmez (yalnızca geliştirmede). */
  placeholder: boolean;
}

let cached: Promise<NoseRig | null> | null = null;

/** Alperen'in frontend ile birlikte dağıtılan `nose_rig_v1.json` dosyasını bir kez okur. */
export function fetchNoseRig(url: string): Promise<NoseRig | null> {
  cached ??= fetch(url, { cache: 'force-cache' })
    .then(async (response) => {
      if (!response.ok) return null;
      const type = response.headers.get('content-type') ?? '';
      if (!type.includes('json')) return null; // Vite, olmayan dosyada index.html döndürebilir
      return (await response.json()) as NoseRig;
    })
    .catch(() => null);
  return cached;
}

/** Rig henüz teslim edilmemişse geliştirme sırasında akışı denemek için boş bölgeli rig. */
export function createPlaceholderRig(metadata: NoseEditorMetadata): NoseRig {
  const anchors = Object.fromEntries(
    (['nose_tip', 'dorsal_peak', 'tip_left', 'tip_right', 'alar_base_left', 'alar_base_right', 'bridge_left', 'bridge_right'] as RigAnchor[]).map(
      (anchor) => [anchor, 0],
    ),
  ) as Record<RigAnchor, number>;
  const regions = {} as Record<NoseToolId, RigRegion>;
  for (const id of NOSE_TOOL_IDS) regions[id] = { vertex_ids: [], weights: [] };
  return {
    contract_version: '1.0',
    topology_id: metadata.topology_id,
    rig_id: metadata.rig_id,
    template_vertex_count: metadata.template_vertex_count,
    anchors,
    regions,
  };
}

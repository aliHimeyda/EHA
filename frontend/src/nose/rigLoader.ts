import type { NoseRig } from '@nose-editor/index';
import bundledRig from '@nose-editor/nose_rig_v1.json';

/** nose-editor paketiyle birlikte gelen rig (build_rig.py çıktısı); uygulamaya gömülüdür. */
export const BUNDLED_NOSE_RIG = bundledRig as NoseRig;

let cached: Promise<NoseRig | null> | null = null;

/**
 * İsteğe bağlı: VITE_NOSE_RIG_URL ile verilen başka bir rig dosyasını bir kez okur.
 * Bulunamazsa null döner; çağıran paketteki rig ile devam eder.
 */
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

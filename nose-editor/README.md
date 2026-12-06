# Burun deformasyon modülü (TypeScript)

Sahibi: Alperen. Sözleşme: `docs_for_agents/3D_Burun_Takim_Entegrasyon_Sozlesmesi_v1.md` §5–§8 + ekip onaylı ekler. Yöntem ve ölçümler: `docs/nose/tasarim_notu.md`.

> Bağımsız paket. Frontend bu klasörü alias ile import eder ya da `src/nose/` klasörünü kopyalar; tipler `contracts.ts` oluşunca oradan alınır. Modül Three.js'e bağımlı değildir.

## Dışa aktarılanlar (`src/nose/index.ts`)

| Ad | Sözleşme | Açıklama |
|---|---|---|
| `TOOL_SPECS`, `ZERO_PARAMETERS` | §5 | Altı araç, sabit sıra, dondurulmuş. Aralıklar ölçümle genişletildi: kemer −4/+2, uç çıkıklığı −4/+5, kalkıklık ±15°, uç genişliği −4/+2, kanat tabanı −5/+3, sırt genişliği −2/+3 (mm) |
| `EXTRA_TOOL_SPECS`, `EXTRA_ZERO_PARAMETERS` | ek (F14) | Ek araç `nose_length` (Burun uzunluğu, 0/+3 mm, `right_90`). Parametresi **isteğe bağlıdır**: gönderilmezse 0. Arayüz bu aracı göstermek isterse listeyi buradan okur; göstermezse hiçbir şey değişmez |
| `createNoseEditor(input, rig)` | §6 | Doğrular, başlangıç geometrisini kopyalar, şablon→render eşlemesini bir kez kurar. Uyuşmazlıkta `NoseEditorError` |
| `applyNoseParameters(editor, p)` = `editor.apply(p)` | §6 | Altı mutlak değerden (+ isteğe bağlı `nose_length`) `Float32Array` (3·N, metre). **Dönen dizi editöre aittir; bir sonraki `apply`'a kadar geçerlidir** |
| `editor.computeNormals(positions, out?)` | onaylı ek | UV dikişinde kesintisiz normaller. **Orijinal ve düzenlenmiş mesh'in ikisinde de** kullanın (aksi hâlde sıfırda bile ışık farkı görünür) |
| `editor.anchorPositions(positions)` | onaylı ek | 14 anchor'ın konumu (F15 için) |
| `editor.diagnostics`, `editor.frame` | onaylı ek | Ölçek şüphesi, dikiş sapması, yarı genişlikler; pivot, kemer yönü, genişlik merkezleri, burun uzunluğu yönü |
| `measureProfile(anchors)` | F15 | Alın–burun, burun–dudak açısı, Goode oranı, burun uzunluğu, uç çıkıklığı, genişlikler |
| `measureToolChange(editor, before, after, tool)` | doğrulama | Aracın kendi biriminde ölçülen değişim |
| `isNearKnownLimit(p)`, `knownLimitScore(p)`, `KNOWN_LIMIT_SCORE` | onaylı ek | `−tip_projection + tip_rotation/2 > 10` ise `true`. Geometriyi değiştirmez; arayüz isterse hafif bir uyarı gösterir |
| `NoseEditorError` (`code`) | onaylı ek | `CONTRACT_MISMATCH, TOPOLOGY_MISMATCH, RIG_MISMATCH, VERTEX_COUNT_MISMATCH, MAPPING_OUT_OF_RANGE, INVALID_GEOMETRY, INVALID_RIG, MISSING_ANCHOR, ORIENTATION_MISMATCH, MISSING_PARAMETER, UNKNOWN_PARAMETER, NON_FINITE_INPUT` |

Rig: `src/nose/nose_rig_v1.json` (üretici `build_rig.py 0.2`, 18 KB). Pakete `import` ile gömülür.

## Örnek kullanım (Ali)

```ts
import rig from "./nose/nose_rig_v1.json";
import { createNoseEditor, ZERO_PARAMETERS, isNearKnownLimit, type NoseRig } from "./nose";

const editor = createNoseEditor({ basePositions, triangleIndices, renderToTemplate, metadata }, rig as NoseRig);
const n0 = editor.computeNormals(basePositions);          // orijinal görünüm de aynı normal hesabını kullansın
const pos = editor.apply({ ...ZERO_PARAMETERS, alar_base_width: -2 });
editedGeometry.attributes.position.array.set(pos);
editedGeometry.attributes.normal.array.set(editor.computeNormals(pos));
if (isNearKnownLimit(params)) showSoftHint();             // isteğe bağlı

// Ek araç (isteğe bağlı): EXTRA_TOOL_SPECS'ten kaydırıcı üretilir, değer aynı nesneye eklenir
const pos2 = editor.apply({ ...ZERO_PARAMETERS, nose_length: 2 });
```

## Testler

```powershell
npm install
npx vitest run
```

- **Varsayılan:** repodaki küçük fixture (`test/fixtures/flame2023_open_template`, ~230 KB, FLAME 2023 Open türevi, CC BY 4.0 — bkz. `ATTRIBUTION.md`). Birim testleri + 2 kafada tam doğrulama matrisi. Rapor işletim sisteminin geçici klasörüne (`%TEMP%\nose-validation`) yazılır; repoya dosya yazılmaz.
- **Tam matris (33 kafa):** FLAME dosyasıyla `out/fixtures` üretildiyse otomatik kullanılır (bkz. `tools/nose_rig/README.md`). Rapor `out/validation/report.md`.
- Ortam değişkenleri: `NOSE_FIXTURE_DIR`, `NOSE_RIG_PATH`, `NOSE_REPORT_DIR`, `NOSE_OUT_DIR`. İnce ayar taraması: `$env:TUNE=1; npx vitest run test/tune.test.ts`.

Testteki iki bilinçli istisna (gerekçeleri `test/validation.test.ts` ve rapordadır):
1. Bilinen sınırın içinde (`isNearKnownLimit = true`) birkaç üçgenin normali 90°'yi aşabilir; kendi içine geçme yine 0 olmak zorundadır.
2. Başlangıçta açısı < 1° olan dejenere üçgenler ters dönme sayımından ayrı tutulur (kafa başına en fazla 1).

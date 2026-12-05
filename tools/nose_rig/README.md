# Burun rig'i çevrimdışı araçları

Sahibi: Alperen. Bu araçlar `nose_rig_v1.json` dosyasını **bir kez**, FLAME 2023 Open şablonu üzerinde üretir. Üretim akışında (FastAPI / tarayıcı) çalışmazlar. Yöntem: `docs/nose/tasarim_notu.md`.

## Gereksinimler

- Python 3.13+ (3.14.10 ile test edildi), `pip install -r requirements.txt`
- `flame2023_Open.pkl` (SHA-256 `e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623`) ve `FLAME_masks.pkl`. Bu dosyalar repoya girmez; FLAME sitesinden lisansıyla indirilir.
- chumpy ve scipy **gerekmez**: `flame_io.py` bunları güvenli bir Unpickler ile numpy'ye çevirir (yalnızca numpy dizi sınıflarına ve kayıt sınıflarına izin verilir, başka kod çalıştırılmaz).

## Sıra (repo kökünden)

```powershell
python tools\nose_rig\flame_io.py models\flame\FLAME2023Open\flame2023_Open.pkl models\flame\FLAME_masks\FLAME_masks.pkl out\flame2023_open.npz
python tools\nose_rig\build_rig.py out\flame2023_open.npz out\rig
Copy-Item out\rig\nose_rig_v1.json nose-editor\src\nose\nose_rig_v1.json
python tools\nose_rig\make_fixtures.py out\flame2023_open.npz out\rig\mirror_map.json out\fixtures 30
python tools\nose_rig\make_fixtures.py out\flame2023_open.npz out\rig\mirror_map.json nose-editor\test\fixtures\flame2023_open_template minimal
cd nose-editor; npm install; npx vitest run; cd ..
python tools\nose_rig\render_checks.py out\validation
```

| Betik | Ne yapar | Çıktı |
|---|---|---|
| `flame_io.py` | pkl → npz, SHA-256 | `out/flame2023_open.npz` |
| `inspect_template.py` | eksen, kenar uzunluğu, ayna hatası | ekrana |
| `build_rig.py` | anchor'lar, ağırlıklar, makullük ve simetri kontrolleri | `out/rig/nose_rig_v1.json`, `mirror_map.json`, `rig_preview_*.png` |
| `make_fixtures.py` | TS testleri için 33 kafa (`30`) ya da repoya giren küçük fixture (`minimal`: şablon + simetrize şablon); UV dikişi benzetimi | `out/fixtures/*`, `nose-editor/test/fixtures/flame2023_open_template/*` |
| `render_checks.py` | uç değer görsel kontrolü | `out/validation/render_*.png` |
| `sweep.ps1`, `tune_summary.py` | rig parametre taraması | `out/rig_sweep/*` |

`build_rig.py` şu durumlarda **hata verir ve dosya yazmaz**: anchor makullük kontrolü (orta çizgi, ayna çiftleri, y sırası, yarı genişlik ve burun uzunluğu aralıkları), çapraz-sıfır ihlali, bölge köşesinde karşılıklı olmayan ayna eşlemesi, sol/sağ ağırlık eşitsizliği.

İnce ayar için dördüncü argüman JSON'dur, örnek: `'{"dorsal_hump": {"lat_r1": 16}}'`.

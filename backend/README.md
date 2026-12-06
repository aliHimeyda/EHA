# VGGT-Ω görüntü hazırlığı ve V20 / FLAME API

Güncel API `v20-underside-observed-7` yüzey hattını kullanır. `base` fotoğrafı
aynı VGGT çıkarımına `below` olarak katılır. Görünen yoğun yüzey kişiye aittir;
kanonik FLAME düzenleme vekili görünmezdir. Aşağıdaki eski sürüm/CLI açıklamaları
API'nin v3 çalıştığı anlamına gelmez. Kalite sınırları ve eğitim durumu:
[V20 gözlenen anatomi raporu](../docs/reconstruction/v20_observed_anatomy.md).

Sözleşme v1 (`docs_for_agents/3D_Burun_Takim_Entegrasyon_Sozlesmesi_v1.md`):
`VggtOmegaService.reconstruct(capture: CaptureSet) -> VggtBundle`.

## Dizin

| Yol | İçerik |
|---|---|
| `backend/contracts.py` | Sözleşmedeki ortak Python tipleri (`CaptureSet`, `ViewObservation`, `VggtBundle`, `PipelineError`) |
| `backend/api/` | FastAPI sunucusu (Ali): `POST /reconstructions` → `VggtOmegaService` → `HeadBuilder` → GLB. Ayrıntı: `backend/api/README.md` |
| `backend/head_builder/` | FLAME kafa uydurma, doku ve GLB (Hüsna) |
| `backend/reconstruction/` | Servis: görüntü doğrulama, yüz analizi, kırpma, VGGT-Ω, hizalama, füzyon |
| `backend/tests/` | Birim testleri + GPU duman testi |
| `tools/reconstruction/` | Model indirme, 360° görüntüleyici, tutarlılık deneyi, bundle dökümü |
| `docs/reconstruction/` | Araştırma bulguları ve açık konular |

## Kurulum (Windows host, repo kökünde, Python 3.12)

1. Sanal ortam ve paketler:
   ```powershell
   uv venv --python 3.12 .venv
   uv pip install --python .venv torch torchvision --index-url https://download.pytorch.org/whl/cu128
   uv pip install --python .venv -r backend/requirements-reconstruction.txt
   ```
2. VGGT-Ω kaynak kodu (repoya eklenmez):
   ```powershell
   git clone https://github.com/facebookresearch/vggt-omega third_party/vggt-omega
   git -C third_party/vggt-omega checkout 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6
   ```
3. Model ağırlığı `weights/vggt_omega_1b_512.pt` konumuna konur ya da yolu `VGGT_OMEGA_CHECKPOINT` ortam değişkeniyle verilir.
   Doğrulanmış SHA-256: `6742f744ff83aee8918d27a5f9008181167034c4311693875bba5a59165233f2`. Dosya `torch.load(weights_only=True)` ile yüklenir.
4. MediaPipe modelleri (`models/` altına, SHA-256 kontrollü):
   ```powershell
   .venv\Scripts\python.exe tools\reconstruction\download_mediapipe_models.py
   ```

`weights/`, `models/`, `third_party/`, `out/`, `samples/` git'e girmez (kök `.gitignore`).

## Uçtan uca (frontend → API → VGGT-Ω → FLAME → GLB)

Kurulumdaki adımlara ek olarak FLAME dosyaları `models/flame/` altına konur (liste:
`backend/api/README.md`, "Gerçek hattın beklediği dosyalar"). Sonra repo kökünden:

```powershell
uv pip install --python .venv -r backend/requirements.txt
.venv\Scripts\python.exe -m backend.api           # http://127.0.0.1:8000 · GET /health → pipeline_kind
cd frontend; npm run dev                           # http://localhost:5173
```

`EHA_PIPELINE=auto` (varsayılan) eksik dosya varsa sunucuyu örnek modelle açar ve eksikleri
günlüğe yazar; `EHA_PIPELINE=team` eksik varsa sunucuyu açmaz.

## Çalıştırma

```powershell
.venv\Scripts\python.exe -m pytest -q -m "not gpu"
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe tools\reconstruction\make_head_viewer.py --dir <foto_klasoru> --out out\deneme
```

Fotoğraf klasöründe dosya adları alan adıdır: `front`, `right_45`, `left_45` zorunlu; `right_90`, `left_90` isteğe bağlı (`.jpg/.jpeg/.png`).
Görüntüleyici `out\deneme\head_360.html` yazar ("Noktalar / Yüzey / Gölgeli yüzey"); `--version v2` ham görünüm noktalarını gösterir.

## Sürümler

| Sürüm | Değişiklik |
|---|---|
| v1 | MediaPipe yüz analizi + baş segmentasyonu, arka plan beyazlatma, baş kırpma, VGGT-Ω, derinlikten `world_points` |
| v2 | Sim(3) görünüm hizalama (profil komşu 45° görünüme, korumalı), profilde segmentasyon yüz maskesi, gözlük piksellerinin yüz maskesinden çıkarılması |
| v3 | `fusion.py`: kenar temizleme, güvene göre katman seçimi, renk eşitleme, Poisson yüzey (Open3D); görüntüleyicide yüzey modu |

`VggtBundle` alanları v1 sözleşmesiyle aynıdır. v2'den itibaren ön dışındaki görünümlerin `world_points` / `world_to_camera` değerleri hizalanmış gelir,
`face_mask` profillerde daha geniş ve gözlük pikselleri hariçtir. v3 füzyonu yalnız görselleştirme/iç kullanım içindir; bundle'ı değiştirmez.

Ölçümler ve bilinen sınırlar: `docs/reconstruction/acik_konular_ve_bulgular.md`.

## Yerel sürüm karşılaştırma arayüzü

Repo kökünde, yukarıdaki kurulumla birlikte çalıştır:

```powershell
.venv\Scripts\python.exe tools\reconstruction\arayuz\web_app.py
```

Tarayıcıda http://127.0.0.1:8770/ açılır. Ön ve iki 45° fotoğraf zorunlu. İki 90° ve alttan fotoğraf isteğe bağlı. Fotoğraf ve sonuçlar yerelde, `out/arayuz/` altında kalır.

v10 her iki yan profille burun derinliğini ayrı değerlendirir, alttan görüntüden burun deliği ayrıntısını uygular ve noktaları sonuç yüzeyinden örnekler.

v11, v3 burun ucunu korur ve kemeri yalnız iki profil uyuştuğunda düzeltir. Alttan fotoğraftaki delikleri tek bir yerel doku olarak aktarır.

v12, yan profilde örtülen kulak noktalarını ayıklar ve saç, arka ve alt açıklıklar için komşu yüzeye bağlı yaklaşık bir ağ oluşturur. Görülmeyen arka yüzey ve boyun, ölçülmüş anatomi değildir.

v13–v17.3 ara sürümlerdir (burun sırtı, kanatlar, burun altı denemeleri). v20 en güncel olanıdır. Burun kökü, sırtı ve ucu iki 90° profile oturtulur. Ucun önden alta dönen kavisi iki profil aynı yönü gösterdiğinde, sınırlı ve yumuşatılmış biçimde düzeltilir. Burun altı katlanmasız düz bir zar olarak gerilir. Burun-dudak arasındaki çentik yumuşatılır. Delikler alttan fotoğraftaki biçimiyle oyulur; fotoğrafta koyu kalan delik alanı da oyulur. Önden görülen yüzeye dokunulmaz.

## V20 detail-preserving FLAME experiment

`tools/reconstruction/arayuz/run_job.py v20 <photos> <new-output>` now also
saves the exact selected surface, its inference bundle and model images.
`tools/reconstruction/integrate_v20_flame.py --v20 <output> --output <new-folder>`
exports a detail composite plus a separate canonical editable FLAME GLB.
The V20 surface is transformed into FLAME coordinates without changing its
vertices, faces or colors. FLAME supplies recessed estimated support for the
neck and posterior head. No FLAME support is placed in the nasal cavity region.

The detail composite has V20 topology and is NOT a canonical FLAME nose-editor
mesh. Use `FLAME_canonical_editable.glb` for the existing editor. Neither export
establishes anatomical ground truth. Posterior shape is inferred when no rear
photographs are supplied. These standalone exports are display-only. The current
API uses the shared V20 pipeline and embeds a real canonical editing proxy plus
bound detailed surfaces; see `api/README.md`.

Open the GLBs in a local WebGL viewer instead of the editor's binary preview:

```powershell
python tools/reconstruction/view_v20_compare.py --comparison <integration-output> --port 8877
```

Visit `http://127.0.0.1:8877/`. Three.js is served from the installed frontend
dependencies; no CDN or model upload is used. The comparison folder must contain
the preserved V20 GLB, composite GLB and optional-color experiment generated by:
`python tools/reconstruction/refresh_v20_photo_colors.py --v20 <v20-output> --comparison <integration-output>`.
The color candidate preserves all geometry and the original nasal-region colors;
it is an appearance experiment, not a verified accuracy improvement. The default
download is the unchanged-color composite. Hair detail and inferred neck appearance
remain limitations. Passing integration tests does not establish photographic fidelity.

### Photo materials and guarded surface cleanup

`project_photo_materials.py --v20 <run> --comparison <integration> --output <new-folder>`
uses original-resolution photo materials, checks mesh visibility, and retains source
colors on unobserved triangles. It avoids fragmented UV chart filtering and front
view ghosting from mixing differently aligned photos. It does not synthesize hair.

`polish_v20_geometry.py --v20 <run> --output <new-folder>` proposes subject-relative
interior noise cleanup. Open/nonmanifold rims, outline samples and regions outside
the nose/jaw stay fixed. Triangle flips/collapse, displacement over half a model
pixel, or worsening either fixed-camera profile mean/p95 reject the candidate.
Pass its `surface_world.npz` to the material tool with `--surface` after inspecting
`geometry_cleanup_report.json`. This checks input-photo consistency, not true 3D
accuracy. The source surface is always retained separately.

V20 underside painting/carving now checks registration RMS and tip reprojection
error before modifying geometry or colors. A failing alignment keeps the pre-carve
nose and reports why carving was skipped. Successful carving has `symmetry=0`
and protects front and both oblique views. These thresholds are engineering
guards, not clinically validated accuracy tolerances.

For fast iteration, the runner accepts `--reuse <previous-run>` after its three
positional arguments. It checks the original input photos against the cached
bundle before reusing inference; only use trusted local pickle files. Surface
fusion/completion is still rerun, so this is not an identical-mesh replay.

The viewer accepts `--textured <new-glb>` and optional `--alternative <candidate>`;
the download button follows the selected model. These are local experimental
tools. The API now uses the shared V20 surface function; its detailed GLB includes
FLAME triangle-delta bindings consumed by the updated frontend. Neither path is a
universally validated reconstruction system. Visible head/neck gaps, hair defects and photographic
calibration error remain possible with incomplete photographs.

## FLAME + V12 kontrollü entegrasyonu

V12 postprocess kaynakları `06e92b8` commit'inden alınmıştır. FLAME sözleşmesi,
5023 köşe / 9976 üçgen ve UV eşlemesi korunur. `HeadBuilderConfig` içindeki
`v12_nose_enabled=True` ve `HeadBuilder(..., segment_categories=callback)` ile
iki profilden burun köprüsü düzeltmesi açılır. Callback, orijinal fotoğraf
boyutunda MediaPipe kategori haritası döndürmelidir. Varsayılan akış değişmez.

Her görünüm kendi Sim(3) dönüşümüyle FLAME koordinatlarına aktarılır; kamera
izdüşümü korunur. Eksik profil için burun dışından sınırlı ICP hizalaması
denenir ve mevcut yoğun yüzey/derinlik doğrulaması uygulanır. İki profil
doğrulanamazsa geometri aynen korunur. Burun ucu ve altı sabittir. Düzeltme,
aynı sabit kameralarda iki profilin ortalama ve p95 hatasını kötüleştiremez;
landmark, yerel ve genel ağ kontrollerini de geçmelidir. Bunlar mühendislik
korumalarıdır; klinik doğruluk eşikleri değildir.

Başlangıç commit'i `5219b0b` ve seçilmiş `160_regional_safe.glb` korunarak
aynı bundle ile A/B çalıştırma (repo kökünde; yolları kendi ortamına uyarla):

```powershell
& ..\.venv_integration\Scripts\python.exe tools\reconstruction\compare_flame_v12.py `
  --bundle ..\results\integration\118_person01_5_views\vggt_bundle.pkl `
  --approved ..\results\integration\160_approved_head\160_regional_safe.glb `
  --output ..\results\comparison_v3_vs_v12\yeni_deney --dense
```

Çıktı klasörü önceden varsa komut durur. Yerel, güvenilir proje pickle'ları
kullanılmalıdır. Rapor; kod, FLAME, UV, segmenter ve bundle SHA-256 değerlerini,
ayarları, süreleri, nihai geometri landmark hatalarını ve ağ metriklerini içerir.
VGGT inference tekrar çalıştırılmaz; eski bundle'ın model ağırlığı kökeni ayrıca
kaydedilmediğinden bilinmiyor. Yeniden üretilen FLAME baseline, 160 numaralı
elle seçilmiş deney adayının birebir yeniden üretimi olarak sunulmaz.

`baseline/head.glb`, `v12/head.glb` ve `comparison.png` FLAME karşılaştırmasıdır.
`--dense`, ayrıca V3/V12 yoğun yüzey GLB ve döndürülebilir HTML çıktıları üretir;
HTML görüntüleyici Three.js'i CDN'den yükler. Bu yüzeyler ayrı tanı çıktılarıdır,
FLAME rig'inin yerine geçmez. V12'nin görünmeyen arka kafa tamamlaması tahmindir;
topoloji temizliği kalan açık sınırları raporlar, otomatik olarak deliksiz veya
anatomik olarak doğru kabul etmez. Saç/sakal teli üretimi ve burun deliğinin
alttan doğrulanması bu beş fotoğraftan sağlanmaz. Fiziksel referans yokken mm
değerleri şablon ölçeğindedir; gerçek kişi ölçüsü değildir.

Yoğun yüzey A/B çalıştırıcısı Poisson'u tek iş parçacığında çalıştırır ve
kategori/renk hazırlığını iki aday için ortak kullanır. Yoğun burun düzeltmesi
de iki profilin ortalama ve p95 hatası kötüleşirse geri alınır. GLB'lerin
`watertight`, normal yönü ve manifold kontrolleri ayrı ayrı raporlanır.

Uyumlu ortamda bağımlılıklar `requirements-head-builder.txt` ile tarif edilir.
Mevcut `.venv_integration` NumPy 1.26.4 / Open3D 0.19.0 içerir; ana `.venv`
NumPy 2 kullanıyor ve aynı requirements ile uyumlu değildir.

```powershell
& ..\.venv_integration\Scripts\python.exe -m pytest backend/tests tests/head_builder/test_landmark_integration.py -m "not gpu" -q
```

Eski `tests/head_builder/test_*.py` dosyalarının çoğu import sırasında çalışan
betiklerdir; pytest vaka sayısı o kontrollerin sayısını temsil etmez. Yeni V12
ve VGGT regresyonları `backend/tests` altında bağımsız pytest vakalarıdır.

## Kisi bazinda GLB ve fotograf dokusu

`tools/reconstruction/build_capture_glb.py --photos <klasor> --output <yeni_klasor>`
ayri bir kisi icin VGGT bundle, FLAME GLB ve yakalanmis yuzey GLB'si uretir.
Girdi adlari `front.png`, `right_45.png`, `left_45.png`, `right_90.png`,
`left_90.png` ve istege bagli `below.png` seklindedir. Burun alti goruntusu
VGGT'nin bes-gorunus sozlesmesini degistirmeden, dogrulanan yerel doku
aktariminda kullanilir. `--reuse <vggt_bundle.pkl>` ve yanindaki
`model_images.npy`, ayni inference sonucunu yeniden kullanir.

`bake_capture_texture.py --capture <cikti> --photos <fotograflar> --output <yeni_klasor>`
yakalanmis yuzeye UV atlas acar ve ozgun fotograflari mesh gorunurlugu ile
projeler. Geometriyi degistirmez. `observed_texels.png`, fotografla desteklenen
doku alanlarini gosterir; diger alanlar eski yuzey rengini korur. Atlas kaydi
`--atlas <atlas.npz>` ile ayni kaynak yuzey hash'i dogrulanarak kullanilabilir.

`assemble_head_hair.py --head <FLAME.glb> --hair <ayni_kisinin_saci.glb> --output <yeni_klasor>`
onceden kaydedilmis, ayni koordinat sistemindeki bas ve saci birlestirir.
Otomatik kisi veya sac hizalamasi yapmaz. Kanonik ciktida basin buffer'lari,
dokusu ve burun-editoru metadatasi korunur. Ayri gorunum surumu mevcut goz
kurelerine farkli malzeme atar; bu surum burun-editoru sozlesmesi yerine
yalnizca goruntuleme icindir. Sac rengi COLOR_0 olarak korunur.

Bu ciktilar goruntu rekonstruksiyonudur; tek tek sac/sakal tellerinin veya
gorunmeyen kafa arkasinin kisiye ozgu olculdugu iddia edilmez.

### Ana cikti: FLAME tam kafa, yogun yuzey ise tani ciktisi

`build_capture_glb.py` raporundaki `primary_glb`, kafa/goz/boyun iceren FLAME
dosyasidir. `Captured.glb` yalnizca yakalanmis yogun yuzeydir; tam kafa diye
sunulmamalidir. FLAME basarili olamazsa rapor `diagnostic_only` durumundadir.

```powershell
& ..\.venv_integration\Scripts\python.exe tools\reconstruction\build_full_head.py `
  --capture ..\results\realistic_heads\person02_run03 `
  --texture ..\results\realistic_heads\person02_textured02 `
  --output ..\results\realistic_heads\yeni_tam_kafa
```

Bu asama FLAME yuzunu ve rig bilgisini korur, ayni kisinin sac yuzeyini kendi
frontal Sim(3) donusumuyle hizalar, boyun derisi dokusunu ayri degerlendirir.
UV haritasi dikişleri geometri baglantisi sanilarak sac silinmez. Gorunmeyen
arka bas/ense dokusu fotograf gibi sunulmaz; notr ten rengi kullanilir.
Skalpa uyan sac alti destek ve bust tabani kapamasi tahmin olarak adlandirilir.
Gercek kulak ve goz geometrisi FLAME Head dugumunde kalir. Sac disinda ikinci
bir yogun yuz kati eklenmez.

`--photo-nose`, 13 burun referans noktasiyla sinirli bir aday hesaplar. Sol
45 derece goruntu optimizasyondan ayrilir; tum uc goruntu, mesh kalitesi,
mevcut anchor'lar ve iki bagimsiz profil kontrolu gecilmeden uygulanmaz.
Raporlanan piksel hatalari giris goruntusu uyumudur, anatomik dogruluk degildir.
`render_glb_preview.py <GLB> --output <klasor>` on/profil/arka denetim resimleri
uretir. Kafa arkasi fotografi olmadan, arka kafa FLAME onculu olarak kalir.

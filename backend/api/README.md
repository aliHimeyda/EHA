# 3B Burun Simülasyonu · API (FastAPI)

Sahibi: Ali. Sözleşme: `docs_for_agents/3D_Burun_Takim_Entegrasyon_Sozlesmesi_v1.md` §2–§3.

Tarayıcı fotoğrafları `POST /reconstructions` ile gönderir. Sunucu yeni bir `reconstruction_id`
üretir, dosyaları denetler, `CaptureSet` kurar ve aynı işlem içinde sırayla
`VggtOmegaService.reconstruct(capture)` (Emirhan, `backend/reconstruction`) →
`HeadBuilder.build_glb(bundle)` (Hüsna, `backend/head_builder`) çağırır. Yanıt ham GLB'dir;
frontend onu açar ve burun editörünü (Alperen, `nose-editor`) kurar.

Güncel gerçek hat varsayılan olarak `EHA_PIPELINE=team`, `EHA_SURFACE_VERSION=v20`
kullanır. API ve deney arayüzü `backend/reconstruction/v20.py` içindeki aynı V20
yüzey üretimini çağırır. `base` fotoğrafı V20 burun altı hizalama/oyma kontrolüne
aktarılır; ana VGGT inference'a altıncı görünüm olarak zorlanmaz.

GLB içinde gerçek, düzenlenebilir `Head` FLAME geometrisi ve ayrıntılı V20 yüzeyleri
birlikte bulunur. FLAME düzenleme farkları üçgen/barycentrik bağlarla V20 yüzeyine
aktarılır; başlangıçtaki kişisel V20 şekli şablonla değiştirilmez. FLAME desteğinin
fotoğrafla kaplanan kısımları da tahmini geometri olarak işaretlenir. Burun altı
hizalaması güven kontrollerini geçmezse delikler yeniden oyulmaz. Bu kontrol
fotoğrafla birebir anatomik doğruluk garantisi değildir.

Kontrol: `GET /health` içinde `surface_version: "v20"`, başarılı POST yanıtında
`X-Surface-Version: v20` görülmelidir. `legacy` eski FLAME ağırlıklı akıştır;
`sample` gerçek kişinin modeli değildir. Kurulum eksikse varsayılan `team` açıkça
hata verir; örnek modele geçmek için `EHA_PIPELINE=sample` özellikle seçilmelidir.
Yeni kodu aldıktan sonra hem Python API sürecini hem Vite'ı yeniden başlatın.

`v20-photo-guarded-5` sürümünde görünmeyen FLAME düzenleme referansı, önden
kontrol edilen landmark hizalamasıyla yüzey üretiminden önce kurulur. Tam FLAME
şekil optimizasyonu ve görünmeyen 2048 atlası bu yolda çalıştırılmaz. Görünen V20
geometrisi aynı kalır; referansın şablon biçimi gerçek kişiye ait şekil olarak sunulmaz.
Geçersiz ön hizalama ağır işlem başlamadan 422 verir; geçersiz fotoğraflar ve yetersiz
VGGT geometrisi yine reddedilir. Hata günlüğü artık ret mesajını da içerir.

Profil kamera hizalaması tekrar hesaplanmaz; aynı optimizasyon adayları önbelleğe
alınır. Doku aktarımı profil düzeltmesini yalnız burunda kullanır, yanak/saçtaki
özgün fotoğraf hizasını korur. Kısmen görünen üçgenler yalnız merkezleri kapalı
diye dokusuz bırakılmaz. FLAME boyun desteği düzenlileştirilir ve alt sınırı düz
kesilir; kafa arkası ve boyun hâlâ tahmini geometridir.

Güncelleme sonrası `pip install -r backend/requirements.txt` çalıştırın.
`threadpoolctl`, CPU izdüşümlerindeki BLAS iş parçacıklarını sınırlar; CUDA çıkarımını
kısıtlamaz. `/health` içinde `surface_revision: "v20-photo-guarded-5"` görülmeli.
Sunucu günlüğü ön işleme, çıkarım, hizalama, yüzey birleştirme, tamamlama, burun
ve dışa aktarma sürelerini ayırır. `check_running_api.py` mevcut sunucuyu test eder;
ek bir GPU modeli açmaz.

Yerel doğrulamada iki farklı kişinin fotoğraflarıyla HTTP 200 alındı. Son altı
fotoğraflı gerçek web isteği (önbellek kullanılmadan) yaklaşık 62 saniye sürdü;
bu süre diğer donanım ve fotoğraflar için garanti değildir. Web formundan editöre
geçiş, burun kaydırıcısı, sıfırlama ve GLB indirme kontrol edildi. V20'nin kendi
tamamlama yüzeyi de tahmin içerir; özellikle saç tepesi, kafa arkası ve burun altı
ayrıntıları bu kontrollerle ölçülmüş anatomiye dönüşmez.

## Çalıştırma (repo kökünden)

```powershell
# Örnek modelle akış denemesi (GPU gerekmez; gerçek kişiyi üretmez)
python -m venv .venv
.venv\Scripts\python -m pip install -r backend\requirements-api.txt
$env:EHA_PIPELINE='sample'
.venv\Scripts\python -m backend.api        # http://127.0.0.1:8000  ·  belgeler: /docs

# Gerçek hat: backend/README.md kurulumu (Python 3.12, CUDA'lı torch, modeller) ve
.venv\Scripts\python -m pip install -r backend\requirements.txt
$env:EHA_PIPELINE='team'
$env:EHA_SURFACE_VERSION='v20'
.venv\Scripts\python -m backend.api
```

Ayarlar `backend/.env` dosyasından okunur (`backend/.env.example`). Frontend geliştirme sunucusu
`/api` isteklerini bu adrese aktarır (`frontend/vite.config.ts`, `API_PROXY_TARGET`).

Testler: `.venv\Scripts\python -m pytest backend/tests/api` (model gerekmez).

## Üretim hattı (`EHA_PIPELINE`)

| Kip | Ne olur |
|---|---|
| `auto` (isteğe bağlı) | Aşağıdaki dosyaların, paketlerin ve GPU'nun hepsi varsa `team`; yoksa eksikleri günlüğe yazar ve `sample` açar |
| `team` | Gerçek hat. Eksik varsa sunucu açılmaz ve eksikleri listeler |
| `sample` | Örnek kişinin GLB'si. Fotoğraflar yine açılıp denetlenir |
| `custom` | `EHA_VGGT_SERVICE`, `EHA_HEAD_BUILDER` fabrikaları (`paket.modul:fabrika`, argümansız) |

Hangi hattın açıldığı `GET /health` yanıtında (`pipeline_kind`, `missing`) ve her başarılı
yanıtın `X-Pipeline` başlığında bildirilir. Frontend `sample` yanıtında editörde "Örnek model
gösteriliyor" uyarısı gösterir; böylece örnek yüz kişinin kendi modeli sanılmaz.

Gerçek hattın beklediği dosyalar (repo köküne göre; ortam değişkeniyle değiştirilebilir):

| Dosya | Varsayılan yer | Değişken | Kaynak · lisans |
|---|---|---|---|
| VGGT-Ω-1B-512 ağırlığı | `weights/vggt_omega_1b_512.pt` | `VGGT_OMEGA_CHECKPOINT` | facebookresearch/vggt-omega, SHA-256 `6742f744…3f2` (backend/README.md) |
| VGGT-Ω kaynak kodu | `third_party/vggt-omega` | `EHA_VGGT_SOURCE_DIR` | commit `48b23c8c` |
| MediaPipe Face Landmarker | `models/face_landmarker.task` | `EHA_FACE_LANDMARKER` | Apache-2.0 (`tools/reconstruction/download_mediapipe_models.py`) |
| MediaPipe selfie multiclass | `models/selfie_multiclass_256x256.tflite` | `EHA_HEAD_SEGMENTER` | Apache-2.0 (aynı betik) |
| FLAME 2023 Open | `models/flame/FLAME2023Open/flame2023_Open.pkl` | `EHA_FLAME_MODEL` | flame.is.tue.mpg.de, CC-BY-4.0, SHA-256 `e75a0990…7623` |
| FLAME–MediaPipe nokta eşlemesi | `models/flame/mediapipe_landmark_embedding/mediapipe_landmark_embedding.npz` | `EHA_FLAME_EMBEDDING` | FLAME sitesi |
| FLAME UV atlası | `models/flame/flame_uv_atlas.npz` | `EHA_FLAME_UV_ATLAS` | HeadBuilder'ın ürettiği bir GLB'den kayıpsız çıkarılır: `python tools/head_builder/uv_atlas_from_glb.py backend/api/samples/95_real_person.glb models/flame/flame_uv_atlas.npz` |

Bağlantı `pipeline/team.py` dosyasındadır:

- V20, VGGT'nin özgün landmark sözleşmesiyle yüzeyi üretir; FLAME için ayrı bir
  landmark uyarlaması yapılır. Eski `legacy` akışı `flame_compatible_landmarks=True` kullanır.
- `base` (alt açı) ana VGGT fotoğraf listesine girmez; V20 burun altı işlemine aktarılır.
- Modüller `backend.contracts.PipelineError` fırlatır; API aynı sınıfı yakalar, kod ve alan
  (`field`) istemciye aynen gider. HeadBuilder'ın İngilizce iç mesajları günlüğe yazılır, kullanıcıya
  Türkçe açıklama gösterilir.
- İki modül sunucu açılışında bir kez kurulur; GPU tek olduğundan aynı anda tek üretim çalışır.

## Uç noktalar

| Yöntem ve yol | Yanıt |
|---|---|
| `POST /reconstructions` | `200 model/gltf-binary`. `X-Reconstruction-Id` GLB kimliğiyle aynı; `X-Pipeline`: `team`, `sample` ya da `custom`; `X-Surface-Version`: `v20` veya seçilen akış. Hatalarda `ApiErrorEnvelope` |
| `GET /health` | `{"status":"ok","pipeline":"…","pipeline_kind":"team","missing":[], …}` |

Form alanları: `front`, `right_45`, `left_45` zorunlu; `right_90`, `left_90` ve `base` (alt açı, çene altından; sözleşme v1'e ek) isteğe bağlı; `video`
yalnızca `EHA_ENABLE_VIDEO=true` iken. Fotoğraf biçimi dosya içeriğinden anlaşılır (JPEG/PNG).

| HTTP | `code` | Nerede saptanır |
|---:|---|---|
| 422 | `MISSING_INPUT` | `capture.py` (eksik zorunlu alan) |
| 422 | `INVALID_IMAGE` | `capture.py` (boş dosya), VGGT servisi (açılamayan görüntü) |
| 415 | `UNSUPPORTED_INPUT` | `capture.py` (JPEG/PNG değil, çok büyük, video kapalı) |
| 422 | `FACE_NOT_FOUND`, `WRONG_VIEW`, `IMAGE_BLURRED`, `INSUFFICIENT_GEOMETRY` | Emirhan / Hüsna (`PipelineError`) |
| 503 | `GPU_UNAVAILABLE` | Modüller ya da yakalanan CUDA bellek hatası |
| 500 | `BUILD_FAILED` | Beklenmeyen hata ya da sözleşmeye uymayan GLB (`glb.py`) |

## Klasörler

- `contracts.py`: ortak tipler `backend/contracts.py`'den gelir; burada yalnızca HTTP ekleri (`base`, `video` alanları)
- `capture.py`: HTTP girdi denetimi → `CaptureSet`
- `pipeline/__init__.py`: hat seçimi ve GPU kilidi · `pipeline/team.py`: gerçek hat · `pipeline/sample.py`: örnek hat
- `glb.py`: GLB okuma/yazma ve yanıt öncesi §4 denetimi
- `errors.py`: hata sözlüğü → HTTP durumu ve JSON zarfı
- `samples/95_real_person.glb`: örnek kişinin dokulu GLB'si

## Veri

Yüklenen fotoğraflar ve üretilen modeller kalıcı olarak saklanmaz. Büyük yüklemeleri FastAPI istek
süresince geçici dosyada tutar; istek bitince silinir.

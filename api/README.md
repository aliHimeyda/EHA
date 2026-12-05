# 3B Burun Simülasyonu · API (FastAPI)

Sahibi: Ali. Sözleşme: `docs_for_agents/3D_Burun_Takim_Entegrasyon_Sozlesmesi_v1.md` §2–§3.

Tarayıcı üç fotoğrafı `POST /reconstructions` ile gönderir. Sunucu yeni bir `reconstruction_id`
üretir, dosyaları denetler, `CaptureSet` kurar ve aynı işlem içinde sırayla
`vggt_service.reconstruct(capture)` → `head_builder.build_glb(bundle)` çağırır. Yanıt ham GLB'dir.

## Çalıştırma

```powershell
cd api
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
copy .env.example .env        # isteğe bağlı
.venv\Scripts\python -m app   # http://127.0.0.1:8000  ·  belgeler: /docs
```

Frontend geliştirme sunucusu `/api` isteklerini bu adrese aktarır (`frontend/vite.config.ts`,
`API_PROXY_TARGET`). Telefon aynı ağdan Vite'a bağlandığında API'yi de bu vekil üzerinden kullanır.

Testler: `.venv\Scripts\python -m pytest`

## Uç noktalar

| Yöntem ve yol | Yanıt |
|---|---|
| `POST /reconstructions` | `200 model/gltf-binary`, `X-Reconstruction-Id` başlığı GLB içindeki `nose_editor.reconstruction_id` ile aynı. Hatalarda `ApiErrorEnvelope` |
| `GET /health` | `{"status":"ok","pipeline":"sample (…)", …}` |

Form alanları: `front`, `right_45`, `left_45` zorunlu; `right_90`, `left_90` ve `base` (alt açı, çene altından; sözleşme v1'e ek) isteğe bağlı; `video`
yalnızca `EHA_ENABLE_VIDEO=true` iken. Fotoğraf biçimi dosya içeriğinden anlaşılır (JPEG/PNG).

| HTTP | `code` | Nerede saptanır |
|---:|---|---|
| 422 | `MISSING_INPUT` | `app/capture.py` (eksik zorunlu alan) |
| 422 | `INVALID_IMAGE` | `app/capture.py` (boş dosya), VGGT servisi (açılamayan görüntü) |
| 415 | `UNSUPPORTED_INPUT` | `app/capture.py` (JPEG/PNG değil, çok büyük, video kapalı) |
| 422 | `FACE_NOT_FOUND`, `WRONG_VIEW`, `IMAGE_BLURRED`, `INSUFFICIENT_GEOMETRY` | Emirhan / Hüsna (`PipelineError`) |
| 503 | `GPU_UNAVAILABLE` | Modüller ya da yakalanan CUDA bellek hatası |
| 500 | `BUILD_FAILED` | Beklenmeyen hata ya da sözleşmeye uymayan GLB (`app/glb.py`) |

## Klasörler

- `app/contracts.py`: sözleşme §3 Python tipleri (`CaptureSet`, `VggtBundle`, `PipelineError`, …). Emirhan ve Hüsna buradan alır.
- `app/capture.py`: HTTP girdi denetimi → `CaptureSet`
- `app/pipeline/`: üretim hattı, açılışta kurulur; GPU için aynı anda tek üretim
- `app/pipeline/sample.py`: geliştirme hattı (aşağıda)
- `app/glb.py`: GLB okuma/yazma ve yanıt öncesi §4 denetimi
- `app/errors.py`: hata sözlüğü → HTTP durumu ve JSON zarfı
- `samples/95_real_person.glb`: örnek kişinin dokulu GLB'si

## Emirhan ve Hüsna'nın modüllerini bağlamak

Her biri sözleşmedeki `Protocol`'ü sağlayan bir nesne döndüren **argümansız** bir fabrika yazar
(ağırlıklar burada, bir kez yüklenir):

```python
# ör. vggt_service/service.py
from app.contracts import CaptureSet, VggtBundle, PipelineError

class VggtServiceImpl:
    def __init__(self) -> None: ...            # modeli GPU'ya yükle
    def reconstruct(self, capture: CaptureSet) -> VggtBundle: ...

def create() -> VggtServiceImpl:
    return VggtServiceImpl()
```

```ini
EHA_PIPELINE=custom
EHA_VGGT_SERVICE=vggt_service.service:create
EHA_HEAD_BUILDER=head_builder.builder:create
```

Paketler `api/` içinden içe aktarılabilir olmalıdır (ör. `api/` altına klasör ya da `pip install -e`).
Kullanıcıya gösterilecek hatalar `PipelineError(code, message, field)` ile fırlatılır.

## Geliştirme hattı (`EHA_PIPELINE=sample`, varsayılan)

Gerçek modüller gelene kadar uçtan uca akışı çalıştırır. Fotoğraflar yine denetlenir ve açılır
(bozuk dosya → `INVALID_IMAGE`), ancak geometri üretilmez: yanıt her zaman `samples/` altındaki
örnek kişinin modelidir. GLB içindeki `reconstruction_id` her istekte yeni kimlikle değiştirilir.
`EHA_SAMPLE_DELAY_SECONDS` arayüzdeki üretim aşamalarının görülebilmesi için bekletir.

## Veri

Yüklenen fotoğraflar ve üretilen modeller kalıcı olarak saklanmaz. Büyük yüklemeleri FastAPI istek
süresince geçici dosyada tutar; istek bitince silinir.

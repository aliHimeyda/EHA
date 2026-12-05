# Burun simülasyonu · ekip entegrasyon sözleşmesi v1

**Bu belge dört kişinin birbirine teslim ettiği verilerin ortak tanımıdır.** Alan adları, birimler, eksenler, görünüm sırası, hata biçimi ve genel fonksiyon imzaları aşağıdaki gibi kullanılacaktır. Her kişi kendi modülünün içinde kullanacağı algoritmayı ve yardımcı fonksiyonları seçebilir. Örneklerdeki sayısal koordinatlar ve kimlikler örnek veridir.

**Tek cümlede akış:** Ali fotoğrafları FastAPI’ye iletir. Emirhan, Hüsna’ya aynı görüntü koordinatlarında eşleştirilmiş fotoğraflar, kameralar ve güvenilir 3B gözlemler verir. Hüsna, kişiye uydurulmuş FLAME kafasını dokulu GLB olarak üretir. Ali bu modeli yükler. Alperen’in TypeScript modülü, altı kaydırıcının değerinden düzenlenen geometriyi hesaplar.

## 1. Kim, kime, ne teslim ediyor?

| Üreten → kullanan | Teslim sınırı | Tek ve kesin çıktı |
|---|---|---|
| Ali (tarayıcı) → Ali (FastAPI) | `POST /reconstructions` | `multipart/form-data` ile bir kişiye ait çekimler |
| Ali (FastAPI) → Emirhan | `VggtService.reconstruct(capture)` | Girdi `CaptureSet`, dönüş `VggtBundle` |
| Emirhan → Hüsna | `HeadBuilder.build_glb(bundle)` | Girdi `VggtBundle`, dönüş doğrudan GLB `bytes` |
| Hüsna → Ali | FastAPI başarı yanıtı | `200 model/gltf-binary` ve `X-Reconstruction-Id` |
| Hüsna ↔ Alperen | Şablon köşe numaralarının ortak anlamı | Aynı `topology_id`, GLB içinde `render_to_template` ve Alperen’in `nose_rig_v1.json` dosyası |
| Ali → Alperen | `createNoseEditor(input, rig)` ve `applyNoseParameters(editor, parameters)` | Kişiye özel başlangıç geometrisi ve altı mutlak değerden güncel `Float32Array` |
| Ali → kullanıcı | İndirme ve karşılaştırma | Orijinal dokulu GLB, değişiklik JSON’u, aynı kamerada iki 3B görünüm |

**Kod sahipliği.** Ali HTTP uç noktasını, istemciyi, GLB yükleyicisini ve ekranları yazar. Emirhan görüntü hazırlığını ve VGGT servisini yazar. Hüsna FLAME uydurma, UV doku ve GLB yazımını üstlenir. Alperen yöntem araştırmasını yapar, burun bölgelerini tanımlar ve deformasyon modülünü yazar. Hüsna GLB dosyasını üretir. HTTP yanıtını Ali oluşturur.

### Adlandırma kuralları

- Python değişken ve metotları `snake_case`, TypeScript değişken ve fonksiyonları `camelCase`, sınıf ve tipler `PascalCase` kullanır.
- HTTP alanları, GLB `extras`, JSON anahtarları ve araç kimlikleri diller arasında **aynen** korunur. Örneğin dış veride `tip_projection` her yerde aynı yazılır; `tipProjection` takma adı kullanılmaz.
- Python ortak tiplerini herkes aynı modülden alır. Önerilen konum `backend/contracts.py`. TypeScript sözleşmeleri için karşılığı `frontend/src/contracts.ts`. Yol öneridir; aşağıdaki tip ve alan adları v1 için sabittir.
- `contract_version` protokolü, `topology_id` köşe sırası ve bağlantılarını, `rig_id` altı aracın bölge/hesap sürümünü belirtir. Yeni bir kişinin yüz şekli değiştiğinde bunlar değişmez.

## 2. Ali → FastAPI · yükleme ve yanıt

Tek kişinin üretimi tek istektir. Aşağıdaki isimler `FormData` anahtarlarıdır. Sağ/sol, çekimde **kişinin kendi başını döndürdüğü yönü** ifade eder. Kamera önizlemesinin aynalı gösterilmesi etiketleri tersine çevirmemelidir.

| Form alanı | Tarayıcı | FastAPI | Zorunluluk ve anlam |
|---|---|---|---|
| `front` | `File` | `UploadFile` | Zorunlu, nötr ve önden |
| `right_45` | `File` | `UploadFile` | Zorunlu, kişinin başı sağına yaklaşık 45° |
| `left_45` | `File` | `UploadFile` | Zorunlu, kişinin başı soluna yaklaşık 45° |
| `right_90`, `left_90` | Her biri `File` | Her biri `UploadFile \| None` | İsteğe bağlı sağ/sol profil |
| `video` | `File` | `UploadFile \| None` | İsteğe bağlı kısa dönüş videosu. Video desteği açıksa seçilen kareler üretime girer. |

Çekirdek sürüm üç zorunlu fotoğrafla çalışır. Fotoğraf aktarımında JPEG ve PNG desteklenir. İstemci cihazdaki başka bir biçimi desteklenen bir biçime çevirebilir veya kullanıcıya anlaşılır bir hata verir. Seçilmemiş isteğe bağlı alan formdan çıkarılır. Yeni bir isteğe önceki kişinin dosyaları karıştırılmaz. Bonus video uygulanmadıysa Ali bu alanı arayüzde sunmaz. API’ye yine de video gönderilirse aşağıdaki `UNSUPPORTED_INPUT` döner.

**Sunucu sırası.** Ali her istekte yeni bir `reconstruction_id` üretir (standart, küçük harfli UUID metni). Dosyaları okur, `CaptureSet` kurar ve aynı işlem içinde sırayla `vggt_service.reconstruct(capture)` ile `head_builder.build_glb(bundle)` çağırır. Modeller sunucu açılışında yüklenir. Ham NumPy dizileri HTTP üzerinden taşınmaz.

| Yanıt | İçerik | İstemcinin işlemi |
|---|---|---|
| `200` | `Content-Type: model/gltf-binary`, gövde ham GLB baytları. `X-Reconstruction-Id` başlığı aynı UUID’yi taşır. | `response.arrayBuffer()` ile oku, modele ait başlık ve GLB kimliğini eşleştir. |
| `4xx` veya `5xx` | `Content-Type: application/json`. Tüm hatalarda aşağıdaki `ApiErrorEnvelope` biçimi. | Dosyaya ait hatayı o alanın yanında, üretim hatasını genel durum alanında göster. |

Yerel geliştirmede web ve API farklı origin kullanıyorsa Ali, `X-Reconstruction-Id` başlığını CORS üzerinden tarayıcıya açar. İstemci `FormData` gönderirken `multipart` sınır bilgisini tarayıcı yazar.

### Hata sözlüğü

| HTTP | `code` | Kim saptar? | `field` |
|---:|---|---|---|
| 422 | `MISSING_INPUT`, `INVALID_IMAGE` | Ali eksik alanı, Emirhan açılamayan/bozuk görüntüyü | İlgili yükleme alanı |
| 415 | `UNSUPPORTED_INPUT` | Ali / Emirhan, desteklenmeyen medya biçimi veya kapalı video özelliği | İlgili yükleme alanı |
| 422 | `FACE_NOT_FOUND`, `WRONG_VIEW`, `IMAGE_BLURRED` | Emirhan | İlgili yükleme alanı |
| 422 | `INSUFFICIENT_GEOMETRY` | Emirhan yetersiz gözlem, Hüsna güvenilir biçimde uydurulamayan kafa | Belirlenebiliyorsa ilgili alan, aksi hâlde `null` |
| 503 | `GPU_UNAVAILABLE` | Emirhan / Hüsna, GPU kullanılamıyor veya bellek yetmedi | `null` |
| 500 | `BUILD_FAILED` | Ali, beklenmeyen üretim veya paketleme hatası | `null` |

Modül hataları Python’da `PipelineError(code, message, field)` ile bildirilir. Ali bunları tablodaki HTTP durumuna çevirir; FastAPI’nin eksik dosya gibi otomatik doğrulama hatalarını da aynı dış biçime dönüştürür. `message` kullanıcıya gösterilecek Türkçe açıklamadır.

```json
{
  "error": {
    "code": "WRONG_VIEW",
    "message": "Sağ çapraz fotoğraf önden çekilmiş görünüyor.",
    "field": "right_45",
    "reconstruction_id": "d8a80ae1-a19b-4e11-8c3d-c949b58793e8"
  }
}
```

## 3. Ali → Emirhan → Hüsna · Python arayüzü

Aşağıdaki sınıflar aynı Python işlemi içindeki teslim biçimidir. Emirhan modeli ister GPU tensörleriyle ister farklı hassasiyetle çalıştırabilir. **Hüsna’ya teslimde** sayısal diziler CPU üzerinde, C düzeninde, aşağıdaki NumPy veri tipinde olur. Bu karar bellek sahipliğini ve hata ayıklamayı basitleştirir. Hüsna optimizasyonda ihtiyaç duyduğu dizileri yeniden GPU’ya alabilir.

```python
from dataclasses import dataclass
from typing import Literal, Protocol
import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
U8 = NDArray[np.uint8]
BoolArray = NDArray[np.bool_]
PhotoSlot = Literal["front", "right_45", "left_45", "right_90", "left_90"]
SourceSlot = Literal["front", "right_45", "left_45", "right_90", "left_90", "video"]
ErrorCode = Literal[
    "MISSING_INPUT", "INVALID_IMAGE", "UNSUPPORTED_INPUT", "FACE_NOT_FOUND",
    "WRONG_VIEW", "IMAGE_BLURRED", "INSUFFICIENT_GEOMETRY",
    "GPU_UNAVAILABLE", "BUILD_FAILED",
]

class PipelineError(Exception):
    def __init__(self, code: ErrorCode, message: str, field: SourceSlot | None = None):
        super().__init__(message)
        self.code, self.message, self.field = code, message, field

@dataclass(frozen=True)
class MediaFile:
    data: bytes
    content_type: str

@dataclass(frozen=True)
class CaptureSet:
    reconstruction_id: str
    photos: dict[PhotoSlot, MediaFile]
    video: MediaFile | None = None

@dataclass(frozen=True)
class ViewObservation:
    slot: SourceSlot
    frame_time_ms: int | None
    original_rgb: U8
    original_to_model_px: F32
    face_mask: BoolArray
    landmarks_px: F32
    landmark_valid: BoolArray
    camera_k: F32
    world_to_camera: F32
    world_points: F32
    point_confidence: F32

@dataclass(frozen=True)
class VggtBundle:
    reconstruction_id: str
    views: tuple[ViewObservation, ...]

class VggtService(Protocol):
    def reconstruct(self, capture: CaptureSet) -> VggtBundle: ...

class HeadBuilder(Protocol):
    def build_glb(self, bundle: VggtBundle) -> bytes: ...
```

`Protocol` satırları iki servisin sağlaması gereken genel arayüzü tanımlar. Başlatma seçenekleri ve ağırlık yolları bu kişiye özel verilerden ayrı tutulur. `MediaFile.data` kodlanmış dosya baytlarıdır. Örneğin JPEG için `content_type = "image/jpeg"`. `CaptureSet.photos` üç zorunlu anahtarı içerir; profil yoksa o anahtar sözlükten çıkarılır.

### Emirhan’ın her görünüm için teslim ettiği alanlar

`H,W` modelin kullandığı işlenmiş görüntünün boyutlarıdır. `Ho,Wo` yönü düzeltilmiş orijinalin boyutlarıdır. Piksel koordinatında `x` sağa, `y` aşağı artar. Sol üst piksel merkezi `(0,0)`. Dizilerde erişim `[y,x]` şeklindedir.

| Alan | Şekil ve tür | Hüsna nasıl kullanır? |
|---|---|---|
| `slot`, `frame_time_ms` | `SourceSlot`, `int \| None` | Fotoğrafta zaman `None`, videoda başlangıçtan itibaren ms. Sıra daima `front, right_45, left_45`, varsa `right_90, left_90`, sonra zaman sırasındaki video kareleri. |
| `original_rgb` | `uint8[Ho,Wo,3]` | RGB, sRGB, 0–255. EXIF yönü uygulanmış, aynalama davranışı veriyle tutarlı. UV için yüksek çözünürlüklü renk kaynağı. |
| `original_to_model_px` | `float32[3,3]` | Sütun vektörüyle orijinal pikseli model pikseline götüren terslenebilir dönüşüm; kırpma, ölçek ve padding dahildir. Doku örneklerken tersini kullan. |
| `face_mask` | `bool[H,W]` | Geçerli yüz alanı `True`. Arka plan ve padding `False`. |
| `landmarks_px`, `landmark_valid` | `float32[7,2]`, `bool[7]` | Model piksel uzayında sıralı `(x,y)` çiftleri. Sıra aşağıda. Görülmeyen noktanın geçerliliği `False`, koordinatı `[0,0]`; geçersiz koordinat kullanılmaz. |
| `camera_k` | `float32[3,3]` | İşlenmiş görüntü için iç kamera matrisi; odak ve ana nokta piksel cinsindendir. |
| `world_to_camera` | `float32[3,4]` | VGGT ortak uzayından o görünümün OpenCV kamera uzayına `[R\|t]`. Kamera eksenleri sağ, aşağı, ileri. |
| `world_points` | `float32[H,W,3]` | Aynı kişiye ait tüm görünümlerde ortak VGGT uzayında `(x,y,z)`. Normalize model birimi. |
| `point_confidence` | `float32[H,W]` | Kullanılan 3B tahminin güven skoru. Büyük değer daha güvenilir; olasılık olarak yorumlanmaz. Hüsna yüz maskesi, sonluluk ve güveni birlikte kullanır. |

**Yedi yüz noktasının sırası** `nose_tip, eye_outer_right, eye_outer_left, mouth_corner_right, mouth_corner_left, alar_base_right, alar_base_left`. Sağ/sol anatomik olarak kişinindir. Hüsna aynı isimleri FLAME üzerinde eşler. Profilde örtülen nokta aynı indekste geçersiz kalır.

**VGGT adaptörü.** Standart `world_points` ve `world_points_conf` çıktılarından `[0,s]` alınarak ilgili `ViewObservation` oluşturulur. Alternatif olarak Emirhan derinlikten konum hesaplarsa ona karşılık gelen `depth_conf` kullanılır. Teslimde yine `world_points` ve `point_confidence` alanları bulunur. `pose_enc` kamera yardımcı işleviyle `camera_k` ve `world_to_camera` alanlarına açılır. Ham kamera kodunu veya ikinci bir derinlik kopyasını Hüsna’nın çözmesi gerekmez. [VGGT çıktı biçimleri](https://github.com/facebookresearch/vggt/blob/main/vggt/models/vggt.py) · [Kamera dönüşümü](https://github.com/facebookresearch/vggt/blob/main/vggt/utils/pose_enc.py)

**İlk entegrasyon kontrolü.** Görünür bir `P_world` için `P_cam = R @ P_world + t` hesaplanır. `P_cam.z > 0` ise `camera_k @ P_cam` sonucunun ilk iki bileşeni üçüncüye bölünerek model pikseli elde edilir. Orijinal fotoğrafta doku aramak için bu piksele `original_to_model_px` matrisinin tersi uygulanır. Baş çekimler arasında dönmüşse yüz maskeleri ve yüzdeki referansların izdüşümü kontrol edilir; arka plandaki yüksek güven tek başına yüz hizalamasını doğrulamaz.

## 4. Hüsna → Ali ve Alperen · düzenlenebilir GLB

Hüsna `build_glb` içinde şu sırayı sahiplenir: yüz gözlemlerini hizala → FLAME’i kişiye uydur → kamera ve orijinal fotoğraflardan görünür UV dokusunu üret → yüzeyi standart baş eksenine taşı → nihai köşe eşlemesini kaydet → dokulu GLB’yi yaz. Hüsna’nın iç optimizasyon sınıfları ekibin diğer modüllerinin bağımlılığı değildir.

**v1 geometri kararı.** GLB, başlangıç yüzeyini taşır. Altı aracın hesaplamasını Alperen tarayıcıda uygular. Ekip GLB’de morph target üretilmesini beklemez. Hüsna–Alperen arasındaki sabit bağlantı **FLAME şablon köşe kimliğidir**.

| GLB alanı | Zorunlu değer / biçim |
|---|---|
| Baş ve geometri | Düzenlenebilir düğümün adı `Head`. Bu düğümde tek üçgen primitive. Varsa göz veya başka yardımcı mesh’ler ayrı düğümlerde. Baş ve atalarının dönüşümleri birim dönüşüm; konum, yön ve ölçek köşelere işlenmiştir. |
| Köşeler ve üçgenler | `POSITION` float32 VEC3, `NORMAL` float32 VEC3, `TEXCOORD_0` float32 VEC2, `indices` işaretsiz tamsayı ve üçgen sırası. `N` dışa aktarılan baş köşesi sayısıdır. |
| Doku | Gömülü JPEG veya PNG, glTF malzemesinin `baseColorTexture` alanına bağlı. GLB tek başına çevrimdışı açılır. |
| Uzay ve birim | Sağ elli baş uzayı; `+X` kişinin solu, `+Y` yukarı, `+Z` yüzden ileri. Konumlar metre. Simetri düzlemi `x=0`. |
| Editör bilgileri | GLB JSON’unda `nodes[Head düğümünün indeksi].extras.nose_editor`. Three.js tarafında `head.userData.nose_editor`. Şema ve türler aşağıdadır. |

```typescript
type ScaleSource = "template_estimate" | "measured_reference";

interface NoseEditorMetadata {
  contract_version: "1.0";
  reconstruction_id: string;
  topology_id: "flame2023_open_v1";
  rig_id: "nose_v1";
  template_vertex_count: number;
  render_to_template: number[];
  scale_source: ScaleSource;
}
```

`render_to_template[i]`, GLB’deki son `i` numaralı köşenin orijinal FLAME şablonundaki **sıfır tabanlı** köşe numarasıdır. Dizi uzunluğu tam `N` olmalı; her eleman `0 ≤ id < template_vertex_count` aralığındadır. UV dikişinde tek şablon köşesinden iki render köşesi çıkabilir; ikisi aynı kimliği taşır ve beraber hareket eder. Şablonun düzenlenebilir baş köşeleri korunur; ihracatta yapılan yeniden sıralama sonrası eşleme yeniden doğrulanır. Kullanıcının gerçek yüzünü küçültmek veya büyütmek bir üretim adımıdır; GLB açılırken Ali görsel amaçla baş mesh’inin ölçeğini değiştirmez, kadrajı kamera ile ayarlar.

`scale_source = "template_estimate"` varsayılandır. Milimetre değerleri GLB’deki model ölçeğinde hesaplanır. Gerçek ölçüye dayalı bir kalibrasyon gerçekten uygulanmışsa `"measured_reference"` yazılabilir. Ham VGGT tahmini tek başına kişiye ait fiziksel ölçek vermez. [FLAME](https://flame.is.tue.mpg.de/) · [VGGT ölçek açıklaması](https://github.com/facebookresearch/vggt/issues/56) · [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)


### Hüsna’nın FLAME ile doku üretimi arasındaki veri

Hüsna’nın modülünde şablon uydurma ve paketleme ayrı geliştirilecekse aşağıdaki adlar kullanılır. Bu iki sınıf Python içinde kalır. Ali’ye teslim edilen tek dosya GLB’dir.

```python
@dataclass(frozen=True)
class FittedHead:
    vertices_m: F32
    triangles: NDArray[np.uint32]
    uv_coords: F32
    uv_triangles: NDArray[np.uint32]
    head_to_camera: F32
    scale_source: Literal["template_estimate", "measured_reference"]

@dataclass(frozen=True)
class TextureAtlas:
    atlas_rgb: U8
```

| Alan | Tür / şekil | Anlam |
|---|---|---|
| `vertices_m` | `float32[V,3]` | FLAME’in orijinal şablon sırasındaki kişiye özgü köşeler. `V = template_vertex_count`. Standart baş eksenlerinde metre. |
| `triangles` | `uint32[F,3]` | Her üçgen için `vertices_m` içindeki üç köşe numarası. |
| `uv_coords`, `uv_triangles` | `float32[U,2]` ve `uint32[F,3]` | Düz doku üzerindeki koordinatlar ve her üçgen köşesinin UV indeksi. UV dikişlerinde `U` ile `V` farklı olabilir. Sözleşmede `u` sağa, `v` aşağı artar, başlangıç sol üsttedir. Kaynak şablon farklıysa Hüsna bir kez dönüştürür. |
| `head_to_camera` | `float32[S,3,4]` | `S = len(bundle.views)`. Uydurma sonrası, metre cinsinden nötr baş noktasını ilgili görünümün kamera uzayına taşıyan afin dönüşüm. Ölçek dönüşümü ve o görünüme ait baş pozu bu matrise işlenir. Piksele izdüşümde ardından aynı görünümün `camera_k` matrisi kullanılır. |
| `atlas_rgb` | `uint8[Th,Tw,3]` | Kişinin kaynak fotoğraflarından örneklenmiş RGB/sRGB doku resmi. Kaynak görünüm seçimi görünürlük, açı ve kaliteyi dikkate alır. GLB’ye resim kodlanmış olarak gömülür. |

Örneğin bir köşenin konumunu ve UV’sini GLB’ye aktarırken `(şablon köşe ID, UV ID)` çifti benzersiz render köşesini belirler. İki ayrı UV ID aynı şablon köşesine aitse Hüsna iki ayrı render kaydı yazar ve her ikisinin `render_to_template` değerini aynı tutar.


## 5. Hüsna ↔ Alperen · altı aracın ortak verisi

**Alperen’in teslimi** `nose_rig_v1.json` ve bunu okuyan TypeScript modülüdür. Hüsna ile aynı FLAME 2023 Open şablon dosyasını kullanarak bölgeleri **bir kez**, şablon köşe kimlikleri üzerinden tanımlar. JSON, frontend ile birlikte yerelde dağıtılır. Hüsna her kişi için farklı fotoğraf dokusu ve kişiye uydurulmuş köşe konumları üretir; aynı topoloji için bu bölge dosyası yeniden üretilmez.

### Araç sözlüğü

Tablodaki sıra sabit dışa aktarma sırasıdır. Sıfır her araçta orijinal durumu belirtir. Genişlikler iki anatomik sınır arasındaki **toplam** değişimdir. Aralıklar yarışma raporundaki önerilerin bu ekip tarafından v1 için seçilmiş karşılıklarıdır.

| `NoseToolId` | Türkçe etiket | Birim | Min / maks. | Pozitif değer | Otomatik kamera |
|---|---|---|---:|---|---|
| `dorsal_hump` | Burun sırtı kemeri | `mm` | −4 / +2 | Kemer belirginleşir | `right_90` |
| `tip_projection` | Burun ucu çıkıklığı | `mm` | −4 / +4 | Uç öne gider | `right_90` |
| `tip_rotation` | Burun ucu kalkıklığı | `deg` | −15 / +15 | Uç yukarı döner | `right_90` |
| `tip_width` | Burun ucu genişliği | `mm` | −3 / +1 | Uç genişler | `front` |
| `alar_base_width` | Kanat tabanı genişliği | `mm` | −4 / +2 | Kanat tabanı genişler | `base` |
| `bridge_width` | Burun sırtı genişliği | `mm` | −2 / +2 | Sırt genişler | `front` |

```typescript
type NoseToolId =
  | "dorsal_hump" | "tip_projection" | "tip_rotation"
  | "tip_width" | "alar_base_width" | "bridge_width";
type NoseParameters = Record<NoseToolId, number>;
type Unit = "mm" | "deg";
type StandardView = "front" | "right_45" | "left_45" | "right_90" | "left_90" | "base";
type CompareMode = "side_by_side" | "wipe";

interface ToolSpec {
  id: NoseToolId;
  label: string;
  unit: Unit;
  min: number;
  max: number;
  defaultView: StandardView;
}

type RigAnchor =
  | "nose_tip" | "dorsal_peak" | "tip_left" | "tip_right"
  | "alar_base_left" | "alar_base_right" | "bridge_left" | "bridge_right";
interface RigRegion {
  vertex_ids: number[];
  weights: number[];
}
interface NoseRig {
  contract_version: "1.0";
  topology_id: NoseEditorMetadata["topology_id"];
  rig_id: NoseEditorMetadata["rig_id"];
  template_vertex_count: number;
  anchors: Record<RigAnchor, number>;
  regions: Record<NoseToolId, RigRegion>;
}
declare const TOOL_SPECS: readonly ToolSpec[];
declare const ZERO_PARAMETERS: Readonly<NoseParameters>;
```

**Anlamı.** `anchors` her anatomik noktayı bir şablon köşe kimliğine eşler. `regions[tool].vertex_ids` o araçtan etkilenen şablon köşeleridir; aynı bölge içinde tekrar bulunmaz. `weights[k]` karşılık gelen köşenin `0…1` etki ağırlığıdır. İki dizinin uzunluğu eşittir; listede bulunmayan köşenin ağırlığı sıfırdır. Çekirdek referans noktalarındaki ağırlık birim ve açı testlerini sağlayacak biçimde tanımlanır. Gerçek indeksleri Alperen ve Hüsna kullandıkları şablon üzerinde doğrular. İlk ortak teslimde kullanılan şablonun kesin dosya adı ve SHA-256 özeti ekip README’sine yazılır. Şablon revizyonu köşe sırasını değiştirirse yeni bir `topology_id` gerekir.

**Tek konfigürasyon kaynağı.** Alperen `TOOL_SPECS: readonly ToolSpec[]` ve `ZERO_PARAMETERS: Readonly<NoseParameters>` sabitlerini dışa aktarır. `TOOL_SPECS` tablo sırasındadır; `ZERO_PARAMETERS` altı anahtarın hepsini sıfır içerir. Ali kaydırıcıları, etiketleri, birimleri ve otomatik kamerayı aynı `TOOL_SPECS` üzerinden üretir.

### Alperen’in araştırma ve yöntem teslimi

- Her araç için etki bölgesi, referans noktası, pozitif yön, dönüş varsa eksen ve merkez açıklanır. Yöntem seçimi Alperen’indir. Literatür notuna aday yöntemler, seçimin gerekçesi, yararlanılan kaynaklar ve örnek modelde yapılan ölçüm yazılır.
- Hesap metre ölçekli **orijinal yerel baş koordinatlarından** başlar. Milimetre girdisi `value / 1000`, derece girdisi radyana çevrilerek uygulanır. `+2 mm` uç çıkıklığı, tek araç açıkken uç referansını `+Z` yönünde model üzerinde 0,002 m ilerletir. `−2 mm` kanat genişliği her tarafta orta düzleme doğru 0,001 m hareket oluşturur. Uç kalkıklığının pozitif işareti ucu yukarı taşır.
- Birden çok değer aktifken deterministik sırayı sabitleyin: dört yerel şekil değişikliğinin (`dorsal_hump, tip_width, alar_base_width, bridge_width`) etkilerini başlangıç yüzeyinde hesapla, sonra `tip_rotation`, son olarak `tip_projection` uygula. Aynı altı değer, kullanıcının kaydırıcıları oynatma sırasından bağımsız aynı yüzeyi verir.

## 6. Ali ↔ Alperen · tarayıcı tarafındaki çağrılar

Aşağıdaki TypeScript tipleri 4. ve 5. bölümdeki tiplerle aynı sözleşmenin parçalarıdır. HTTP’ye çıkan anahtarlar ile editörün belleğindeki değişken adları ayrı satırlarda gösterilmiştir.

```typescript
type PhotoSlot = Exclude<StandardView, "base">;
type SourceSlot = PhotoSlot | "video";
type CaptureFiles = {
  front: File;
  right_45: File;
  left_45: File;
  right_90?: File;
  left_90?: File;
  video?: File;
};
type ErrorCode =
  | "MISSING_INPUT" | "INVALID_IMAGE" | "UNSUPPORTED_INPUT" | "FACE_NOT_FOUND"
  | "WRONG_VIEW" | "IMAGE_BLURRED" | "INSUFFICIENT_GEOMETRY"
  | "GPU_UNAVAILABLE" | "BUILD_FAILED";
interface ApiErrorEnvelope {
  error: {
    code: ErrorCode;
    message: string;
    field: SourceSlot | null;
    reconstruction_id: string;
  };
}
interface ReconstructionResult {
  reconstructionId: string;
  originalGlb: ArrayBuffer;
}
interface HeadGeometryInput {
  basePositions: Float32Array;
  triangleIndices: Uint32Array;
  renderToTemplate: Uint32Array;
  metadata: NoseEditorMetadata;
}
interface NoseEditor {
  apply(parameters: Readonly<NoseParameters>): Float32Array;
}
declare function createNoseEditor(input: HeadGeometryInput, rig: NoseRig): NoseEditor;
declare function applyNoseParameters(
  editor: NoseEditor, parameters: Readonly<NoseParameters>
): Float32Array;
declare function requestReconstruction(
  files: CaptureFiles, signal?: AbortSignal
): Promise<ReconstructionResult>;
```

| Ad / sorumlu | Girdi | Çıktı ve davranış |
|---|---|---|
| `requestReconstruction` · Ali | `CaptureFiles` | `Promise<ReconstructionResult>`. Ham yanıt baytlarını orijinal GLB için saklar. Başarısız HTTP’de `ApiErrorEnvelope` okunur. Ağ kopması ve kullanıcı iptali istemcide ele alınır. |
| `createNoseEditor` · Alperen | Ali’nin GLB’den çıkardığı `HeadGeometryInput` ve yerel `NoseRig` | `NoseEditor`. Sürüm, topoloji, rig, köşe sayısı, eşleme ve sayısal geçerlilik kontrol edilir. Alperen başlangıç geometrisini korur; bir kez şablon → render köşeleri eşlemesini kurar. |
| `applyNoseParameters` · Alperen | `NoseEditor` ve altı değerin tamamı | `editor.apply(parameters)` için genel giriş. Dönüş metre cinsinden düz XYZ dizisidir; uzunluğu `3*N`. Önceki kareye fark eklenmez. Normal değerleri aralığa sınırla, eksik veya sonlu olmayan girdiyi reddet. |
| Sahne güncellemesi · Ali | Dönüşteki `Float32Array` | Ayrı düzenlenmiş mesh’in `position` alanına kopyalar, güncelleme işaretini koyar, normalleri ve gerekli hacim sınırlarını günceller; sahneyi çizer. Orijinal görünüm ayrı geometri kullanır. |

`basePositions` ve `triangleIndices` GPU tamponunun fiziksel belleğine bağımlı olmayan, yerel uzayda düz dizilerdir. Ali iç içe geçirilmiş Three.js özniteliklerini gerekirse açar ve 16 bit indeksleri `Uint32Array`’e genişletir. `renderToTemplate`, GLB `metadata.render_to_template` alanının sayısal kopyasıdır. `createNoseEditor` şablon sürümü veya eşleme uyuşmadığında hata verir; Ali modeli “düzenlemeye hazır” olarak işaretlemez. `applyNoseParameters` aynı çıktı tamponunu yeniden kullanabilir. Ali geri alma geçmişinde **parametre kopyaları** saklar.

**Kamera ve karşılaştırma.** Çekimle aynı sözlük kullanılır: örneğin `right_45` modelin başı kendi sağına dönmüş gibi görünen karedir. Sabit başa bakan ön kamerayı +Z’den +X yönüne 45° taşımak bu görüntüyü verir. `base` alttan görünümü seçer. Modelin gerçek sağı ve solu örnek GLB üzerinde birlikte doğrulanır. `side_by_side` ve `wipe` kiplerinde öncesi ve sonrası aynı kamera, yön, yakınlaştırma ve ışık ayarlarını kullanır. Ali tek sürüklemede oluşan ara karelerden bir geçmiş kaydı üretir; geri al son tamamlanan hareketin öncesine, sıfırla altı sıfıra döner.

## 7. Dosya çıktıları ve baştan sona bir örnek

**Ali’nin dışa aktardığı dosyalar** `<reconstruction_id>_original.glb` ve `<reconstruction_id>_changes.json` olarak adlandırılır. İlk dosya HTTP’den gelen orijinal baytlardır. İkinci dosya sıfırdan farklı **son değerleri** taşır. Sıfırlama sonrası `changes` boş dizidir; aynı aracın iki kaydı olmaz. Araçlar 5. bölümdeki tablo sırasıyla yazılır. Rakamlar JSON sayısıdır, arayüzdeki Türkçe ondalık virgül veya birim metni sayıya eklenmez.

```typescript
type ChangeEntry =
  | { tool: "tip_rotation"; value: number; unit: "deg" }
  | { tool: Exclude<NoseToolId, "tip_rotation">; value: number; unit: "mm" };
interface ChangesExport {
  contract_version: "1.0";
  reconstruction_id: string;
  topology_id: NoseEditorMetadata["topology_id"];
  rig_id: NoseEditorMetadata["rig_id"];
  model: string;
  changes: ChangeEntry[];
}
declare function buildChangesExport(
  metadata: NoseEditorMetadata, parameters: Readonly<NoseParameters>
): ChangesExport;
```

**Örnek senaryo.** Ali `front`, `right_45`, `left_45` alanlarını gönderir. Emirhan tek `VggtBundle` içinde üç `ViewObservation` döndürür. Hüsna `Head` düğümlü GLB üretir. Ali orijinal yüzeyi açar, Alperen’in editörünü kurar. Kullanıcı kanat tabanını −2 mm ayarlar. O anda Alperen’e giden **tam parametre nesnesi** şöyledir:

```json
{
  "dorsal_hump": 0,
  "tip_projection": 0,
  "tip_rotation": 0,
  "tip_width": 0,
  "alar_base_width": -2,
  "bridge_width": 0
}
```

Ali `applyNoseParameters(editor, parameters)` sonucunu sahneye aktarır. Sağ ve sol kanat toplamda 2 mm yaklaşır. API’ye yeni bir istek gitmez. Kullanıcı dışa aktar dediğinde `buildChangesExport` şu nesneyi üretir:

```json
{
  "contract_version": "1.0",
  "reconstruction_id": "d8a80ae1-a19b-4e11-8c3d-c949b58793e8",
  "topology_id": "flame2023_open_v1",
  "rig_id": "nose_v1",
  "model": "d8a80ae1-a19b-4e11-8c3d-c949b58793e8_original.glb",
  "changes": [
    { "tool": "alar_base_width", "value": -2, "unit": "mm" }
  ]
}
```

## 8. Entegrasyonun geçtiğini nasıl anlarız?

| Birlikte kontrol edenler | Deneme | Geçiş ölçütü |
|---|---|---|
| Ali + Emirhan | Üç geçerli fotoğraf, ardından tek eksik sağ çapraz | İlkinde aynı UUID ile üç gözlem gelir. İkincisinde `422 / MISSING_INPUT` ve `field = "right_45"` döner. |
| Emirhan + Hüsna | Örnek kişinin maske ve yüz noktalarını üç kaynak fotoğraf üzerine geri çiz | Ön/sağ/sol sırası korunur. Burun ve gözler doğru fotoğraftaki anatomik konumlarla örtüşür. Doku hizası için kullanılan matris yönü de bu testte görünür. |
| Hüsna + Alperen | Aynı şablondan bir örnek GLB, rig JSON’u ve bir UV dikişinde çoğaltılmış köşe | Her iki render köşesi aynı şablon ID’sine ve aynı harekete sahip. `Head` metre ölçeğinde, ileri yön +Z. Baştaki altı değer sıfır. |
| Alperen + Ali | Uç çıkıklığı `+2`, kanat tabanı `−2` ve uç kalkıklığı `+5` araçlarını ayrı ayrı uygula | Modelde uç referansının ileri farkı 2 mm, iki kanat arası fark −2 mm, uç bölgesinin tanımlı dönüşü +5°. Orijinal model ve etkilenmeyen yanak noktaları sabit. |
| Ali + Alperen | Önce iki aracı değiştir; ters giriş sırasıyla aynı son değerleri ver; sonra geri al ve sıfırla | Aynı parametreler aynı geometriyi verir. İki karşılaştırma kipinin kamerası eşleşir. Sıfırlamada başlangıç geometrisi ve `changes: []` geri gelir. |
| Dört kişi | Bir yeni gönüllüyle fotoğraf yükle, düzenle ve iki dosyayı indir | GLB bağımsız açılır, doku vardır, UUID’ler eşleşir. Süre fotoğrafların yüklenmesinden ilk **düzenlenebilir, dokulu kareye** kadar ölçülür. |

**Paralel çalışmak için ilk teslimler.** Ali bir örnek GLB ile ekrana başlayabilir. Emirhan bir kişiye ait gerçek `VggtBundle` teslim eder. Hüsna, VGGT uydurması hazır olmadan da FLAME şablonundan `render_to_template` içeren deneme GLB’si oluşturabilir. Alperen bu dosya üzerinde önce tek araçla yön ve ölçeği doğrular, ardından altı aracı tamamlar. Deneme dosyaları ve gerçek ölçüm sonuçları bu sözleşmeden ayrı uygulama teslimleridir.

**Dayanak.** Zorunlu ekranlar, altı araç, görünüm ve dışa aktarma gereksinimleri yarışma raporunun 4–7 ve 9–10. bölümlerine dayanır. Python sınıfları, API hata kodları, rig taşıma yöntemi ve TypeScript imzaları ekibin bu raporla sabitlediği uygulama kararlarıdır. [Yarışma raporu](https://chatgpt.com/library?file_id=libfile_579d9bb7640c8191868f9f789c6c80be&account_id=personal) · [Three.js GLTFLoader](https://threejs.org/docs/pages/GLTFLoader.html)


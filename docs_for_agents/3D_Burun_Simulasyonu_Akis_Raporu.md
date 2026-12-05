# Üç fotoğraftan düzenlenebilir 3B kafaya
## Burun simülasyonu için uçtan uca teknik akış raporu

Kullanıcı ön, sağ çapraz ve sol çapraz fotoğraflarını yükler. Yerel bilgisayar bu üç görüntüden kişiye özgü bir kafa geometrisi tahmin eder ve fotoğraflardaki görünümü bu yüzeye kaplar. Tarayıcı ortaya çıkan dokulu kafayı bir kez yükler. Kullanıcı bundan sonra burnu anlık düzenleyebilir, orijinal hâliyle karşılaştırabilir ve değişikliklerini kaydedebilir.

Bu rapor, ekibin seçtiği **TypeScript + Three.js** frontend’i ve **Python + FastAPI + PyTorch** backend’i için **VGGT + FLAME** kullanılması hâlindeki uygulama tasarımını anlatır. VGGT’nin görevi görüntülerden 3B bilgi tahmin etmek, FLAME’in görevi ise bu bilgiyi düzenlemeye uygun bir kafa yüzeyine oturtmaktır. Hedef donanım **RTX 4060 8 GB**’dır. Bu bilgisayardaki bellek tüketimi, toplam süre ve burun benzerliği henüz ölçülmemiştir.

## Akışın bütünü

```mermaid
flowchart TD
    A["Üç fotoğraf"] --> B{"Açı ve görüntü kalitesi uygun mu?"}
    B -->|Hayır| C["İlgili fotoğrafı yeniden seç"]
    C --> A
    B -->|Evet| D["VGGT ile 3B noktaları ve kameraları tahmin et"]
    B -->|Evet| E["Orijinal renkli görüntüleri sakla"]
    D --> F["FLAME yüzeyini kişiye uydur"]
    D --> G["Görünür yüzeylere fotoğraf dokusu aktar"]
    E --> G
    F --> G
    G --> H["Dokulu kafayı ve düzenleme verilerini GLB olarak gönder"]
    H --> I["Orijinal görünüm"]
    H --> J["Kaydırıcılarla düzenlenen görünüm"]
    I --> K["Aynı kamerayla karşılaştır"]
    J --> K
```

### 1. Uygulama açılır ve üç fotoğraf alınır

**Backend açılırken** seçilen VGGT ağırlıkları yüklenir. FLAME şablonu, şablonun UV koordinatları ve ekipçe tanımlanan burun bölgeleri hazırlanır. Hazır model üzerinde çıkarım yapılacağı için geliştirme akışı bir eğitim veri seti indirmeye bağlı değildir. Her kişiye ait fotoğraflar o kişinin modelini üretmek için kullanılır.

**Frontend’de** kullanıcı fotoğrafları üç etiketli alana yerleştirir: ön, sağ çapraz (~45°) ve sol çapraz (~45°). Sistem eksik dosyayı, yüzün seçilemediği görüntüyü, belirgin bulanıklığı ve yanlış yönü kullanıcıya bildirir. Uyarı hangi çekimin yenileneceğini belirtir. Örneğin “Sağ çapraz fotoğrafta yüz önden görünüyor” mesajı kullanıcıya neyi düzelteceğini söyler. İsteğe bağlı profil fotoğrafları ve kısa video ayrıca alınabilir.

**Örnek API sözleşmesi:** Frontend üç dosyayı `POST /reconstructions` isteğinde `multipart/form-data` olarak yerel FastAPI servisine gönderir. Alanlar `front`, `right_45` ve `left_45` olabilir. Sunucu dosyaların varlığını ve çözülebilirliğini yeniden kontrol eder. Başarılı yanıt dokulu GLB’yi, hatalı girdi yanıtı ise ilgili alanı ve düzeltme nedenini taşır. Telefon kullanıldığında istek aynı yerel ağdaki ekip bilgisayarına gider.

### 2. Backend fotoğrafları iki amaç için hazırlar

| Hazırlanan veri | Ne yapılır? | Sonraki kullanım |
|---|---|---|
| **Model girdisi** | Telefonun yön bilgisi uygulanır. Görüntüler seçilen modelin beklediği boyuta, kanal sırasına ve sayı aralığına getirilir. Yüz maskesi ve ayırt edici yüz noktaları hazırlanabilir. | VGGT tahmini, yüzü arka plandan ayırma ve şablonu hizalama. |
| **Doku kaynağı** | Yönü düzeltilmiş, yüksek çözünürlüklü renkli görüntü saklanır. Her görünümün kırpma, ölçekleme ve kenar boşluğu dönüşümleri kaydedilir. | Modeldeki bir noktanın orijinal fotoğrafta hangi piksele denk geldiğini bulma. |

Örneğin ön fotoğrafın kenarlarından kırpıp yüzü küçülttükten sonra burun ucu model girdisinde başka piksel koordinatlarına taşınır. Doku üretiminde ters dönüşüm uygulanır. Aksi hâlde geometrisi doğru olan bir yüzün üzerine burun ve dudak renkleri kaymış biçimde kaplanabilir.

### 3. VGGT çalışır ve sayısal 3B tahminler üretir

PyTorch üç görünümü birlikte VGGT’ye verir. Çıktı, anahtarları isimlendirilmiş bir Python sözlüğüdür. İçindeki **tensörler** çok boyutlu sayı dizileridir. Aşağıdaki örnekte ilk boyut tek kişilik işlem grubunu, ikinci boyut üç görünümü, `H` ve `W` ise işlenen görüntünün yüksekliğini ve genişliğini gösterir.

| Çıktı | Örnek boyut | Anlamı |
|---|---|---|
| `world_points` | `[1, 3, H, W, 3]` | Her piksel için ortak bir 3B koordinat sisteminde tahmin edilen `[x, y, z]` konumu. |
| `depth` | `[1, 3, H, W, 1]` | Her pikselde görünen yüzey için kameraya göre tahmin edilen derinlik. |
| `world_points_conf`, `depth_conf` | Her biri `[1, 3, H, W]` | Karşılık gelen konum veya derinlik tahmininin güven puanı. |
| `pose_enc` | `[1, 3, 9]` | Her görünümün kamera bilgisi. VGGT’nin yardımcı işleviyle iç ve dış kamera matrisleri çıkarılır. |

Örneğin `world_points[0, 0, 120, 180]`, ilk görünümün 120. satır ve 180. sütunundaki piksel için üç sayı verir. O piksel burun ucunu görüyorsa sonuç burun ucuna ait bir **konum tahminidir**. “Burun ucu” etiketi ve komşu noktalarla üçgen bağlantıları henüz bu veride tanımlı değildir. Backend yüz maskesini ve güven puanlarını kullanarak işe yarayan gözlemleri seçer. 3B konumlar doğrudan nokta haritasından alınabilir veya derinlik ile kamera matrislerinden hesaplanabilir. [VGGT çıktı tanımları](https://github.com/facebookresearch/vggt/blob/main/vggt/models/vggt.py) · [VGGT kullanım örneği](https://github.com/facebookresearch/vggt)

### 4. FLAME şablonundan kişinin başlangıç kafası oluşturulur

FLAME, köşeleri ve üçgen bağlantıları önceden tanımlı parametrik bir kafa modelidir. **Şablon uydurma (fitting)** sırasında değiştirdiğimiz şey o kişinin kafa şekli ve pozuna ait parametrelerdir. VGGT’nin eğitim ağırlıkları sabit kalır. Bu işi Python backend yürütür. [FLAME projesi ve şablon uydurma örnekleri](https://flame.is.tue.mpg.de/)

1. **İlk hizalama.** Şablonun göz köşeleri, burun ucu ve ağız köşeleri gibi referansları fotoğraflardaki karşılıklarına hizalanır. Başın yönü ve başlangıç ölçeği belirlenir.
2. **Kişiye uydurma.** Backend, şablon yüzeyi ile güvenilir 3B yüz noktaları arasındaki farkı azaltır. Aynı yüz noktalarının üç fotoğraf üzerindeki izdüşümleri de kontrol edilir. Nötr ifadeli üç çekimde ortak bir kişi şekli kullanılır. Poz değişiklikleri her görünüm için hesaba katılır.
3. **Burun ayrıntısı.** Kemer, uç ve kanatlar üç görünümde ayrıca kontrol edilir. Şablon bu ayrıntıları fazla düzleştiriyorsa burun çevresine sınırlı, kenarlara doğru yumuşayan bir yerel düzeltme uygulanabilir. Her düzeltmeden sonra üç görünüme uyum yeniden değerlendirilir.
4. **Editöre uygun yüzey.** Sonuç, köşe konumları ve üçgen bağlantılarından oluşur. Örneğin `[12, 38, 41]`, bu numaralardaki üç köşenin bir yüzey üçgeni oluşturduğunu gösterir. Şablonun bağlantı düzeni korunduğu için ekip burun ucunu, sırtını ve kanatlarını tanımlayan bölgeleri kişiler arasında yeniden kullanabilir.

**Ölçek:** Orijinal VGGT normalleştirilmiş ölçekte tahmin verir. Model birimini metreye dönüştürmek, gerçek kişinin fiziksel ölçüsünü tek başına belirlemez. Bilinen bir yüz mesafesi veya çekimdeki güvenilir bir ölçek referansı varsa bununla kalibrasyon yapılabilir. Böyle bir referans yoksa kaydırıcıdaki “2 mm”, tahmini ölçekli model üzerindeki değişimi ifade eder. [VGGT geliştiricisinin ölçek açıklaması](https://github.com/facebookresearch/vggt/issues/56)

### 5. Fotoğraflardaki renk kişiye özgü yüzeye aktarılır

Bu aşamanın girdisi **kişiye uydurulmuş yüzey**, **kamera bilgileri** ve **orijinal fotoğraflardır**. UV koordinatı `[u, v]`, yüzeyin bir konumunun düz doku resmindeki adresidir. O adresteki `[R, G, B]` ise renktir. Sonuç, yüzeyin farklı bölgeleri için farklı renk ve ayrıntılar içeren bir **2B doku resmi** olur.

Örneğin sağ burun kanadını kaplamak için backend, o yüzey parçasının her kameradan hangi piksele göründüğünü hesaplar. Burun kanadı bir görüntüde başka bir yüzeyin arkasında kalıyorsa o görüntüyü o bölge için eler. Kalan görünümlerde açı ve netliği dikkate alır. Birden fazla kaynak uygunsa renkleri geçiş çizgisi bırakmayacak biçimde harmanlar. Aynı işlem ten, kaş, dudak ve göz çevresinde de yürütülür. Bu yöntemde renkleri kümelere ayıran K-means’e ihtiyaç yoktur. [Çoklu görünümden yüz dokusu oluşturma](https://mail.dpi-journals.com/index.php/dteees/article/view/28949)

Üç açı, başın arkasını ve burun altının tamamını göstermeyebilir. Bu bölgelerde şablonun geometrisi ve uygun bir doku tamamlama yöntemi kullanılabilir. Ürün sunumunda doğrudan gözlenen ayrıntılar ile tahmin edilen bölgelerin ayrımını korumak önemlidir.

### 6. Altı burun aracı hazırlanır ve başlangıç modeli GLB’ye yazılır

FLAME kişiye ait başlangıç şeklini sağlar. Yarışmada istenen altı aracın davranışını ekip tanımlar. Her araç için etkilenen köşeler, hareketin yönü veya dönme ekseni ve etkinin komşu köşelere ne kadar yayılacağı belirlenir. Genişlik araçlarında sağ ve sol taraf ortak bir orta düzleme göre hareket eder.

| Burun aracı | Model üzerinde ne değişir? | Raporda önerilen aralık | Kontrol görünümü |
|---|---|---:|---|
| Burun sırtı kemeri | Kemerin yerel yüksekliği | −4 ile +2 mm | Profil |
| Burun ucu çıkıklığı | Ucun öne veya geriye konumu | ±4 mm | Profil, alt |
| Burun ucu kalkıklığı | Uç bölgesinin belirlenen eksen etrafındaki açısı | ±15° | Profil |
| Burun ucu genişliği | Uç bölgesinin iki yanı arasındaki açıklık | −3 ile +1 mm | Ön, alt |
| Kanat tabanı genişliği | Kanatların yüzle birleştiği iki nokta arasındaki mesafe | −4 ile +2 mm | Ön, alt |
| Burun sırtı genişliği | Sırt çizgileri arasındaki açıklık | ±2 mm | Ön |

Öteleme ve genişlik araçları için uygulanabilir bir seçenek **morph target** kullanmaktır. Bu, etkilenen köşeler için hazırlanmış `[Δx, Δy, Δz]` hareketlerinin listesidir. Örneğin toplam kanat genişliği 2 mm azaltılacaksa simetrik tanımda sağ ve sol referans noktaları merkeze doğru birer mm yaklaşır. Uç kalkıklığında ise aracın derece cinsinden doğru çalışması için uygun dönme merkezi ve ekseni tanımlanır. Frontend’de bu eksen etrafında doğrudan dönüş uygulanabilir.

Backend, **başlangıç konumlarını, üçgenleri, UV’leri, malzemeyi ve gömülü doku resmini** GLB’ye yazar. Seçilen uygulamaya göre morph target’lar ve araçların gerektirdiği ek veriler de taşınabilir. Başlangıçta tüm düzenleme değerleri sıfırdır. Dosya dışa aktarılırken UV sınırlarında köşeler çoğaltılırsa araç verileri de dışa aktarılan köşe sırasıyla eşleştirilir. FastAPI örnek başarılı yanıtta bu dosyayı `model/gltf-binary` olarak döndürür. [Khronos glTF 2.0 standardı](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)

### 7. Three.js modeli açar ve kullanıcı burnu düzenler

Frontend, GLB’yi `GLTFLoader` ile okur. Düzenlenmemiş başlangıç durumunu saklar ve modelin düzenlenen görünümünü açar. **Hız ölçümünün bitişi**, dokulu model ekranda göründüğü ve burun araçları gerçekten kullanılabilir olduğu andır. API yanıtının gelmesi yalnızca ara aşamadır. [Three.js GLTFLoader](https://threejs.org/docs/pages/GLTFLoader.html)

**Örnek etkileşim — burun ucu çıkıklığı +2 mm:**

1. Kullanıcı çıkıklık aracını seçer. Kamera profil görünümüne geçer.
2. TypeScript, kaydırıcıdan `+2 mm` değerini okur. Metre ölçeğinde bu uzaklık model üzerinde `0,002 m` olur.
3. Düzenleme kodu, kişinin başına göre ileri yönü kullanır. Örneğin morph target uç noktasında +4 mm olarak hazırlanmışsa tek başına bu aracın +2 mm etkisi için ağırlık `0,5` olur. Komşu köşelerde önceden tanımlanan etki giderek azalır.
4. Three.js güncel yüzeyi aynı dokuyla çizer. Her sürüklemede yalnızca tarayıcıdaki düzenleme durumu değişir. Orijinal GLB korunur. Bir sonraki konum, başlangıç geometrisi ve o anki araç değerlerinden hesaplanır. Böylece `+2 → +1 → 0` hareketi boyunca sayısal kaymalar birikmez.
5. Geri al komutu, aracı son değişiklikten önceki değerine döndürür. Sıfırla komutu bütün araçları başlangıç değerine döndürür. Birkaç araç birlikte kullanıldığında dönme ve öteleme sırası sabit tutulur.

### 8. Öncesi ve sonrası karşılaştırılır, sonuç dışa aktarılır

| İşlem | Uygulamanın davranışı |
|---|---|
| **Yan yana karşılaştırma** | Solda kişinin orijinal dokulu 3B kafası, sağda aynı kafanın düzenlenmiş hâli gösterilir. İki görünüm aynı açı, yakınlaştırma ve aydınlatmayı kullanır. |
| **Perdeli karşılaştırma** | İki görünüm aynı kadraja üst üste hizalanır. Kullanıcı ayırıcı çizgiyi kaydırarak örneğin kemer çizgisindeki farkı görür. |
| **Altı standart görünüm** | Ön, sağ çapraz, sağ profil, sol çapraz, sol profil ve alt görünüm tek dokunuşla seçilir. Seçim iki modelin kamerasına da uygulanır. |
| **Dışa aktarma** | Kullanıcı **düzenlenmemiş dokulu GLB’yi** ve **uygulanan değişiklikleri içeren JSON’u** alır. JSON’da araç, değer ve birim açıkça belirtilir. |

Aşağıdaki örnekte kullanıcı iki düzenleme yapmıştır. Model dosyası aynı kişinin başlangıç durumunu taşır. Bu örnek, yarışma ekibinin kullanabileceği JSON biçimlerinden biridir.

```json
{
  "model": "kisi_01_orijinal.glb",
  "changes": [
    { "tool": "tip_projection", "value": 2.0, "unit": "mm" },
    { "tool": "tip_rotation", "value": 5.0, "unit": "deg" }
  ]
}
```

## Yarışma öncesinde akış nasıl doğrulanır?

- **Kişiye benzerlik:** Geliştirme setindeki üç zorunlu açıyla modeli üretin. Ayrı tuttuğunuz profil fotoğraflarında burun sırtını, ucun öne çıkıklığını ve açısını aynı yönden karşılaştırın. Bu deneme, editördeki orijinal/düzenlenmiş karşılaştırmasından farklı bir soruyu yanıtlar: başlangıç kafası kişiye ne kadar benziyor?
- **Düzenleme doğruluğu:** Her aracı sıfırda ve iki uç değerinde kontrol edin. Uç çıkıklığında referans noktasının yer değiştirmesini, genişlikte iki nokta arasındaki toplam farkı, kalkıklıkta açı değişimini ölçün. Orijinale dönünce üçgen ağı ve doku hizası ilk görünümü vermeli.
- **Hız ve bellek:** Gerçek üç fotoğrafla, ekran kaydı açıkken yüklemeden ilk düzenlenebilir kareye kadar ölçün. Alt süreleri ayrı kaydedin: görsel hazırlık, VGGT, FLAME uydurma, doku ve GLB üretimi, transfer ve tarayıcıda açılış. Kişi 1 için hız bonusları 1 dakikanın altında +20, 3 dakikanın altında +10 ve 5 dakikanın altında +5’tir. En yüksek geçerli kademe uygulanır. Kişi 1’in modeli 10 dakika içinde çıkmazsa takım puan alamaz.
- **Yerel çalışma ve teslim:** Gönüllü verileri etkinlik kapsamında yerelde işlenir ve etkinlik sonunda yarışma kurallarına göre silinir. README ve sunumda kullanılan model, ağırlık sürümü ve lisansı belirtilir. Özellikle VGGT deposunda özgün ağırlıklarla ticari kullanıma yönelik ayrı ağırlıkların koşulları farklıdır. [VGGT proje deposu ve lisans notu](https://github.com/facebookresearch/vggt#license)

Yarışma gereksinimleri için temel kaynak, §4–6, §8, §9.3–9.4 ve §10.2–10.5’tir. [Hackathon 3D Burun Yarışma Raporu](https://chatgpt.com/library?file_id=libfile_579d9bb7640c8191868f9f789c6c80be&account_id=personal)

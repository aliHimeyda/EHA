# Fotoğraftan 3B burun simülasyonu

## Teknik altyapı ve görev dağılımı

Kullanıcı önden, sağ çaprazdan ve sol çaprazdan çekilmiş üç fotoğraf yükler. Yerel bilgisayar bu fotoğraflardan kişiye özgü, dokulu bir 3B kafa üretir. Kullanıcı modeli tarayıcıda döndürür, burnu kaydırıcılarla düzenler ve sonucu orijinal modelle karşılaştırır. Aynı web arayüzü telefonda ve bilgisayarda kullanılabilir.

| Teknoloji | Çalıştığı katman | Bu projede neden kullanıyoruz? |
|---|---|---|
| **TypeScript** | Frontend · tarayıcı | Fotoğraf yükleme, girdi kontrolü, API isteği, ilerleme ve hata mesajları gibi arayüz davranışlarını yazarız. Seçili aracı, kaydırıcı değerlerini ve geri alma geçmişini burada tutarız. |
| **Three.js** | Frontend · 3B editör | Dokulu kafayı çizer, döndürme ve yakınlaştırmayı sağlar. Yazdığımız burun düzenleme kurallarını modelin geometrisine uygular ve öncesi/sonrası görüntülerini aynı kamera açısından gösteririz. |
| **Python** | Backend · fotoğraf ve geometri işleme | Fotoğrafları modelin beklediği biçime getiririz. Tahmin edilen geometriyi düzenlemeye hazırlar, fotoğraflardan ten dokusunu oluşturur ve modeli dışa aktarırız. |
| **FastAPI** | Backend · HTTP API | Tarayıcıdan gelen üç fotoğrafı tek istekte kabul eder, doğrular ve Python’daki üretim işlevini çağırır. Sonucu veya anlaşılır bir hata yanıtını frontend’e iletir. |
| **PyTorch** | Backend · yapay zekâ | Seçeceğimiz PyTorch tabanlı hazır modelin ağırlıklarını yükler ve üç fotoğraf üzerinde **çıkarım** yapar. Çıkarım, modelin eğitimde öğrendiklerini yeni bir kişiye uygulamasıdır. |
| **NVIDIA RTX 4060 · 8 GB** | Yerel bilgisayar · GPU | PyTorch’un hesaplamalarını CUDA üzerinden hızlandırır. Mobil kullanımda da 3B kafa üretimi bu bilgisayarda çalışır. Telefon fotoğraf gönderme, görüntüleme ve etkileşimi üstlenir. |

## Üç fotoğraftan düzenlenebilir modele

1. **Uygulama başlarken** backend model ağırlıklarını bir kez GPU’ya yükler. Böylece sonraki kullanıcılar için ağırlıklar hazırdır.
2. **Kullanıcı fotoğrafları seçtiğinde** frontend üç açının tamamlandığını kontrol eder ve fotoğrafları yerel API’ye gönderir. Örnek bir uç nokta `POST /reconstructions` olabilir. Yüzün görünürlüğü, poz ve bulanıklık kontrolleri kullanıcıya hangi fotoğrafı yeniden çekmesi gerektiğini bildirir.
3. **Backend kafayı üretirken** Python fotoğrafları hizalar ve seçilen modelin girdi boyutuna getirir. PyTorch modeli çalıştırır. Modelin çıktısı yönteme göre değişebilir. Örneğin yüzey yönleri veya derinlik üreten bir model kullanılırsa 3B yüzeyi oluşturma adımı backend’de tamamlanır. Kullanılacak hazır model henüz seçilmedi.
4. **Backend modeli düzenlemeye hazırlarken** kişiye özgü geometriyi ortak bir kafa şablonuna uyarlar. Böylece burun ucu, sırtı ve kanatları her kişide aynı nokta gruplarıyla bulunabilir. Üç fotoğraftan görünür bölgelerin ten dokusu alınır. Geometri ve doku birlikte **GLB** dosyasına yazılır.
5. **Frontend GLB’yi aldığında** Three.js modeli açar. Orijinal geometri karşılaştırma ve sıfırlama için saklanır. Düzenlenen kopya, kaydırıcı değerlerine göre tarayıcıda güncellenir.

## Kaydırıcıyı oynatınca ne olur?

Örneğin kullanıcı **burun ucu çıkıklığını +2 mm** seçer. TypeScript seçilen değeri okur. Ekibin yazdığı düzenleme kodu, modelin ölçeğini kullanarak burun ucundaki noktaları ileri taşır. Hareketin etkisi komşu noktalara doğru azalır, yanaklar ve dudaklar yerinde kalır. Three.js güncellenen yüzeyi hemen çizer. Bu işlem için yeni API çağrısı veya model çıkarımı gerekmez.

Altı temel araç **burun sırtı kemeri, burun ucu çıkıklığı, burun ucu kalkıklığı, burun ucu genişliği, kanat tabanı genişliği ve burun sırtı genişliğidir**. Her aracın etki bölgesini, hareket yönünü ve mm ya da derece hesabını ekip tanımlar. Milimetre kullanan araçlar için model ölçeği doğrulanır. Dışa aktarımda düzenlenmemiş dokulu model GLB olarak, uygulanan değişiklikler ayrı bir JSON dosyası olarak verilir.

## Yarışmada hız ve yerel çalışma

- **Hız ölçümü** fotoğraflar yüklendiğinde başlar ve dokulu kafa ekranda düzenlenebilir hâle geldiğinde biter. En yüksek hız bonusu için hedef **60 saniyenin altıdır**. RTX 4060 üzerindeki gerçek süre, seçilen model ve hazır uygulamayla ölçülecektir.
- **Veri akışı** takımın cihazlarında kalır. Telefon kullanılırsa fotoğraflar yerel ağ üzerinden bilgisayara gönderilir. Yarışma gönüllülerinin fotoğrafları ve üretilen yüz modelleri etkinlik sonunda silinir.

Dayanak: *Hackathon 3D Burun Yarışma Raporu*, §4–6 (girdiler, çıktılar ve araçlar), §8 (teknik yaklaşım), §9.4 (hız bonusu) ve §10 (teslim ve veri kuralları).

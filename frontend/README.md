# 3B Burun Simülasyonu — Frontend

TypeScript + Three.js + Vite + Tailwind. Ekranlar `html_istedigim_ekranlar/` içindeki tasarımla aynıdır.

## Çalıştırma

```bash
npm install
cp .env.example .env      # gerekirse değerleri düzenleyin
npm run dev               # http://localhost:5173
npm run build             # tip kontrolü + üretim derlemesi
npm test                  # birim testleri (Vitest)
```

Telefondan test için bilgisayar ile telefon aynı ağda olmalı. Vite `host: true` ile açılır; telefonda
`http://<bilgisayar-ip>:5173` adresine girin. `/api` istekleri Vite üzerinden FastAPI'ye aktarılır,
bu yüzden CORS gerekmez.

## Ortam değişkenleri

| Değişken | Açıklama |
| --- | --- |
| `API_PROXY_TARGET` | FastAPI adresi (varsayılan `http://127.0.0.1:8000`) |
| `VITE_API_BASE_URL` | İstemcinin kullandığı API öneki (varsayılan `/api`) |
| `VITE_NOSE_RIG_URL` | İsteğe bağlı farklı rig dosyası; boşsa nose-editor paketindeki rig kullanılır |
| `VITE_ENABLE_VIDEO` | Backend video desteklediğinde `true` yapılır; yoksa video alanı gizlidir |
| `VITE_SAMPLE_PHOTOS_BASE` | "Örnek fotoğrafları doldur" için `front.jpg`, `right_45.jpg`, `left_45.jpg` klasörü |

## API

Model her zaman `../backend/api` içindeki FastAPI sunucusundan gelir (`POST /reconstructions`).
Önce API'yi (repo kökünden), sonra bu sunucuyu başlatın:

```powershell
cd ..; .venv\Scripts\python -m backend.api   # http://127.0.0.1:8000
cd frontend; npm run dev                      # /api istekleri API'ye aktarılır
```

API kapalıysa "Sunucuya ulaşılamadı" hatası gösterilir. Kurulum için `backend/api/README.md`.

Sunucuda gerçek üretim hattı (VGGT-Ω + FLAME) kurulu değilse API örnek kişinin modelini döndürür
(`X-Pipeline: sample`); editör bunu "Örnek model gösteriliyor" uyarısıyla açıkça belirtir.

Windows Git Bash'te `/` ile başlayan değerleri komut satırında verirken yol dönüşümünü kapatın
(`MSYS_NO_PATHCONV=1`). Değerleri `.env` dosyasına yazmak bu sorunu yaşatmaz.

## Kamerayla çek (yönlendirmeli çekim)

"Kamerayla çek" ayrı bir sayfa açar (`#/camera`; popup değil, tarayıcının geri tuşu da çıkar).
Ön kamera açılır ve kişi sırayla ön → sağ çapraz → sol çapraz → sol profil → sağ profil → alt açı
(çene altı) pozlarına yönlendirilir. Doğru açıda kısa bir süre sabit kalınınca kare kendiliğinden
çekilir. Kareler, elle seçilen dosyalarla aynı alanlara (`front`, `right_45`, `left_45`, `left_90`,
`right_90`, `base`) ve aynı yoldan (`captureActions.selectFile`) yazılır. Model kendiliğinden
oluşturulmaz.

- Sayfa düzeni: talimat üstte, harf harf yazılarak gelir (`shared/components/Typewriter.ts`; ekran
  okuyucuya metnin tamamı ayrı bir `aria-live` bölgesinden okunur). Çekilen kareler görüntünün
  yanında, menüsüz, alt alta dizilir; telefonda görüntünün sağ kenarında küçük bir sütundur.
- Yüz ağı (`pages/camera/meshOverlay.ts`) bir anda çıkmaz: burun ucundan başlayıp yüzün kenarlarına
  doğru ~1,7 sn'de yayılarak çizilir, ardından belirli aralıklarla yüzü yukarıdan aşağı tarayan bir
  ışık geçer. Aşama değişince çizim baştan başlar. "Hareketi azalt" ayarında animasyon yoktur.
- İlk üç açı zorunludur. Profiller ve alt açı isteğe bağlıdır; "Bu açıyı atla" ile geçilir, yandaki
  boş kareye dokunarak yeniden eklenir.
- Yalnızca eksik açılar çekilir. Ön dosyadan geldiyse kamera önce düz bakışı ölçer, ön fotoğrafa
  dokunmaz. Zorunlu üç alan doluysa hangi açıların çekileceği sorulur; eksik ek açılar önceden
  seçili gelir. Kartlardaki "Yeniden çek" yalnızca o açıyı değiştirir.
- Çekimler sayfadan çıkılana kadar geçicidir: "Çekimleri kullan" yalnızca bu oturumda çekilenleri
  alanlara yazar, "İptal", Esc ya da geri tuşu hiçbir şeyi değiştirmez. Kamerayla eklenen ek açılar
  yükleme ekranındaki "İsteğe bağlı açılar" bölümünde görünür.
- Eski mobil kartlardaki "Fotoğraf çek" (telefonun kendi kamera uygulaması, arka kamera) yeni
  tasarımda yoktur; telefonda da dosya seçimi galeriden ya da sistem seçicisinden yapılır.

### Gözlük ve alın kuralı

Fotoğraflar gözlüksüz ve alın açık olmalıdır. İkisi de cihazda denetlenir; görüntü hiçbir yere
gönderilmez.

- **Canlı çekimde engeldir.** Gözlük ya da alnı kapatan saç / şapka görülürse çekim durur, kapatan
  nesnenin üstüne kırmızı, yanıp sönen bir ağ çizilir ve talimat uyarıya döner ("Gözlüğünüzü
  çıkarın", "Alnınızı açın", "Şapkanızı çıkarın"). Nesne kaldırılınca uyarı kapanır ve çekim
  kendiliğinden sürer. Gözlük her aşamada, alın ön, düz bakış ve çapraz aşamalarında denetlenir
  (profilde ve alt açıda alın görünmez).
- **Dosyada uyarıdır, engel değildir.** Seçilen fotoğrafta gözlük ya da kapalı alın görülürse kart
  turuncu çerçeve ve "Gözlük algılandı" / "Alın kapalı" notu alır; "3B modeli oluştur" yine
  etkindir. Fotoğraf yüklenince denetim arka planda çalışır (`services/camera/photoCheck.ts`); bu
  yüzden bölütleme ve yüz modeli artık dosya seçilince de yüklenir.

Yöntem (`services/camera/occlusion.ts`): MediaPipe Image Segmenter (selfie multiclass) her pikseli
arka plan / saç / ten / yüz / giysi / aksesuar olarak etiketler. Bölgeler yüz noktalarından kurulur,
böylece baş dönünce yüzle birlikte döner.

- Gözlük: göz köşelerine hizalı kutudaki aksesuar piksellerinin payı ≥ 0,012. Aksesuar sınıfı içinden
  alın şeridine bağlanan parçalar (şapka siperi, bant) gözlük sayılmaz.
- Alın: kaşların biraz üstünden saç çizgisinin biraz altına uzanan şeritte saç + giysi + aksesuar
  payı ≥ 0,15. Saç ağırlıktaysa "saç", değilse "nesne" (şapka, bant) denir.
- Titreme önleme: bir sorun 350 ms sürünce açılır, 600 ms görülmeyince kapanır. Yüz görünmezken
  son durum korunur.
- Ölçüm (açık lisanslı portreler ve 3B model görüntüleri): gözlüklü portrelerde gözlük payı
  0,034–0,049, gözlüksüzlerde 0; perçem ve şapkada alın payı 0,34–0,82, açık alında en çok 0,02.
- Sınırlar: çerçevesiz ya da çok ince çerçeveli gözlükte bölütleme seyrek kalabilir; çok küçük
  yüzlerde (uzak çekim) denetim güvenilir değildir. Bölütleme modeli yüklenemezse kamera yine
  çalışır, kurallar atlanır ve konsola hata yazılır. Dosyada yüz bulunamazsa uyarı verilmez.

**Eşikler** tek yerde: `src/services/camera/captureConfig.ts`. Özet: ön ±8°; çaprazlar nötr bakışa
göre 35–55°, 500 ms bekleme; alt açı nötre göre 28–50° yukarı (sapma ≤12°); eğiklik, hız, netlik,
analiz hızı ~12/sn, uzun kenar 640 px.

**Profil nasıl algılanır:** Face Landmarker tam profili ölçemez. 3B modelle yapılan ölçümde gerçek
45° dönüş ~41°, 60° ~50° okunuyor; ~65–70°'den sonra yüz takipten çıkıyor. Bu yüzden profil şöyle
çekilir: ölçülen dönüş 45°'yi geçer (yüz görüntü kenarında değilken), ardından 1,5 sn içinde yüz
takipten çıkar ve görüntü 700 ms sabit kalır (ardışık küçük karelerin ortalama gri farkı ≤ 3).
Yüz hâlâ izleniyorsa ölçülen 60° de kabul edilir. Yüz kenara kayarak kaybolursa kurulum bozulur
(kadrajdan çıkan yüz profil sayılmaz); yüz 8 sn'den uzun görünmezse kişiden yeniden dönmesi istenir. Alt açıda da ölçüm
~41°'de doyuma ulaşır; eşik bu yüzden 28° ile başlar.

**API sözleşmesi:** `base` (alt açı) isteğe bağlı yeni bir form alanıdır; `contracts.ts` ve
`backend/api/contracts.py` buna göre genişletildi (geriye uyumlu: alan yoksa istek eskisi gibi).
Takım sözleşme belgesi henüz güncellenmedi; ekip onayı bekliyor.

**Yüz takibi:** MediaPipe Face Landmarker, tarayıcıda VIDEO kipinde çalışır; baş açısı yüz dönüşüm
matrisinden hesaplanır (`headPose.ts`). Analiz küçültülmüş kopyada yapılır, kaydedilen kare aynı
anın özgün çözünürlüklü, çizimsiz JPEG'idir.

| Bileşen | Sürüm | Kaynak | Lisans |
| --- | --- | --- | --- |
| `@mediapipe/tasks-vision` (JS + WASM) | 0.10.35 | npm | Apache-2.0 |
| `face_landmarker.task` (BlazeFace + Face Mesh V2 + blendshape) | float16, sürüm 1 | `storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task` | Apache-2.0 |
| `selfie_multiclass_256x256.tflite` (Image Segmenter, 6 sınıf) | float32, sürüm 1 | `storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite` | Apache-2.0 |

Model dosyası `public/mediapipe/face_landmarker.task` içindedir (3 758 596 bayt, SHA-256
`64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`); bölütleme modeli
`public/mediapipe/selfie_multiclass_256x256.tflite` içindedir (16 371 837 bayt, SHA-256
`c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0`). WASM dosyaları kopyalanmaz:
`vite.config.ts` içindeki `eha-mediapipe-wasm` eklentisi onları geliştirmede doğrudan
`node_modules/@mediapipe/tasks-vision/wasm` klasöründen sunar, derlemede `dist/mediapipe/wasm/` altına
yazar. Hiçbir dosya CDN'den inmez; çevrimdışı demoda çalışır. Kitaplık, modeller ve WASM yalnızca
"Kamerayla çek" açılınca ya da bir fotoğraf seçilince (gözlük / alın denetimi) yüklenir.

**Telefonda:** tarayıcılar kamerayı yalnızca güvenli bağlantıda (HTTPS ya da `localhost`) açar.
`http://<bilgisayar-ip>:5173` üzerinden açılan kamera sayfası "Güvenli bağlantı gerekli" der ve
"Dosyadan devam et" ile dosya seçimine döner. Telefonda kamerayla çekim için sayfayı HTTPS ile
sunun (ör. `@vitejs/plugin-basic-ssl` ya da bir HTTPS tüneli).

**ngrok ile:** `npm run dev` çalışırken ikinci bir terminalde `ngrok http 5173` çalıştırın ve
verilen `https://…ngrok-free.app` adresini telefonda açın. API istekleri aynı adresin `/api`
yolundan Vite vekiline gider; FastAPI için ayrı tünel ya da CORS ayarı gerekmez
(`VITE_API_BASE_URL=/api` kalmalı). ngrok alan adları `vite.config.ts` içinde izinlidir; kendi alan
adınız için `DEV_ALLOWED_HOSTS` kullanın. Ücretsiz planda ilk açılışta ngrok'un uyarı sayfası
çıkar; "Visit Site" ile geçilir.

Birim testleri: `npm test` (Vitest; poz ayrıştırma, çekim kapısı (profil ve alt açı dahil), plan, kırpma dönüşümü, netlik, yüz kabartması, gözlük / alın ölçümü ve uyarı boyaması, engellerin çekimi durdurması).

## Alperen'in modülü

Burun deformasyonu Alperen'in bağımsız paketinden gelir: `../nose-editor/src/nose`. Dosyalar
kopyalanmaz; Vite ve TypeScript `@nose-editor/*` takma adıyla doğrudan o klasörü okur.
Uygulama kodu modüle yalnızca `src/nose/` sınırından erişir:

- `createNoseEditor` / `applyNoseParameters`: kaydırıcı değerlerinden yeni köşe konumları
- `editor.computeNormals`: öncesi ve sonrası aynı, dikişte kesintisiz normaller
- `TOOL_SPECS`, `ZERO_PARAMETERS`: kaydırıcıların tek kaynağı
- `isNearKnownLimit`: ölçülmüş bilinen sınırda düzenleyicide hafif bir uyarı gösterir
- `nose_rig_v1.json`: paketten uygulamaya gömülür

Düzenleme ekranında bir kaydırıcı değişince o aracın rig bölgesi (`regions[araç]` ağırlıkları,
`render_to_template` ile render köşelerine taşınır) modelin üstünde kırmızı bir ağ olarak iki kez
yanıp söner (`src/three/RegionHighlight.ts`). Sürükleme sürerken ağ sabit kalır; geri al ve
"tümünü sıfırla" değişen bütün bölgeleri gösterir. Hareket azaltma açıksa ağ yanıp sönmez, kısa
bir süre görünüp kaybolur. Araç seçmek ya da değer değiştirmek kamerayı döndürmez; `TOOL_SPECS`
içindeki `defaultView` yalnızca ilk açılış görünümü için kullanılır.

`public/samples/` içindeki dosyalar git'e girmez. Kişisel fotoğraf buraya konabilir.

## Klasörler

- `src/core`: bileşen sistemi, store, router, ErrorManager, toast, modal, breakpoint
- `src/state`: uygulama durumu, seçiciler, eylemler, kamera veri yolu
- `src/services`: API istemcisi, yeniden oluşturma akışı, medya hazırlama, dışa aktarma; `camera/` yönlendirmeli kamera çekimi
- `src/model`, `src/three`: GLB oturumu, Three.js görüntüleyici
- `src/shared`: ortak bileşenler (ekranın başındaki akış adım çubuğu `FlowStepper`, ortam arka planı, tarama animasyonu, açı seçici, yakınlaştırma, kaydırıcılar)
- `src/pages`: upload, processing, editor, compare, export

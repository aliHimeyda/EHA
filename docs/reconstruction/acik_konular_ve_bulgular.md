# Emirhan modülü · açık konular ve araştırma bulguları

> Not: `samples/`, `out/` ve `yedekler/` yolları geliştiricinin yerel makinesindedir. Fotoğraflar ve çıktılar
> kişisel veri olduğu için repoya eklenmedi; sayılar bu yerel denemelerden ölçülmüştür.

Kaynak: 05.12.2026 denemeleri. `samples/kisi1` (internetten kolaj), `samples/kisi2` (5 selfie, gözlüklü),
`samples/kisi3` (web kamerası, gözlüksüz). Çıktılar `out/<kisi>/`.

Durum etiketleri: **ölçüldü** (bizim deneyle sayı var) · **kaynak** (literatür/forum, bizde denenmedi) ·
**uygulanmadı** (kod servise eklenmedi).

## v2 düzeltmeleri (05.12.2026, uygulandı + test edildi)

Önceki sürümün yedeği: `../yedekler/2026-12-05_v1_sim3_oncesi/` (kod + çıktılar, model parmak izleri).

| Değişiklik | Ayar (`config.py`) | Sonuç (ölçüldü) |
|---|---|---|
| Görünümler Sim(3) ile hizalanır; profil komşu 45° görünüme oturtulur; ölçek ±%35 / dönüş 25° / kazanç yoksa reddedilir | `view_alignment="sim3"` | Ortalama fark: kisi3 %9.0→%1.7, kisi1 %9.8→%3.0, kisi2 %6.0→%4.8 |
| Profilde yüz maskesine segmentasyonun yüz cildi eklenir | `profile_mask_from_segmentation=True` | kisi1 yeniden çalışıyor (profil maskesi %2.4→%14.4) |
| Gözlük (aksesuar) pikselleri yüz maskesinden çıkarılır, model girdisi değişmez | `exclude_accessories_from_face=True` | kisi2 ön yüz maskesinin ~%4.5'i çıkarıldı |

- Hizalama sonucu her görünüm için `diagnostics.per_view[slot]["alignment"]` içinde (referans, ölçek, dönüş, önce/sonra fark, durum).
- Koruma gerçek veride işe yaradı: önden hizalamada kisi1/kisi2 profili ~110° döndürülmek istendi, reddedildi.
- 28 birim + GPU testi geçti. kisi3 360° görüntüsünde üstten görünümler tek bantta birleşiyor (gözle kontrol).
- **Kalan**: kisi2 `right_90` (selfie, segmentasyon yedeği) hâlâ %14.2. Profil derinliğinin kendisi tutarsız
  görünüyor; hizalama bunu çözmüyor. Milimetre doğruluğu hâlâ ölçülmedi.
- Aynalama ve WebP sunucu tarafında değişmedi: ikisi de istemci (Ali) kararı.

### kisi4 (gözlüklü, profiller farklı cihaz/ortam) · v1 ve v2 karşılaştırması
- Çıktılar: `out/kisi4_v1/`, `out/kisi4_v2/` (ve hatalı koruma ile `out/kisi4_v2_koruma_oncesi/`).
- 45° görünümler: v1 %1.1 → v2 %0.69. Profiller: iki sürümde de %13–15; üstten "V" (profiller kanat gibi açılıyor).
- Profil kök nedeni: profiller farklı cihaz/ortamda çekilmiş (768x1024, biri sınıf arka planlı); model odağı 1029–1077 px
  (önde 1848), yüz güveni ~1.07 (önde 8.2), MediaPipe iki profilde de bulamadı → segmentasyon yedeği.
- Bulunan hata ve düzeltme: profil hizalaması komşu 45°e göre iyileşip ön yüze göre kötüleşebiliyordu
  (sağ profil %14.8 → %17.9). Koruma artık ön yüze göre farkın büyümesine de izin vermiyor; iki profil reddedildi.
  kisi1–3 sonuçları değişmedi. 29 test.

## v3: nokta bulutu füzyonu ve yüzey (05.12.2026, uygulandı + test edildi)

Yedekler: v1 `../yedekler/2026-12-05_v1_sim3_oncesi/`, v2 `../yedekler/2026-12-05_v2_sim3/`.
Servis ve sözleşme çıktısı (`VggtBundle`) v2 ile aynı; v3 yalnız 360° çıktıyı üreten yeni `backend/reconstruction/fusion.py`.

Adımlar: kenar temizleme (baş maskesi sınırı 2 px, %2 derinlik sıçraması, 80°'den sığ bakış) → renk eşitleme
(ön → 45° → 90°) → her %2 çap hücresinde skoru (güven x bakış açısı) en yüksek görünüm kalır → aykırı nokta
temizliği → Poisson yüzey (derinlik 8, Open3D 0.19).

| Set | Yüzey kalınlığı v2 | v3 | Mesh üçgen | Füzyon süresi |
|---|---|---|---|---|
| kisi1 | %0.381 | %0.260 | 294k | 5.9 sn |
| kisi2 | %0.285 | %0.137 | 294k | 4.2 sn |
| kisi3 | %0.332 | %0.189 | 288k | 3.7 sn |
| kisi4 | %0.228 | %0.137 | 289k | 5.4 sn |

- Kalınlık: 20 komşu noktanın en ince doğrultudaki std'si (medyan), ön yüz çapına oran. Küçük = tek ince yüzey.
- Poisson derinliği 9 → 8: kisi3 açık kenar oranı %1.5 → %0.2, süre 20 → 4.5 sn.
- Gözle (kisi3): ön yüz kapalı ve deliksiz, yandan burun profili net. Saç ve kulak çevresi pürüzlü.
- Sınır: kisi4 profilleri farklı cihazdan; yandan çift burun katmanı ve üstten V hâlâ var (görünümler arası
  fark %13–15, füzyon bunu çözmez).
- Çıktılar `out/kisiN_v3/` (head_360.html "Noktalar / Yüzey / Gölgeli yüzey", head_mesh.ply, fusion_stats.json).
- Testler: 6 yeni füzyon testi, toplam 35 (34 birim + GPU).
- Yapılmadı: siluetle oyma (visual hull), fotoğraf alt kümeleriyle model çalıştırma, milimetre ölçeği.

## Özet tablo

| # | Konu | Kök neden (en güçlü aday) | Ne denendi | Önerilen adım |
|---|------|---------------------------|------------|---------------|
| 1 | Katmanlı yüzey / V şekli | Görünüm başına bağımsız odak + derinlik ölçeği | Ortak odak, Sim(3), kırpma kipleri | Sim(3) hizalamayı varsayılan yap |
| 2 | Gözlük | Çok görünüm tutarlılığını bozuyor | — | Çekim talimatı: gözlüğü çıkar |
| 3 | Aynalama | iPhone ön kamera ayarı yalnız kayıtlı dosyayı etkiler | — | İstemci tarafında kural (Ali) |
| 4 | WebP | Sözleşme yalnız JPEG/PNG | — | İstemci çevirsin (sözleşmeye uygun) |
| 5 | Eşikler | 3 sette denendi, kalibre değil | kisi1'de yeni regresyon | Eşik kalibrasyonu |

## 1. Görünümler tek yüzeyde birleşmiyor (V şekli, hayalet katmanlar)

**Ölçüldü** (`scripts/check_view_consistency.py`, ölçüt: ön yüz noktaları diğer görünüme izdüşürülür,
aynı pikseldeki noktayla 3B fark, baş çapına oranla %).

| Set | Odak yayılımı (orijinal px) | Ham | Ortak odak | Sim(3) | Ortak odak + Sim(3) |
|-----|-----------------------------|-----|------------|--------|---------------------|
| kisi3 (head) | 1163–1604, ±%16 | 8.2 | 8.1 | **1.7** | 1.8 |
| kisi3 (shared_center) | ±%7 | 6.3 | — | 2.2 | — |
| kisi2 (head) | 951–1827, ±%30 | 5.5 | 7.8 | **2.1** | 2.7 |

- Aynı kamera olmasına rağmen VGGT-Ω her görünüme ayrı odak veriyor. Hata en çok odağı yanlış tahmin edilen
  görünümde (kisi3 sağ görünümler, kisi2 right_90: ham %15.3).
- **Ortak odak tek başına işe yaramıyor**, kisi2'de kötüleştiriyor (right_90 %24.4). Sebep: yüzlerde odak ile
  uzaklık birbirinin yerine geçebiliyor; odak düzeltilse de derinlik ölçeği ve poz hatası kalıyor.
- **Sim(3) hizalama (Umeyama, kırpılmış en küçük kareler) en etkili düzeltme**: ortalama fark ~%2'ye iniyor.
  Kalan en kötü görünüm iki sette de `right_90` (%4.7–5.3). Tam profil ön yüzle az örtüşüyor.
- `shared_center` kırpma odak yayılımını azaltıyor ama yüz güvenini düşürüyor (ön 20.9 → 5.0) ve kisi3
  right_90 açısını bozuyor (108.9°). `full` kipte yüz çok küçük kalıyor (INSUFFICIENT_GEOMETRY).
  Karar: `crop_mode="head"` kalsın.
- `background=keep` → kamera açısı 8° altında: sabit arka plan VGGT'yi kilitliyor, beyazlatma gerekli.
- **Kaynak**: VGGT-Ω ana noktayı görüntü merkezinde varsayıyor ([arXiv 2605.15195](https://arxiv.org/html/2605.15195v1)).
  Yüzlerde odak–uzaklık belirsizliği bilinen sorun ([DisCO](https://arxiv.org/pdf/2302.12253));
  yanlış odak burnu küçük gösterebiliyor ([arXiv 2603.04958](https://arxiv.org/html/2603.04958v1)).
  Aynı kameradan çekimlerde ortak iç parametre kullanmak standart çözüm ([openMVG](https://github.com/openMVG/openmvg-rs/issues/1)).
- **Uygulanmadı**: `backend/reconstruction/alignment.py` içindeki `register_to_front` servise ve görüntüleyiciye bağlı değil.
- Milimetre doğruluğu hâlâ ölçülmedi; ölçek referansı yok.

## 2. Gözlük
- Gözlem (kisi2): önden çerçeve noktaları dağınık, burun sırtı çevresi bozuk.
- **Kaynak**: VGGTFace gözlüğün çok görünüm tutarlılığını bozduğunu söylüyor; camları segmente edip dışarıda bırakıyor
  ([arXiv 2511.20366](https://arxiv.org/html/2511.20366)). Gözlük segmentasyonu eski bir yaklaşım
  ([Maninchedda, CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Maninchedda_Fast_3D_Reconstruction_CVPR_2017_paper.pdf)).
- Bizim segmenter'da gözlük ayrı sınıf değil (sınıf 5 "accessories" saklanıyor).
- Öneri: kısa vadede çekim talimatına "gözlüğü çıkarın" (Ali'nin arayüzü). Aynı kişiyle gözlüklü/gözlüksüz
  karşılaştırma henüz yapılmadı.

## 3. Aynalama (sağ/sol)
- **Kaynak**: iPhone "Ön Kamerayı Aynala" ayarı yalnız kaydedilen dosyayı etkiliyor; varsayılanı büyük olasılıkla kapalı
  ([Apple Discussions](https://discussions.apple.com/thread/256008902)). Android üreticiye göre değişiyor.
- Servis yaw işaretiyle yanlış yönü yakalıyor (WRONG_VIEW, aynalama ipucu mesajıyla) ama dosyanın aynalı olup
  olmadığını tek fotoğraftan bilemez.
- Öneri: istemci önizlemeyi aynalı gösterse bile yüklenen dosyayı aynalamasın; Ali ile netleştir.
- kisi1 etiketleri sözleşmenin tersiydi (izleyici yönü), elle düzeltildi.

## 4. WebP girdisi
- Sözleşme yalnız JPEG/PNG; istemcinin çevirmesine izin veriyor. Sunucu WebP'yi bilerek reddediyor (UNSUPPORTED_INPUT).
- Öneri: çeviri Ali'nin istemcisinde. Sunucuda kabul edilecekse sözleşme sürümü değişmeli (ekip kararı).

## 5. Profil yedeği ve eşikler
- MediaPipe ~45–73° yaw üstünde zayıflıyor ([arXiv 2507.18248](https://arxiv.org/html/2507.18248v1));
  segmentasyon yedeği bu yüzden var, profilde 7 nokta geçersiz.
- **Ölçüldü, regresyon**: baş segmentasyonu kırpmasına geçtikten sonra `kisi1` (düşük çözünürlüklü kolaj)
  right_90'da yüz maskesi %2.4 kaldı, eşik %3 → INSUFFICIENT_GEOMETRY. Eski yüz kutusu kırpmasında %3.6 idi.
  Profilde MediaPipe yüz ovali dar; eşik profil için ayrı olmalı veya profil maskesi segmentasyondan alınmalı.
- Yaw aralıkları, netlik eşiği (25), kamera açısı eşiği (8°), yüz maskesi eşiği (%3) kalibre edilmedi.
- Aynalama yedeği ve profil tutarlılık kontrolü için gerçek fotoğrafla birim testi yok.

## kisi5 (gözlüksüz, 5 fotoğraf aynı cihaz/çözünürlük, sağ profil sınıf ortamında) · v1 / v2 / v3

| Ölçüt | v1 | v2 | v3 |
|---|---|---|---|
| Ortalama görünümler arası fark | %8.4 | %2.7 | %2.7 (v2 hizalaması) |
| Sağ profil farkı | %21.4 | %5.1 | %5.1 |
| Sol profil farkı | %10.4 | %4.6 | %4.6 |
| Yerel yüzey kalınlığı | %0.22 | %0.27 | %0.15 |
| Çıktı | nokta | nokta | nokta + 294k üçgen yüzey |

- v2'de kalınlık artışı beklenen: v1'de katmanlar birbirinden uzak olduğu için yerel ölçüte girmiyordu;
  v2 onları yaklaştırınca yan yana iki katman olarak sayılıyor, v3 bunları tek katmana indiriyor.
- Gözle: v3 yüzeyi kapalı; yandan burun çıkıntısı fotoğraftakinden daha basık görünüyor (ölçülmedi).
- Çıktılar: `out/kisi5_v1/`, `out/kisi5_v2/`, `out/kisi5_v3/`.

# Burun deformasyon modülü · tasarım notu (yöntem notunun ilk taslağı)

Sahibi: Alperen · Kapsam: `nose_rig_v1.json` ve TypeScript deformasyon modülü · Dayanak: Entegrasyon Sözleşmesi v1 + ekip onaylı ekler.
Bu belge simülasyonun geometrik tanımıdır; **cerrahi sonuç tahmini değildir.**

Rig sürümü: `build_rig.py 0.2` · Şablon SHA-256 `e75a0990…7623` · Modül: `nose-editor/src/nose`. Python araçları: `tools/nose_rig`.

### Alınan kararlar (Alperen onaylı)

| # | Karar | Uygulama |
|---|---|---|
| 1 | Bilinen sınır kabul edilir ve belgelenir; arayüze isteğe bağlı uyarı yardımcısı verilir | `isNearKnownLimit(p)` = `−tip_projection + tip_rotation/2 > 10`. Geometriyi değiştirmez, sözleşmeyi bozmaz. Test aynı fonksiyonu kullanır |
| 2 | Yeni kemer alanı (çarpım biçimi, 93 köşe) kabul | Rig 0.2 Ali ve Hüsna'ya bu sürümle verilir |
| 3 | Repoya küçük fixture girer, tam matris yerelde kalır | `nose-editor/test/fixtures/flame2023_open_template` (~230 KB, CC BY 4.0, `ATTRIBUTION.md`); FLAME'siz makinede testler bununla çalışır |
| 4 | Testte iki bilinçli istisna | (a) bilinen sınırın içi, (b) başlangıçta < 1° dejenere üçgen. Dışındaki her şey zorunlu eşiklere bağlı |

## 1. Ortak çerçeve

- Baş uzayı: sağ elli, +X kişinin solu, +Y yukarı, +Z ileri, metre, simetri düzlemi x = 0 (sözleşme §4).
- Girdi: `mm → value/1000 m`, `deg → value·π/180 rad`. Altı değerin tamamı zorunlu; fazladan anahtar, eksik anahtar ya da sonlu olmayan değer hata, aralık dışı sonlu değer sınırlanır.
- Hesap **şablon köşesi başına** (Float64), sonuç o kimliğin tüm render kopyalarına aynen eklenir → UV dikişi kopyaları birlikte hareket eder.
- Her `apply` başlangıç geometrisinden hesaplanır. Değeri 0 olan araç atlanır → hepsi sıfırken çıktı başlangıca **bit düzeyinde** eşit.
- Sıra (sözleşme §5): (1) `dorsal_hump, tip_width, alar_base_width, bridge_width` başlangıç yüzeyinde toplanır; (2) `tip_rotation`; (3) `tip_projection`.
- `scale_source = template_estimate` iken mm, modelin kendi ölçeğindeki mm'dir.

## 2. Ağırlık alanları

- Profil: `smootherstep(t) = 6t⁵ − 15t⁴ + 10t³` (C²), `falloff(d; r0, r1) = 1 − smootherstep((d − r0)/(r1 − r0))`. Lipschitz sabiti `1,875/(r1 − r0)`.
- Ağırlık 3B uzayda tanımlı: Öklid mesafesi (nokta / doğru parçası / elipsoid) × koruyucu düzlemler. Eğimi bilindiği için kendi içine geçmeme koşulu hesaplanabilir.
- Şablon x = 0'a göre simetrize edilir (`Ps = (V + R·V[m])/2`), ağırlıklar ayna eşlemesiyle simetrikleştirilir, 6 ondalık, `w < 1e−6` atılır, referans anchor'lar tam 1.
- **Kendi içine geçmeme önermeleri:** öteleme alanı `|a|·Lip(w) < 1` ⇒ birebir; sadece-X alanı `1 + ∂f/∂x > 0` ⇔ birebir; ağırlıklı dönüş yaklaşık `|θ|·r·Lip(w) < 1`.
- **Çapraz-sıfır:** `w_hump(nose_tip)=0`, `w_rot(dorsal_peak)=w_proj(dorsal_peak)=0`, her genişlik aracının ağırlığı diğer iki genişlik aracının anchor'larında 0. Sonuç: genişlikler ve kemer her kombinasyonda tam.

## 3. Anchor'lar (FLAME 2023 Open, sıfır tabanlı kimlik; konumlar simetrize şablonda, mm)

| Anchor | Kimlik | Konum (x, y, z) | Kural |
|---|---:|---|---|
| nose_tip (prn) | 3564 | 0, −10,2, 75,1 | Burun orta çizgisinde en büyük z |
| subnasale | 3556 | 0, −23,2, 59,5 | prn–ls doğrusundan en derin orta çizgi noktası |
| labrale_superius | 3543 | 0, −39,2, 60,3 | Üst dudak orta çizgisinde en büyük z |
| nasion | 3553 | 0, 25,0, 51,6 | Alın referansı (göz merkezi +30 mm) – prn doğrusundan en derin |
| glabella | 3572 | 0, 34,3, 50,3 | nasion +8…+25 mm aralığında en büyük z |
| dorsal_peak | 3548 | 0, 9,4, 63,0 | n–prn doğrusundan öne çıkan iç yerel maksimum; şablonda yok → %45 noktası |
| tip_left / right | 1820 / 2923 | ±9,26, −10,8, 69,5 | prn yüksekliğinde normal açısı 45° olan lobül noktası |
| alar_base_left / right | 2057 / 3092 | ±17,6, −16,5, 47,7 | Kanat (nx > 0,7) köşelerinde en büyük x, eşitlikte en küçük z (ac) |
| alar_crease_left / right | 2057 / 3092 | aynı | Goode oranı için kanat kıvrımı |
| bridge_left / right | 1895 / 2973 | ±3,74, 11,9, 59,4 | dorsal_peak yüksekliğinde normal açısı 40° olan nokta |

Şablon SHA-256: `e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623`. Şablon tam simetrik değil (burunda ayna hatası ≤ 1,4 mm); burun kenar uzunluğu medyan 3,1 mm.

## 4. Araçlar

| Araç | Formül | Ölçüm (tek araç) | Bölge (mm) | Köşe |
|---|---|---|---|---:|
| dorsal_hump | `D = (v/1000)·w·n̂`, `n̂ = (0, u_z, −u_y)`, `u = (prn − n)` YZ birim | `ΔP[dorsal_peak]·n̂` | Çarpım: sırt boyunca (plato ±5, nasion yönüne 17, uca doğru 20) × yana (plato 3, 15'te 0) × derinlik koruyucusu (sırt çizgisinin 8–14 mm gerisinde 0) | 93 |
| tip_projection | `Dz += (v/1000)·w` | `ΔP[nose_tip].z` | prn'den r0 = 3, r1 = 22,5 | 238 |
| tip_rotation | `R_x(−wθ)` etrafında pivot = başlangıç subnasale | (prn − sn) YZ'de işaretli açı; burun–dudak açısı da tam θ artar | tip_projection ile aynı alan | 238 |
| tip_width | `Dx = (Δ/2)·S((x − x_c)/h)·w` | X farkı; her taraf Δ/2 | tip_left–tip_right doğru parçası, r0 = 3, r1 = 18 | 294 |
| alar_base_width | aynı | aynı | iki anchor, r0 = 6, r1 = 22; yanakta \|x\| > h+1'den 8 mm'de 0; dudakta y < y_sn − 10'da 0 | 300 |
| bridge_width | aynı | aynı | dorsal_peak'ten 8 mm yukarı / 4 mm aşağı doğru parçası, r0 = 5, r1 = 17; \|x\| > h+2'den 7 mm'de 0 | 81 |

`S(t) = (15t − 10t³ + 3t⁵)/8` (|t| < 1), `sign(t)` (|t| ≥ 1): C² doygunluk; hiçbir köşe anchor'dan fazla hareket etmez. `x_c`, `h`, `n̂`, pivot her kişide `createNoseEditor` içinde bir kez hesaplanır.

Uç çıkıklığı ve dönüşü **aynı** ağırlık alanını kullanır: ikisi birlikte uçtayken (−4 mm + 15° ≈ 9 mm) toplam eğim sınırı için sönüm uzunluğu ≥ ~17 mm gerekir, dorsal_peak çapraz-sıfırı için r1 < 23 mm.

**Denenip reddedilen varyantlar (ölçümlü, `out/rig_sweep`):** uç alanını yana uzatmak (sx 1,6–2,0) ve dorsal_peak çapraz-sıfırını kaldırıp sönümü 28–30 mm'ye uzatmak ters üçgenleri gideriyor, ama köşe durumlarında burun deliği çevresinde **gerçek kendi içine geçme** (16 durum) getiriyor. Mevcut tasarım hiçbir durumda kendi içine geçme üretmediği için korundu.

**Üretici kontrolleri (`build_rig.py`):** anchor makullüğü (orta çizgi, ayna çiftleri, y sırası, yarı genişlik ve burun uzunluğu aralıkları), çapraz-sıfır, bölgedeki her köşenin karşılıklı ayna eşlemesi (burun maskesinde eşleme %100 karşılıklı ve kenar tutarlı), sol/sağ ağırlıkların birebir eşitliği. Biri bozulursa dosya yazılmaz.

## 5. Doğrulama (TypeScript, `nose-editor/test`)

Kafalar: FLAME şablonu, simetrize şablon, x'te 1,5 mm kaydırılmış şablon, 30 rastgele FLAME kimliği (ilk 100 şekil bileşeni ~N(0,1), ±2,5). Render mesh'i: göz küreleri çıkarılmış, 234 UV-dikişi kopyası (73'ü burunda), karıştırılmış köşe sırası. Kafa başına 128 durum: her araç {min, min/2, max/2, max} (24), 6B aralığın 64 köşesi, 40 rastgele nokta; ayrıca bilinen sınır haritası (25 nokta × 16 kombinasyon). Birim testleri: 22 (sözleşme davranışı, hata kodları, `isNearKnownLimit`).

Çalıştırma modları: FLAME dosyası olan makinede tam matris (33 kafa, 59 test); olmayan makinede repodaki küçük fixture ile (2 kafa, 28 test). İkisi de geçiyor.

| Metrik | Sonuç (33 kafa) |
|---|---|
| Birim doğruluğu (tek araç) | en büyük hata 8,7·10⁻⁶ mm / derece |
| Her tarafın ayrı hareketi (genişlik) | Δ/2 ± < 10⁻⁵ mm |
| Birleşik kullanımda kemer ve genişlikler | en büyük hata 3,4·10⁻⁶ mm |
| Bölge dışı hareket | tam 0 (bit düzeyinde) |
| UV dikişi yer değiştirme farkı | tam 0 |
| Normaller dikişte | tam aynı |
| Sol/sağ simetri (simetrize şablon, bölgedeki **tüm** köşeler, atlanan 0) | tam 0 |
| Tüm sıfır / geçmiş / anahtar sırası | bit düzeyinde aynı |
| Yeni kendi içine geçme (uç değerler + 64 köşe) | 0 |
| Ters üçgen, bilinen sınır dışı (tek araç, 64 köşe, rastgele) | 0 |
| Ters üçgen, dejenere (< 1°) | 1 (`flame_random_12`, başlangıçta açısı 0,0° olan üçgen) |
| Kenar oranı, bilinen sınır dışı **tüm** durumlar | 0,46 – 2,12 (hedef 0,4 – 2,5) |
| Kenar oranı, bilinen sınır içi | en düşük 0,22 |
| `apply` | medyan 0,04 ms, p95 0,05 ms (hedef < 2 ms) |
| `computeNormals` | medyan ~0,7 ms |
| `createNoseEditor` | medyan ~1,1 ms (hedef < 50 ms) |

**Bilinen sınır (ölçülmüş harita, `out/validation/known_limit_map.json`):** `−tip_projection(mm) + tip_rotation(°)/2 > 10` olduğunda (örnek: −4 mm ile ≥ 13°, −3,5 ile ≥ 14°, −3 ile 15°), 33 kafanın 5'inde uç üstü yan duvarında 1–4 üçgenin normali 90°'yi aşıyor ve kenar sıkışması 0,22'ye iniyor; kendi içine geçme yok. Sebep: uç ~9 mm geri-yukarı itilirken uç üstü sıkışıyor. Test bu sınırın dışında tek bir ters üçgene izin vermiyor.

**Görsel kontrol:** `dorsal_hump −4` yeni (geniş, yan duvarları da indiren) alanla eskisinden yumuşak; çapraz-sıfır gereği uç sabit kaldığından, kemersiz şablonda uç lobülü öne çıkık görünür. Gerçek GLB'de kontrol edilecek.

## 6. Reddedilen yöntemler

Morph target (sözleşme kararı, dönüş doğrusal değil) · Laplacian/ARAP (tarayıcıda seyrek çözüm, determinizm ve süre riski) · Bounded biharmonic weights (QP çözücü; ileride çevrimdışı ağırlık iyileştirmesi için aday) · Kompakt RBF (smootherstep ile eşdeğer) · FFD (anchor'da tam mm zor) · köşe normali boyunca itme (yırtılma ve asimetri riski) · "kemeri tıraşla" (−4'ü her kişide garanti etmez).

## 7. Lisanslar

FLAME 2023 Open: CC-BY-4.0 (atıf zorunlu; Li ve ark., SIGGRAPH Asia 2017). FLAME doku verisi kullanılmadı. `FLAME_masks.pkl`: lisans metni yok, FLAME sitesi koşulları; sadece çevrimdışı bölge sınırı için okundu, ürüne girmez. numpy (BSD-3), matplotlib (PSF tabanlı), TypeScript (Apache-2.0), Vitest (MIT): yalnızca geliştirme.

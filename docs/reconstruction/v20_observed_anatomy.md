# V20: gözlenen anatomiyi koruma

API sürümü `v20-underside-observed-7`.

6 Aralık 2026 yerel doğrulaması: 76 ilgili test geçti. İkinci kişinin altı
fotoğrafıyla yeni GPU çıkarımı, gerçek `POST /reconstructions` ve GLB sözleşme
kontrolü başarılı (HTTP 200). Ağırlıklar yüklendikten sonraki istek 24,85 saniye;
VGGT çıkarımı 1,63 saniye, kalan süre hazırlık/yüzey/dışa aktarımdır. İlk model
yüklemesi ayrıca yaklaşık 14 saniyedir. Bu ölçüm başka donanım veya girdiler
için süre garantisi değildir. Alt görünümden 21.253 örnek füzyon seçimine kaldı.
İlk kişinin önbellekli çıkarımıyla kontrol de başarılı; tek taraftaki profil
kötüleştiği için burun adayı geri alındı. Bunlar yeni kişilerde başarı kanıtı
değildir. Görsel incelemede doku dikişleri ve burun altı kusurları sürüyor.

## Düzeltilen nedenler

- API `base` fotoğrafını VGGT'ye göndermiyordu. Artık `reconstruct_extended`
  üzerinden `below` olarak aynı çıkarıma katılır. Beş sözleşme görünümü FLAME
  düzenleme vekiline gider; altı görünüm yoğun yüzey ve fotoğraf dokusunda kalır.
- Profil düzeltmesi `flatten=False` olmasına rağmen ikinci bir yardımcıyla
  burun tabanını düzleştiriyordu. Bu gizli işlem kaldırıldı. V20 ayrıca taban
  germe, uç yuvarlama ve son burun yumuşatmasını kullanmaz.
- Profil adayı, aynı kameralarda aynı satırlar üzerinde iki tarafta da ortalama
  ve yüzde 95 hatasını artırmamalıdır. Eksik kontur veya kötüleşme varsa kaynak
  yüzey geri gelir. Kamera her aday için yeniden uydurulmaz.
- Yan doku seçimi, görünür üçgenin fotoğraftaki piksel alanı ve bakış açısına
  dayanır. Doğrudan önden görülen merkezde göz/dudak/burun işaretlerini farklı
  fotoğraflardan parçalamamak için ön kamera korunur.

## Doğrulamanın anlamı

Profil hatası fotoğraf kontur uyumudur; burun deliklerinin gerçek 3B ölçümü
değildir. Alttan fotoğraf çıkarıma katılsa da Poisson yüzey oluşturma küçük
oyukları kapatabilir. Ek burun deliği oyma işlemi ayrı hizalama kontrolünü
geçmek zorundadır. Bu kontrol başarı görüntüsü elde etmek için gevşetilmez.

GLB'deki FLAME referansı görünmez düzenleme vekilidir. Kişinin görünen yüzü
yoğun VGGT yüzeyidir; FLAME şekliyle değiştirilmez. Arka kafa/ense fotoğrafı
olmayan bölgeler tahmindir. Doku dikişleri, saç ve boyun kusurları açık
kalite sorunlarıdır; bu sürüm fotogerçekçilik kabulünü geçmiş sayılmaz.

## Eğitim ve yeni kişiler

Yerelde çıkarılmış Multiface örnekleri iki kimlik ve kimlik başına bir
referans kare içeriyor. Kamera sayısı kimlik sayısı değildir. Bunlarla ayrı
eğitim/doğrulama/test kimlik kümeleri kurulamaz. Bu değişiklikte ağırlık
eğitimi yapılmadı ve yeni kişilerde genelleme doğrulanmadı.

Veri denetimi:

```powershell
python tools/reconstruction/audit_training_data.py --root <multiface> --output <rapor.json>
```

Eğitimden önce fotoğraf/kalibrasyon/referans ağ eşleşmeleri ve burun altı
kapsaması doğrulanmalı; tüm kare ve kameralar kimlik bazında ayrılmalıdır.
Eğitim kaybı düşmesi yeterli değildir. Sabit, eğitimde görülmemiş kişilerde
burun bölgesinin yüzey/normal hatası, alttan ve profil konturu, doku hizası ve
işlem süresi birlikte ölçülmelidir. Burun deliği iç yüzeyi referansta yoksa
bu bölge için gerçeklik doğrulandı denemez. Üç kimlik yalnız bölme yapılabilme
alt sınırıdır; yeterli eğitim veya genel başarı anlamına gelmez.

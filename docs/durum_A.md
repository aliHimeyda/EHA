# Durum A (06.12.2026) — FLAME'siz görünüm + doku prototipi

Geri dönüş noktası. Git etiketi: `durum-A` (yerel dal `emirhan/v20.2-yolo-flame`, pushlanmadı).

## Uygulamada olan (commit edildi)

| Parça | Dosya | Durum |
|---|---|---|
| Görünen kafa = yalnız V20.2 yüzeyi (FLAME görünmez editör vekili) | `backend/reconstruction/detail_export.py`, `EHA_DISPLAY=direct` | uygulandı, testli, uygulamada görüldü |
| F ayarı: burun dışı hafif Taubin + deri parlaklığı eşitleme | `backend/reconstruction/display_surface.py` | uygulandı, testli |
| Köşe rengi sRGB→linear (soluk renk) | `frontend/src/model/headModelSession.ts` | uygulandı |
| Kemer azaltma sırtı nasion–uç çizgisinin altına indirmez; burun çevresi yer değiştirme yumuşatılır | `frontend/src/model/detailBindings.ts` | uygulandı, birim testli; uygulamada kullanıcı denemesi bekliyor |
| Slider sonrası normaller yalnız burun çevresinde fark olarak güncellenir (alında nokta nokta parlak leke düzeltmesi) | `frontend/src/model/detailBindings.ts` | uygulandı; uygulamada doğrulanmadı |

## Prototipte olan (uygulamaya bağlı değil)

Fotoğraf dokusu (UV, 2048): `tools/prototypes/bake_texture.py`, görüntüleyici `tools/prototypes/viewer_doku.html`.
- Işık/ton F'den (yüzey üzerinde ~3 mm yarıçap), fotoğraftan yalnız ince ayrıntı.
- Fotoğraf yüzeye önden bakmıyorsa F rengine geçer; F'den çok sapan örnek atılır; ters kıvrım üçgenleri komşu renkle boyanır.
- Sık ağ bölgesi (burun/dudak, üçgen < 2 doku pikseli) köşe rengiyle.
- xatlas UV açma 236 k köşede ~4 dk (yavaş; uygulamaya bağlanırsa sorun).

## Açık sorunlar (sonra dönülecek)

1. **Yüzün bir yanında (052213, sağ şakak/yanak) dikey çizgiler**: F'de açık, dokuda koyu iz. Kaynak yüzey: füzyon katmanları o tarafta tam oturmamış, ince oluklar. Kalıcı çözüm füzyon aşamasında.
2. Ağzın çevresinde ince dikdörtgen çerçeve çizgisi (F'de de var): v20.2 sıklaştırılmış bölgenin sınırı.
3. Doku sürümünde iyi tarafın netliği ile sorunlu tarafın temizliği aynı anda tam sağlanamadı.
4. Slider fiziği/ölçüleri (kullanıcı sonra ele alacak).
5. FLAME'siz burun sliderları (ARAP) yapılmadı.

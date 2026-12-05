# 3B Burun Simülasyonu — Frontend

TypeScript + Three.js + Vite + Tailwind. Ekranlar `html_istedigim_ekranlar/` içindeki tasarımla aynıdır.

## Çalıştırma

```bash
npm install
cp .env.example .env      # gerekirse değerleri düzenleyin
npm run dev               # http://localhost:5173
npm run build             # tip kontrolü + üretim derlemesi
```

Telefondan test için bilgisayar ile telefon aynı ağda olmalı. Vite `host: true` ile açılır; telefonda
`http://<bilgisayar-ip>:5173` adresine girin. `/api` istekleri Vite üzerinden FastAPI'ye aktarılır,
bu yüzden CORS gerekmez.

## Ortam değişkenleri

| Değişken | Açıklama |
| --- | --- |
| `API_PROXY_TARGET` | FastAPI adresi (varsayılan `http://127.0.0.1:8000`) |
| `VITE_API_BASE_URL` | İstemcinin kullandığı API öneki (varsayılan `/api`) |
| `VITE_SAMPLE_GLB_URL` | Doluysa API çağrılmaz, bu GLB yüklenir (örnek mod) |
| `VITE_NOSE_RIG_URL` | Burun rig dosyası (varsayılan `/rig/nose_rig_v1.json`) |
| `VITE_ENABLE_VIDEO` | Backend video desteklediğinde `true` yapılır; yoksa video alanı gizlidir |
| `VITE_SAMPLE_PHOTOS_BASE` | "Örnek fotoğrafları doldur" için `front.jpg`, `right_45.jpg`, `left_45.jpg` klasörü |

Windows Git Bash'te `/` ile başlayan değerleri komut satırında verirken yol dönüşümünü kapatın:
`MSYS_NO_PATHCONV=1 VITE_SAMPLE_GLB_URL=/samples/test_head.glb npm run dev`. Değerleri `.env`
dosyasına yazmak bu sorunu yaşatmaz.

## Alperen'in modülü

`src/nose/` sözleşmedeki `createNoseEditor`, `applyNoseParameters`, `TOOL_SPECS` ve
`ZERO_PARAMETERS` için yer tutucudur. Şu an doğrulama yapar ama yüzeyi değiştirmez. Gerçek
uygulama bu klasörün yerine konur. `nose_rig_v1.json` dosyası `public/rig/` içine koyulur. Rig yokken
geliştirme modunda uyarıyla çalışılır; üretim derlemesinde editör açılmaz.

`public/samples/` içindeki dosyalar git'e girmez. Kişisel fotoğraf buraya konabilir.

## Klasörler

- `src/core`: bileşen sistemi, store, router, ErrorManager, toast, modal, breakpoint
- `src/state`: uygulama durumu, seçiciler, eylemler, kamera veri yolu
- `src/services`: API istemcisi, yeniden oluşturma akışı, medya hazırlama, dışa aktarma
- `src/model`, `src/three`: GLB oturumu, Three.js görüntüleyici
- `src/shared`: ortak bileşenler (ekranın başındaki akış adım çubuğu `FlowStepper`, ortam arka planı, tarama animasyonu, açı seçici, yakınlaştırma, kaydırıcılar)
- `src/pages`: upload, processing, editor, compare, export

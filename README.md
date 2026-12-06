# EHA – 3D Burun Simülasyonu

Fotoğraflardan kişinin 3B başını kurar ve burnu düzenlenebilir hale getirir.

## Akış

```
Fotoğraflar (ön, sağ/sol 45°, sağ/sol 90°, basal)
   │
   ▼
backend/reconstruction  ── VGGT-Ω servisi (Emirhan)
   │  YOLO26n Pose → doğru baş bileşeni (kırpma + maske)
   │  MediaPipe yüz noktaları + baş segmentasyonu
   │  VGGT-Ω → görünüm başına world_points
   │  v20.2 yüzey (v20.py):
   │     füzyon → baş tamamlama → burun profilleri (iki 90° foto)
   │     uç kavisi, dudak koruma (lip_safe), renk geçişli alt kenar (precise_underside)
   │     burun delikleri: basal fotoğraftan, kayıt kapısı + yumuşak oyma + profil yedek koruma
   ▼
backend/head_builder    ── FLAME (Hüsna)
   │  ön yüz noktalarıyla benzerlik hizası (ucuz kontrol, yüzeyden önce)
   │  surface_fit.py: FLAME şekli (beta) + hiza, v20.2 yüzeyine point-to-plane ICP ile oturtulur
   ▼
backend/reconstruction/detail_export.py
   │  v20.2 yüzeyi, FLAME düzenleme proxy'sine üçgen bağlarıyla bağlanır → tek GLB
   ▼
frontend (Ali) + nose-editor (Alperen)  ── kamera/yükleme, 3B görüntüleme, burun düzenleme
```

## Klasörler

| Klasör | İçerik |
|---|---|
| `backend/api` | FastAPI: `/reconstructions`, `/health`, ayarlar (`config.py`), hat bağlantısı (`pipeline/team.py`) |
| `backend/reconstruction` | VGGT-Ω servisi, YOLO, v20.2 yüzeyi, burun modülleri |
| `backend/head_builder` | FLAME modeli, hizalama, fitting, `surface_fit.py`, GLB dışa aktarma |
| `frontend` | Vite + TypeScript + Three.js arayüz |
| `nose-editor` | Burun düzenleme çekirdeği (rig, deformasyon) |
| `tools/` | Deney ve kontrol betikleri |
| `models/`, `weights/`, `third_party/` | Git'e girmez (lisanslı/büyük dosyalar) |

## Kurulum (Windows, Python 3.12, CUDA GPU)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r backend\requirements.txt
cd frontend; npm install; cd ..
copy backend\.env.example backend\.env
```

Gerekli dosyalar:
- `weights/vggt_omega_1b_512.pt`
- `third_party/vggt-omega`
- `models/face_landmarker.task`
- `models/selfie_multiclass_256x256.tflite`
- `models/yolo26n-pose.pt`
- `models/flame/...`: FLAME 2023 Open (MPI lisansı), MediaPipe embedding, UV atlası

Başka yerdeyseler `backend/.env` içinde yollarını ver.

## Çalıştırma

```powershell
.venv\Scripts\python -m backend.api          # http://127.0.0.1:8000  (GET /health)
cd frontend; npm run dev                     # http://localhost:5173
```

Port doluysa `EHA_PORT=8010` ve `API_PROXY_TARGET=http://127.0.0.1:8010` ile başka port kullan.

## Ayarlar (`backend/.env`)

| Değişken | Varsayılan | Anlamı |
|---|---|---|
| `EHA_PIPELINE` | `team` | `team` gerçek hat, `sample` örnek GLB, `auto` kuruluysa gerçek hat |
| `EHA_SURFACE_VERSION` | `v20` | `v20`: v20.2 yüzeyi + FLAME proxy. `legacy`: eski FLAME fitting |
| `EHA_YOLO` | `auto` | `auto`: model dosyası varsa YOLO açık. Ayrıca `true` / `false` |

## Fotoğraf açıları

| Açı | Zorunlu | Not |
|---|---|---|
| Ön, sağ 45°, sol 45° | evet | |
| Sağ 90°, sol 90° | hayır | Burun profili ve alt kenar bunlardan ölçülür. Karşı göz görünmemeli. |
| Basal (`base`) | hayır | Baş iyice geride, burun ucu kaş hizasında, iki delik ve columella görünür. Delikler bundan oyulur. |

## Testler

```powershell
.venv\Scripts\python -m pytest            # backend/tests (127 test)
cd frontend; npm test
```

## Kalite ölçüleri (GLB `extras.eha_reconstruction`)

- **`binding_gap_mm`:** Ayrıntı yüzeyinin FLAME proxy'sine uzaklığı. Düşük olması, burun düzenlemesinin yalnız burnu taşıdığı anlamına gelir.
- **`quality.proxy.surface_fit`:** FLAME fit hatası (önce/sonra, burun bölgesi ayrı).
- **`quality.nostrils`:** Delik oyma sonucu ve kayıt hataları.

`anatomical_accuracy_verified: false` alanının anlamı: Bu ölçüler geometrik tutarlılığı gösterir, tıbbi doğruluğu değil.

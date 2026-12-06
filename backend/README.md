# Emirhan modülü · görüntü hazırlığı + VGGT-Ω servisi (v3)

Sözleşme v1 (`docs_for_agents/3D_Burun_Takim_Entegrasyon_Sozlesmesi_v1.md`):
`VggtOmegaService.reconstruct(capture: CaptureSet) -> VggtBundle`.

## Dizin

| Yol | İçerik |
|---|---|
| `backend/contracts.py` | Sözleşmedeki ortak Python tipleri (`CaptureSet`, `ViewObservation`, `VggtBundle`, `PipelineError`) |
| `backend/reconstruction/` | Servis: görüntü doğrulama, yüz analizi, kırpma, VGGT-Ω, hizalama, füzyon |
| `backend/tests/` | Birim testleri + GPU duman testi |
| `tools/reconstruction/` | Model indirme, 360° görüntüleyici, tutarlılık deneyi, bundle dökümü |
| `docs/reconstruction/` | Araştırma bulguları ve açık konular |

## Kurulum (Windows host, repo kökünde, Python 3.12)

1. Sanal ortam ve paketler:
   ```powershell
   uv venv --python 3.12 .venv
   uv pip install --python .venv torch torchvision --index-url https://download.pytorch.org/whl/cu128
   uv pip install --python .venv -r backend/requirements-reconstruction.txt
   ```
2. VGGT-Ω kaynak kodu (repoya eklenmez):
   ```powershell
   git clone https://github.com/facebookresearch/vggt-omega third_party/vggt-omega
   git -C third_party/vggt-omega checkout 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6
   ```
3. Model ağırlığı `weights/vggt_omega_1b_512.pt` konumuna konur ya da yolu `VGGT_OMEGA_CHECKPOINT` ortam değişkeniyle verilir.
   Doğrulanmış SHA-256: `6742f744ff83aee8918d27a5f9008181167034c4311693875bba5a59165233f2`. Dosya `torch.load(weights_only=True)` ile yüklenir.
4. MediaPipe modelleri (`models/` altına, SHA-256 kontrollü):
   ```powershell
   .venv\Scripts\python.exe tools\reconstruction\download_mediapipe_models.py
   ```

`weights/`, `models/`, `third_party/`, `out/`, `samples/` git'e girmez (kök `.gitignore`).

## Çalıştırma

```powershell
.venv\Scripts\python.exe -m pytest -q -m "not gpu"
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe tools\reconstruction\make_head_viewer.py --dir <foto_klasoru> --out out\deneme
```

Fotoğraf klasöründe dosya adları alan adıdır: `front`, `right_45`, `left_45` zorunlu; `right_90`, `left_90` isteğe bağlı (`.jpg/.jpeg/.png`).
Görüntüleyici `out\deneme\head_360.html` yazar ("Noktalar / Yüzey / Gölgeli yüzey"); `--version v2` ham görünüm noktalarını gösterir.

## Sürümler

| Sürüm | Değişiklik |
|---|---|
| v1 | MediaPipe yüz analizi + baş segmentasyonu, arka plan beyazlatma, baş kırpma, VGGT-Ω, derinlikten `world_points` |
| v2 | Sim(3) görünüm hizalama (profil komşu 45° görünüme, korumalı), profilde segmentasyon yüz maskesi, gözlük piksellerinin yüz maskesinden çıkarılması |
| v3 | `fusion.py`: kenar temizleme, güvene göre katman seçimi, renk eşitleme, Poisson yüzey (Open3D); görüntüleyicide yüzey modu |

`VggtBundle` alanları v1 sözleşmesiyle aynıdır. v2'den itibaren ön dışındaki görünümlerin `world_points` / `world_to_camera` değerleri hizalanmış gelir,
`face_mask` profillerde daha geniş ve gözlük pikselleri hariçtir. v3 füzyonu yalnız görselleştirme/iç kullanım içindir; bundle'ı değiştirmez.

Ölçümler ve bilinen sınırlar: `docs/reconstruction/acik_konular_ve_bulgular.md`.

## Yerel sürüm karşılaştırma arayüzü

Repo kökünde, yukarıdaki kurulumla birlikte çalıştır:

```powershell
.venv\Scripts\python.exe tools\reconstruction\arayuz\web_app.py
```

Tarayıcıda http://127.0.0.1:8770/ açılır. Ön ve iki 45° fotoğraf zorunlu. İki 90° ve alttan fotoğraf isteğe bağlı. Fotoğraf ve sonuçlar yerelde, `out/arayuz/` altında kalır.

v10 her iki yan profille burun derinliğini ayrı değerlendirir, alttan görüntüden burun deliği ayrıntısını uygular ve noktaları sonuç yüzeyinden örnekler.

## Yerel sürüm karşılaştırma arayüzü

Repo kökünde, yukarıdaki kurulumla birlikte çalıştır:

```powershell
.venv\Scripts\python.exe tools\reconstruction\arayuz\web_app.py
```

Tarayıcıda http://127.0.0.1:8770/ açılır. Ön ve iki 45° fotoğraf zorunlu. İki 90° ve alttan fotoğraf isteğe bağlı. Fotoğraf ve sonuçlar yerelde, `out/arayuz/` altında kalır.

v10 her iki yan profille burun derinliğini ayrı değerlendirir, alttan görüntüden burun deliği ayrıntısını uygular ve noktaları sonuç yüzeyinden örnekler.

v11, v3 burun ucunu korur ve kemeri yalnız iki profil uyuştuğunda düzeltir. Alttan fotoğraftaki delikleri tek bir yerel doku olarak aktarır.

v12, yan profilde örtülen kulak noktalarını ayıklar ve saç, arka ve alt açıklıklar için komşu yüzeye bağlı yaklaşık bir ağ oluşturur. Görülmeyen arka yüzey ve boyun, ölçülmüş anatomi değildir.

v13–v17.3 ara sürümlerdir (burun sırtı, kanatlar, burun altı denemeleri). v20 en güncel olanıdır. Burun kökü, sırtı ve ucu iki 90° profile oturtulur. Ucun önden alta dönen kavisi iki profil aynı yönü gösterdiğinde, sınırlı ve yumuşatılmış biçimde düzeltilir. Burun altı katlanmasız düz bir zar olarak gerilir. Burun-dudak arasındaki çentik yumuşatılır. Delikler alttan fotoğraftaki biçimiyle oyulur; fotoğrafta koyu kalan delik alanı da oyulur. Önden görülen yüzeye dokunulmaz.

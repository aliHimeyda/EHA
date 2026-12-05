# Atıf ve lisans

Bu klasördeki ikili dosyalar (`heads.f32`, `render_to_template.u32`, `triangles.u32`, `mirror_map.u32`) **FLAME 2023 Open** baş modelinin ortalama şablonundan (`v_template`, `f`) türetilmiştir.

- Model: FLAME 2023 Open, Max Planck Institute for Intelligent Systems — https://flame.is.tue.mpg.de
- Lisans: **Creative Commons Attribution 4.0 International (CC BY 4.0)** — https://flame.is.tue.mpg.de/modellicense.html
- Kaynak dosya: `flame2023_Open.pkl`, SHA-256 `e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623`
- Atıf: T. Li, T. Bolkart, M. J. Black, H. Li, J. Romero. *Learning a model of facial shape and expression from 4D scans.* ACM Transactions on Graphics (Proc. SIGGRAPH Asia), 2017.

**Yapılan değişiklikler:** göz küresi üçgenleri çıkarıldı; UV dikişi benzetimi için 234 köşe çoğaltıldı; render köşe sırası karıştırıldı; kafa 1, x = 0 düzlemine göre simetrize edilmiş şablondur (`(V + R·V[ayna]) / 2`). Kişiye ait hiçbir veri içermez.

Üretim: `python tools/nose_rig/make_fixtures.py out/flame2023_open.npz out/rig/mirror_map.json <bu klasör> minimal`

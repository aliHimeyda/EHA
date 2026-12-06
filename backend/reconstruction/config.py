"""Emirhan modülünün ayarları. Eşikler ilk değerlerdir; gerçek çekimlerle kalibre edilmeli."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Repo kökü. models/, weights/ ve third_party/ burada durur (git'e girmez, bkz. backend/README.md).
DEVELOPMENT_ROOT = Path(__file__).resolve().parents[2]
# VGGT-Ω ağırlığı repoya girmez; başka yerdeyse VGGT_OMEGA_CHECKPOINT ile verilir.
DEFAULT_CHECKPOINT = Path(os.environ.get("VGGT_OMEGA_CHECKPOINT", DEVELOPMENT_ROOT / "weights" / "vggt_omega_1b_512.pt"))


@dataclass(frozen=True)
class ViewRule:
    """Bir çekim alanı için kabul edilen baş dönüş açısı (yaw) aralığı, derece.

    Pozitif yaw: kişi başını **kendi sağına** döndürmüş.
    """

    min_yaw_deg: float
    max_yaw_deg: float


DEFAULT_VIEW_RULES: dict[str, ViewRule] = {
    "front": ViewRule(-20.0, 20.0),
    "right_45": ViewRule(18.0, 75.0),
    "left_45": ViewRule(-75.0, -18.0),
    "right_90": ViewRule(50.0, 120.0),
    "left_90": ViewRule(-120.0, -50.0),
}


@dataclass(frozen=True)
class ReconstructionConfig:
    checkpoint_path: Path = DEFAULT_CHECKPOINT
    face_landmarker_path: Path = DEVELOPMENT_ROOT / "models" / "face_landmarker.task"
    head_segmenter_path: Path = DEVELOPMENT_ROOT / "models" / "selfie_multiclass_256x256.tflite"
    device: str = "cuda"

    # Çekimde baş döner, kamera ve arka plan sabit kalır. Arka plan VGGT'ye "kamera hareket etmedi"
    # dedirtebilir. "white": saç+yüz+aksesuar dışını beyaza boyar (nesne merkezli girdi).
    # "keep": kırpılmış fotoğraf olduğu gibi gider. Gerçek çekimlerle karşılaştırılmalı.
    background_mode: str = "white"  # "white" | "keep"
    head_mask_dilate_px: int = 6

    # VGGT-Ω-1B-512 eğitim çözünürlüğü. Token sayısı ~ (512/16)^2 tutulur.
    image_resolution: int = 512
    patch_size: int = 16
    # Yüz kırpmasının oranı (yükseklik / genişlik). 4:3 dikey kadraj → 592x448 model girdisi.
    crop_aspect_hw: float = 4.0 / 3.0
    # Kırpma yüksekliği = yüz yüksekliği (alın-çene) x bu katsayı. Saç, kulak ve boyun payı.
    crop_face_scale: float = 2.0
    # Kırpma merkezini yüz yüksekliğinin bu oranı kadar yukarı kaydır (saç/alın için).
    crop_center_shift_up: float = 0.08
    # Asıl yöntem: baş segmentasyonu (saç + yüz) kutusu x bu katsayı. Yüz kutusu yalnız yedek.
    crop_head_scale: float = 1.35
    # Deneysel: "head" (görünüm başına baş merkezli), "shared_center" (tüm görünümlere görüntü merkezinde
    # tek kutu; ana nokta merkezde kalır, iç parametreler ortak), "full" (kırpma yok).
    crop_mode: str = "head"
    shared_crop_margin: float = 1.1
    # v4 ayrıntı geçişi (reconstruct_face_detail): bu görünümler yüz kutusundan dar kırpılıp ikinci kez çalıştırılır.
    # Ana geçişte açılmaz: ön dar, profiller geniş kırpılınca profiller oturmuyor (kisi6 profil boşluğu %32 → %69-88).
    detail_face_crop: bool = False
    detail_face_crop_slots: tuple[str, ...] = ("front", "right_45", "left_45")
    detail_face_crop_scale: float = 1.5
    detail_max_rotation_deg: float = 8.0   # ayrıntı geçişi aynı ön kamerayı görür: büyük dönüş = hatalı oturma

    # "auto": 7 GB altı VRAM'de aggregator bfloat16 ağırlıkla tutulur; 8 GB RTX 4060'ta fp32 sığar.
    aggregator_weight_dtype: str = "auto"  # "auto" | "float32" | "bfloat16"

    view_rules: dict[str, ViewRule] = field(default_factory=lambda: dict(DEFAULT_VIEW_RULES))
    # Bulanıklık: yüz kutusu 256 px genişliğe ölçeklenip Laplacian varyansı ölçülür.
    min_face_sharpness: float = 25.0
    # Yüz kutusunun kısa kenarı orijinalde en az bu kadar piksel olmalı.
    min_face_size_px: int = 120

    # Uzak yandaki noktaların görünmez sayılacağı yaw eşikleri (derece).
    alar_occlusion_yaw_deg: float = 32.0
    side_occlusion_yaw_deg: float = 60.0

    # VGGT-Ω her görünüme ayrı odak tahmin ediyor; aynı kamerada ±%16–30 sapma ölçüldü ve görünümler
    # iç içe katman oluşturuyor. "sim3": her görünüm ön görünüme benzerlik dönüşümüyle oturtulur
    # (kisi3: baş çapının %8.2'si → %1.7). "none": ham model çıktısı.
    view_alignment: str = "sim3"  # "sim3" | "none"
    # Koruma: bu sınırları aşan ya da farkı büyüten hizalama reddedilir, görünüm olduğu gibi kalır.
    alignment_max_scale_change: float = 0.35
    alignment_max_rotation_deg: float = 25.0

    # Profilde (|yaw| >= side_occlusion_yaw_deg) MediaPipe yüz ovali çok dar kalıyor; yüz maskesine
    # segmentasyonun yüz cildi de eklenir.
    profile_mask_from_segmentation: bool = True
    # Gözlük çok görünüm tutarlılığını bozuyor (VGGTFace). Segmentasyonun "aksesuar" pikselleri
    # yüz maskesinden çıkarılır; model girdisi değişmez.
    exclude_accessories_from_face: bool = True

    # Geometri yeterlilik kontrolleri.
    min_face_mask_fraction: float = 0.03
    min_finite_face_fraction: float = 0.90
    min_relative_rotation_deg: float = 8.0
